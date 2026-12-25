import errno
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from orbitquant import checkpoint_streaming, parallel
from orbitquant.adaln import RTNInt4Linear
from orbitquant.config import OrbitQuantConfig
from orbitquant.layers import OrbitQuantLinear
from orbitquant.quantizer import OrbitQuantizer, register_hf_quantizers


class TinyQuantizerTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {"attn": torch.nn.ModuleDict({"to_q": torch.nn.Linear(16, 16)})}
                )
            ]
        )
        self.proj_out = torch.nn.Linear(16, 16)


class FluxTransformer2DModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {
                        "norm1": torch.nn.ModuleDict(
                            {"linear": torch.nn.Linear(16, 32)}
                        ),
                        "attn": torch.nn.ModuleDict(
                            {"to_q": torch.nn.Linear(16, 16)}
                        ),
                    }
                )
            ]
        )
        self.proj_out = torch.nn.Linear(16, 16)


class TinyMixedBitTransformer(torch.nn.Module):
    def __init__(self, blocks: int = 6):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {
                        "attention": torch.nn.ModuleDict(
                            {
                                "to_q": torch.nn.Linear(16, 16, bias=False),
                                "to_v": torch.nn.Linear(16, 16, bias=False),
                            }
                        )
                    }
                )
                for _ in range(blocks)
            ]
        )


def test_quantizer_adapter_reports_no_calibration_requirement():
    quantizer = OrbitQuantizer(OrbitQuantConfig())

    assert quantizer.requires_parameters_quantization is True
    assert quantizer.requires_calibration is False
    assert quantizer.is_serializable() is True


def test_quantizer_hf_runtime_hooks_default_only_prequantized_diffusers_to_bfloat16():
    quantizer = OrbitQuantizer(OrbitQuantConfig())
    on_the_fly_quantizer = OrbitQuantizer(OrbitQuantConfig(), pre_quantized=False)
    device_map = {"transformer": "cpu"}

    assert quantizer.validate_environment(torch_dtype=torch.bfloat16) is None
    assert quantizer.update_torch_dtype(torch.bfloat16) is torch.bfloat16
    assert quantizer.adjust_target_dtype(torch.bfloat16) is torch.bfloat16
    assert quantizer.update_torch_dtype(None) is torch.bfloat16
    assert on_the_fly_quantizer.update_torch_dtype(None) is None
    assert quantizer.adjust_target_dtype(None) is None
    assert quantizer.update_device_map(device_map) is device_map
    assert quantizer.update_device_map(None) is None


def test_quantizer_preserves_hf_pre_quantized_constructor_semantics():
    default_quantizer = OrbitQuantizer(OrbitQuantConfig())
    on_the_fly_quantizer = OrbitQuantizer(OrbitQuantConfig(), pre_quantized=False)

    assert default_quantizer.pre_quantized is True
    assert on_the_fly_quantizer.pre_quantized is False


def test_hf_registration_is_best_effort_without_optional_dependencies():
    result = register_hf_quantizers()

    assert set(result) == {"diffusers", "transformers"}


def test_hf_registration_populates_auto_mappings_when_dependencies_are_installed():
    result = register_hf_quantizers()

    if result["diffusers"]:
        import diffusers.quantizers.auto as diffusers_auto

        assert diffusers_auto.AUTO_QUANTIZER_MAPPING["orbitquant"] is OrbitQuantizer
        assert diffusers_auto.AUTO_QUANTIZATION_CONFIG_MAPPING["orbitquant"] is OrbitQuantConfig

    if result["transformers"]:
        import transformers.quantizers.auto as transformers_auto

        assert transformers_auto.AUTO_QUANTIZER_MAPPING["orbitquant"] is OrbitQuantizer
        assert transformers_auto.AUTO_QUANTIZATION_CONFIG_MAPPING["orbitquant"] is OrbitQuantConfig


def test_transformers_auto_factories_build_orbitquant_config_and_quantizer():
    pytest.importorskip("transformers")
    register_hf_quantizers()
    from transformers.quantizers.auto import AutoHfQuantizer, AutoQuantizationConfig

    config = AutoQuantizationConfig.from_dict(OrbitQuantConfig(block_size=8).to_dict())
    quantizer = AutoHfQuantizer.from_config(config)

    assert isinstance(config, OrbitQuantConfig)
    assert isinstance(quantizer, OrbitQuantizer)
    assert quantizer.quantization_config is config


def test_quantizer_inherits_hf_base_classes_when_dependencies_are_installed():
    result = register_hf_quantizers()
    quantizer = OrbitQuantizer(OrbitQuantConfig())

    if result["diffusers"]:
        from diffusers.quantizers.base import DiffusersQuantizer

        assert isinstance(quantizer, DiffusersQuantizer)

    if result["transformers"]:
        from transformers.quantizers import HfQuantizer

        assert isinstance(quantizer, HfQuantizer)


def test_quantizer_reports_target_weight_parameters_only():
    model = TinyQuantizerTransformer()
    quantizer = OrbitQuantizer(OrbitQuantConfig(block_size=8))

    assert quantizer.param_needs_quantization(
        model, "transformer_blocks.0.attn.to_q.weight"
    )
    assert not quantizer.param_needs_quantization(model, "proj_out.weight")
    assert not quantizer.param_needs_quantization(model, "transformer_blocks.0.attn.to_q.bias")


def test_quantizer_merges_modules_to_not_convert_kwargs_into_policy_config():
    model = TinyQuantizerTransformer()
    quantizer = OrbitQuantizer(
        OrbitQuantConfig(block_size=8),
        modules_to_not_convert=["transformer_blocks.0.attn.to_q"],
    )

    assert not quantizer.param_needs_quantization(
        model, "transformer_blocks.0.attn.to_q.weight"
    )


def test_pre_quantized_quantizer_prepares_empty_quantized_module_skeletons():
    model = TinyQuantizerTransformer()
    model.transformer_blocks[0]["modulation"] = torch.nn.Linear(16, 32)
    quantizer = OrbitQuantizer(OrbitQuantConfig(block_size=8), pre_quantized=True)

    quantizer._process_model_before_weight_loading(model)

    orbit_layer = model.transformer_blocks[0]["attn"]["to_q"]
    adaln_layer = model.transformer_blocks[0]["modulation"]
    assert isinstance(orbit_layer, OrbitQuantLinear)
    assert isinstance(adaln_layer, RTNInt4Linear)
    assert orbit_layer.packed_weight_indices.numel() == 128
    assert orbit_layer.row_norms.shape == (16,)
    assert adaln_layer.packed_weight.numel() == 1024
    assert adaln_layer.scales.shape == (32, 1)


def test_pre_quantized_quantizer_auto_policy_prepares_flux_adaln_as_rtn():
    model = FluxTransformer2DModel()
    quantizer = OrbitQuantizer(OrbitQuantConfig(block_size=8), pre_quantized=True)

    quantizer._process_model_before_weight_loading(model)

    assert isinstance(model.transformer_blocks[0]["norm1"]["linear"], RTNInt4Linear)
    assert isinstance(model.transformer_blocks[0]["attn"]["to_q"], OrbitQuantLinear)
    assert isinstance(model.proj_out, torch.nn.Linear)


def test_on_the_fly_quantizer_quantizes_after_weight_loading_only():
    model = TinyQuantizerTransformer()
    quantizer = OrbitQuantizer(OrbitQuantConfig(block_size=8), pre_quantized=False)

    quantizer._process_model_before_weight_loading(model)
    assert isinstance(model.transformer_blocks[0]["attn"]["to_q"], torch.nn.Linear)
    assert not quantizer.check_if_quantized_param(
        model,
        model.transformer_blocks[0]["attn"]["to_q"].weight,
        "transformer_blocks.0.attn.to_q.weight",
        {},
    )

    quantizer._process_model_after_weight_loading(model)
    assert isinstance(model.transformer_blocks[0]["attn"]["to_q"], OrbitQuantLinear)


def test_on_the_fly_quantizer_passes_quantization_device_to_post_load_quantization(
    monkeypatch,
):
    model = TinyQuantizerTransformer()
    quantizer = OrbitQuantizer(
        OrbitQuantConfig(block_size=8),
        pre_quantized=False,
        quantization_device="cpu",
    )
    seen_devices = []

    def fake_quantize_linear_modules(model_arg, config_arg, *, quantization_device=None):
        seen_devices.append(quantization_device)

    monkeypatch.setattr(
        "orbitquant.quantizer.quantize_linear_modules",
        fake_quantize_linear_modules,
    )

    quantizer._process_model_after_weight_loading(model)

    assert seen_devices == [torch.device("cpu")]


def test_quantizer_defaults_to_auto_quantization_device(monkeypatch):
    seen_values = []

    def fake_quantization_device(value):
        seen_values.append(value)
        return torch.device("cuda" if value == "auto" else value)

    monkeypatch.setattr("orbitquant.quantizer._quantization_device", fake_quantization_device)

    quantizer = OrbitQuantizer(OrbitQuantConfig(block_size=8), pre_quantized=False)

    assert quantizer.quantization_device == torch.device("cuda")
    assert seen_values == ["auto"]


def test_transformers_streaming_conversion_passes_tile_quantization_device(
    tmp_path,
    monkeypatch,
):
    pytest.importorskip("transformers")
    from orbitquant.transformers_ops import OrbitQuantWeightQuantize

    model = TinyQuantizerTransformer()
    quantizer = OrbitQuantizer(
        OrbitQuantConfig(block_size=8),
        pre_quantized=False,
        quantization_device="cpu",
    )
    checkpoint = tmp_path / "model.safetensors"
    save_file(
        {
            "transformer_blocks.0.attn.to_q.weight": model.transformer_blocks[0][
                "attn"
            ]["to_q"].weight
        },
        checkpoint,
    )
    quantizer._process_model_before_weight_loading(model, checkpoint_files=[checkpoint])
    seen_calls = []
    original_from_weight = OrbitQuantLinear.from_weight.__func__

    def recording_from_weight(cls, weight, **kwargs):
        seen_calls.append((weight.device, kwargs["quantization_device"]))
        return original_from_weight(cls, weight, **kwargs)

    monkeypatch.setattr(
        OrbitQuantLinear,
        "from_weight",
        classmethod(recording_from_weight),
    )
    op = OrbitQuantWeightQuantize(quantizer)

    results = op.convert(
        {"transformer_blocks.0.attn.to_q.weight": torch.randn(16, 16)},
        full_layer_name="transformer_blocks.0.attn.to_q.packed_weight_indices",
        model=model,
    )

    assert seen_calls == [(torch.device("cpu"), torch.device("cpu"))]
    assert set(results) == {
        "transformer_blocks.0.attn.to_q.packed_weight_indices",
        "transformer_blocks.0.attn.to_q.row_norms",
    }


def test_transformers_streaming_quantizer_builds_and_cleans_bounded_packed_shard(tmp_path):
    pytest.importorskip("transformers.core_model_loading")

    model = TinyQuantizerTransformer()
    model.transformer_blocks[0]["modulation"] = torch.nn.Linear(16, 32)
    quantizer = OrbitQuantizer(
        OrbitQuantConfig(block_size=8),
        pre_quantized=False,
        quantization_device="cpu",
    )

    assert quantizer.get_weight_conversions() == []

    checkpoint = tmp_path / "model.safetensors"
    save_file(
        {
            "transformer_blocks.0.attn.to_q.weight": model.transformer_blocks[0][
                "attn"
            ]["to_q"].weight,
            "transformer_blocks.0.modulation.weight": model.transformer_blocks[0][
                "modulation"
            ].weight,
        },
        checkpoint,
    )
    checkpoint_files = [checkpoint]
    quantizer._process_model_before_weight_loading(
        model,
        checkpoint_files=checkpoint_files,
    )
    packed_checkpoint = checkpoint_files[-1]

    assert quantizer.get_weight_conversions() == []
    assert len(checkpoint_files) == 2
    assert packed_checkpoint.endswith("orbitquant-streaming-00001.safetensors")
    assert Path(packed_checkpoint).is_file()
    assert isinstance(model.transformer_blocks[0]["attn"]["to_q"], OrbitQuantLinear)
    assert isinstance(model.transformer_blocks[0]["modulation"], RTNInt4Linear)
    assert any(
        "transformer_blocks\\.0\\.attn\\.to_q\\.weight" in pattern
        for pattern in model._keys_to_ignore_on_load_unexpected
    )

    quantizer._process_model_after_weight_loading(model)

    assert quantizer.get_weight_conversions() == []
    assert not Path(packed_checkpoint).exists()


def test_transformers_streaming_conversion_preserves_mixed_module_bits(tmp_path):
    pytest.importorskip("transformers.core_model_loading")
    model = TinyMixedBitTransformer()
    config = OrbitQuantConfig(
        weight_bits=2,
        activation_bits=4,
        block_size=8,
        target_policy="universal",
        lowbit_protected_blocks=1,
    )
    quantizer = OrbitQuantizer(
        config,
        pre_quantized=False,
        quantization_device="cpu",
    )
    checkpoint = tmp_path / "model.safetensors"
    save_file(
        {
            f"{name}.weight": module.weight
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
        },
        checkpoint,
    )
    checkpoint_files = [checkpoint]

    quantizer._process_model_before_weight_loading(
        model,
        checkpoint_files=checkpoint_files,
    )
    packed_checkpoint = Path(checkpoint_files[-1])
    packed_state = load_file(packed_checkpoint)

    assert model.layers[0]["attention"]["to_q"].weight_bits == 4
    assert model.layers[3]["attention"]["to_q"].weight_bits == 2
    assert model.layers[3]["attention"]["to_v"].weight_bits == 3
    assert model.layers[5]["attention"]["to_v"].weight_bits == 4
    assert packed_state["layers.0.attention.to_q.packed_weight_indices"].numel() == 128
    assert packed_state["layers.3.attention.to_q.packed_weight_indices"].numel() == 64
    assert packed_state["layers.3.attention.to_v.packed_weight_indices"].numel() == 96
    assert packed_state["layers.5.attention.to_v.packed_weight_indices"].numel() == 128

    quantizer._process_model_after_weight_loading(model)
    assert not packed_checkpoint.exists()
    assert quantizer._transformers_orbit_module_bits == {}


ORBIT = [f"transformer_blocks.0.attn.{name}" for name in ("to_q", "to_k", "to_v")]
ADALN = "transformer_blocks.0.norm1.linear"


def _conversion(tmp_path, weight_bits=4, every_gpu=False, device=None):
    checkpoint = tmp_path / "model.safetensors"
    model = FluxTransformer2DModel()
    for name in ("to_k", "to_v"):
        model.transformer_blocks[0]["attn"][name] = torch.nn.Linear(16, 16)
    if not checkpoint.exists():
        weights = {f"{name}.weight": model.get_submodule(name).weight for name in (*ORBIT, ADALN)}
        save_file(weights, checkpoint)
    config = OrbitQuantConfig(
        weight_bits=weight_bits, activation_bits=4, block_size=8, adaln_group_size=8
    )
    return checkpoint_streaming._Conversion(
        model, config, [checkpoint],
        orbit_module_names=ORBIT, orbit_module_bits=None, adaln_module_names=[ADALN],
        base_model_prefix="", quantization_device=device, every_gpu=every_gpu,
        apply_transformers_mapping=False,
    )  # fmt: skip


def _tensors(files):
    return {name: tensor for file in files for name, tensor in load_file(file).items()}


def _same_tensors(first, second):
    return first.keys() == second.keys() and all(
        torch.equal(first[name], tensor) for name, tensor in second.items()
    )


def _converted(conversion, directory):
    directory.mkdir()
    return _tensors(conversion.run(directory, needs_files=True).packed_files)


@pytest.mark.parametrize("weight_bits", [2, 4])
def test_streaming_conversion_checks_the_disk_before_the_work(tmp_path, monkeypatch, weight_bits):
    conversion = _conversion(tmp_path, weight_bits)
    whole = _converted(conversion, tmp_path / "whole")
    needed = sum(
        tensor.nbytes for name, tensor in whole.items() if not name.endswith("row_norms")
    )
    usage = [needed - 1]
    monkeypatch.setattr(
        checkpoint_streaming.shutil, "disk_usage", lambda path: SimpleNamespace(free=usage[0])
    )
    directory = tmp_path / "parts"
    directory.mkdir()
    with pytest.raises(RuntimeError, match="GB free; set ORBITQUANT_CONVERSION_DIR"):
        conversion.run(directory, needs_files=True)
    assert not any(directory.iterdir())

    usage[0] = needed
    monkeypatch.setattr(checkpoint_streaming, "_PART_BYTES", 1)
    files = conversion.run(directory, needs_files=True).packed_files
    assert len(files) == 4
    assert _same_tensors(_tensors(files), whole)


@pytest.mark.parametrize("free", [0, 1 << 40])
def test_a_diffusers_conversion_does_without_the_disk(tmp_path, monkeypatch, free):
    monkeypatch.setenv("ORBITQUANT_CONVERSION_DIR", str(tmp_path / "conversions"))
    monkeypatch.setattr(checkpoint_streaming, "_PART_BYTES", 1)
    monkeypatch.setattr(
        checkpoint_streaming.shutil, "disk_usage", lambda path: SimpleNamespace(free=free)
    )
    conversion = _conversion(tmp_path)
    whole = {name: tensor for item in ORBIT + [ADALN]
             for name, tensor in conversion.convert(item, None).items()}
    save, calls = checkpoint_streaming.save_file, []

    def refuse_the_third(*args, **kwargs):
        calls.append(args)
        if len(calls) == 3:
            raise OSError(errno.EDQUOT, "Disk quota exceeded")
        save(*args, **kwargs)

    monkeypatch.setattr(checkpoint_streaming, "save_file", refuse_the_third)
    result = checkpoint_streaming.build_diffusers_streaming_conversion(
        conversion.model,
        conversion.config,
        [tmp_path / "model.safetensors"],
        orbit_module_names=ORBIT,
        adaln_module_names=[ADALN],
        quantization_device=None,
    )
    assert len(calls) == (3 if free else 0)
    assert _same_tensors(result.packed_state, whole)
    result.directory.cleanup()


def test_an_interrupted_conversion_continues(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("ORBITQUANT_CONVERSION_DIR", str(tmp_path / "conversions"))
    monkeypatch.setattr(checkpoint_streaming, "_PART_SECONDS", 0.0)
    conversion = _conversion(tmp_path)
    whole = _converted(conversion, tmp_path / "whole")
    build = checkpoint_streaming.build_diffusers_streaming_conversion
    converted = []
    original = checkpoint_streaming._Conversion.convert

    def convert(self, name, device):
        converted.append(name)
        if name == ORBIT[2] and converted.count(name) == 1:
            raise KeyboardInterrupt
        return original(self, name, device)

    monkeypatch.setattr(checkpoint_streaming._Conversion, "convert", convert)
    arguments = dict(
        orbit_module_names=ORBIT, adaln_module_names=[ADALN], quantization_device=None
    )
    source = (conversion.model, conversion.config, [tmp_path / "model.safetensors"])
    with pytest.raises(KeyboardInterrupt):
        build(*source, **arguments)
    assert "The same conversion continues" in caplog.text
    (kept,) = (path for path in (tmp_path / "conversions").iterdir() if path.is_dir())
    parts = sorted(kept.iterdir())
    assert len(parts) == 2
    # A file that the disk did not keep whole is made again.
    parts[1].write_bytes(parts[1].read_bytes()[:-1])

    converted.clear()
    converted.append(ORBIT[2])
    result = build(*source, **arguments)
    assert converted == [ORBIT[2], ORBIT[1], ORBIT[2], ADALN]
    assert result.directory.path == kept
    assert _same_tensors(result.packed_state, whole)

    # Another thread or process with the same conversion works in a directory of its own.
    with ThreadPoolExecutor(1) as pool:
        second = pool.submit(build, *source, **arguments).result()
    assert second.directory.path != kept
    assert _same_tensors(second.packed_state, whole)
    second.directory.cleanup()

    # The load after the conversion failed, and the user repeats it in the same process.
    converted.clear()
    again = build(*source, **arguments)
    assert not converted
    assert again.directory.path == kept
    result.directory.cleanup()  # the late end of the first load
    assert kept.is_dir()
    assert _same_tensors(again.packed_state, whole)
    again.directory.cleanup()
    assert [path.suffix for path in (tmp_path / "conversions").iterdir()] == [".lock"]


def test_another_source_or_setting_starts_a_new_conversion(tmp_path):
    first = _conversion(tmp_path).identity()
    assert first == _conversion(tmp_path).identity()
    assert first != _conversion(tmp_path, weight_bits=3).identity()
    os.utime(tmp_path / "model.safetensors", ns=(0, 0))
    assert first != _conversion(tmp_path).identity()


def test_every_gpu_converts_with_the_result_of_one(tmp_path, monkeypatch):
    conversion = _conversion(tmp_path, every_gpu=True, device=torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    # The GPU 2 is in use by another program, and the GPU 3 cannot run the fast search.
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device: (1_000 if device.index == 2 else 8 << 30, 0)
    )
    monkeypatch.setattr(
        parallel, "stq_encoder", lambda device: "slow" if device.index == 3 else "fast"
    )
    used = set()
    original = checkpoint_streaming._Conversion.convert
    together = threading.Barrier(2, timeout=10)

    def convert(self, name, device):
        if len(used) < 2:
            used.add(device)
            together.wait()
        return original(self, name, None)

    monkeypatch.setattr(checkpoint_streaming._Conversion, "convert", convert)
    state = _converted(conversion, tmp_path / "several")
    assert used == {torch.device("cuda", 0), torch.device("cuda", 1)}
    assert _same_tensors(state, _converted(_conversion(tmp_path), tmp_path / "one"))
    assert parallel.quantization_devices(torch.device("cuda"), every_gpu=False) == [
        torch.device("cuda")
    ]
    assert parallel.quantization_devices(torch.device("cuda:2"), every_gpu=True) == [
        torch.device("cuda:2")
    ]
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert parallel.quantization_devices(torch.device("cuda"), every_gpu=True) == [
        torch.device("cuda")
    ]


@pytest.mark.parametrize("healthy", [1, 0])
def test_a_gpu_without_memory_leaves_its_work_to_the_others(healthy):
    devices = [torch.device("cuda", index) for index in range(3)]

    def work(item, device):
        if device.index >= healthy:
            raise torch.OutOfMemoryError("full")
        return item * 2

    results = parallel.map_in_order(work, range(20), devices)
    if healthy:
        assert list(results) == [(item, item * 2) for item in range(20)]
    else:
        with pytest.raises(torch.OutOfMemoryError):
            list(results)


def test_pre_quantized_skeleton_accepts_packed_state_dict_strictly():
    torch.manual_seed(0)
    config = OrbitQuantConfig(block_size=8)
    source = TinyQuantizerTransformer()
    source.transformer_blocks[0]["modulation"] = torch.nn.Linear(16, 32)

    on_the_fly_quantizer = OrbitQuantizer(config, pre_quantized=False)
    on_the_fly_quantizer._process_model_before_weight_loading(source)
    on_the_fly_quantizer._process_model_after_weight_loading(source)
    source_state = {key: value.detach().clone() for key, value in source.state_dict().items()}

    restored = TinyQuantizerTransformer()
    restored.transformer_blocks[0]["modulation"] = torch.nn.Linear(16, 32)
    pre_quantized_quantizer = OrbitQuantizer(config, pre_quantized=True)
    pre_quantized_quantizer._process_model_before_weight_loading(restored)

    incompatible = restored.load_state_dict(source_state, strict=True)

    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    assert isinstance(restored.transformer_blocks[0]["attn"]["to_q"], OrbitQuantLinear)
    assert isinstance(restored.transformer_blocks[0]["modulation"], RTNInt4Linear)
    restored_state = restored.state_dict()
    assert torch.equal(
        restored_state["transformer_blocks.0.attn.to_q.packed_weight_indices"].cpu(),
        source_state["transformer_blocks.0.attn.to_q.packed_weight_indices"].cpu(),
    )
    assert torch.equal(
        restored_state["transformer_blocks.0.modulation.packed_weight"].cpu(),
        source_state["transformer_blocks.0.modulation.packed_weight"].cpu(),
    )
    x = torch.randn(2, 3, 16)
    assert torch.isfinite(restored.transformer_blocks[0]["attn"]["to_q"](x)).all()
    assert torch.isfinite(restored.transformer_blocks[0]["modulation"](x)).all()


def test_pre_quantized_quantizer_materializes_streamed_packed_tensors():
    torch.manual_seed(0)
    config = OrbitQuantConfig(block_size=8)
    source = TinyQuantizerTransformer()
    source.transformer_blocks[0]["modulation"] = torch.nn.Linear(16, 32)
    source_quantizer = OrbitQuantizer(config, pre_quantized=False)
    source_quantizer._process_model_before_weight_loading(source)
    source_quantizer._process_model_after_weight_loading(source)
    source_state = {key: value.detach().clone() for key, value in source.state_dict().items()}

    restored = TinyQuantizerTransformer()
    restored.transformer_blocks[0]["modulation"] = torch.nn.Linear(16, 32)
    streaming_quantizer = OrbitQuantizer(config, pre_quantized=True)
    streaming_quantizer._process_model_before_weight_loading(restored)
    unexpected_keys = list(source_state)

    streamed_keys = [
        "transformer_blocks.0.attn.to_q.packed_weight_indices",
        "transformer_blocks.0.attn.to_q.row_norms",
        "transformer_blocks.0.attn.to_q.bias",
        "transformer_blocks.0.modulation.packed_weight",
        "transformer_blocks.0.modulation.scales",
        "transformer_blocks.0.modulation.bias",
    ]
    for key in streamed_keys:
        value = source_state[key]
        assert streaming_quantizer.check_if_quantized_param(
            restored, value, key, source_state, param_device="cpu"
        )
        streaming_quantizer.create_quantized_param(
            restored, value, key, "cpu", source_state, unexpected_keys
        )

    restored_state = restored.state_dict()
    for key in streamed_keys:
        assert torch.equal(restored_state[key].cpu(), source_state[key].cpu())
        assert key not in unexpected_keys


def test_diffusers_meta_loader_streams_pre_quantized_tensors_through_quantizer():
    model_loading_utils = pytest.importorskip("diffusers.models.model_loading_utils")
    torch.manual_seed(0)
    config = OrbitQuantConfig(block_size=8)
    source = TinyQuantizerTransformer()
    source.transformer_blocks[0]["modulation"] = torch.nn.Linear(16, 32)
    source_quantizer = OrbitQuantizer(config, pre_quantized=False)
    source_quantizer._process_model_before_weight_loading(source)
    source_quantizer._process_model_after_weight_loading(source)
    source_state = OrderedDict(
        (key, value.detach().clone()) for key, value in source.state_dict().items()
    )

    restored = TinyQuantizerTransformer()
    restored.transformer_blocks[0]["modulation"] = torch.nn.Linear(16, 32)
    streaming_quantizer = OrbitQuantizer(config, pre_quantized=True)
    streaming_quantizer._process_model_before_weight_loading(restored)
    streamed_keys = [
        "transformer_blocks.0.attn.to_q.packed_weight_indices",
        "transformer_blocks.0.attn.to_q.row_norms",
        "transformer_blocks.0.modulation.packed_weight",
        "transformer_blocks.0.modulation.scales",
    ]
    unexpected_keys = list(streamed_keys)

    model_loading_utils.load_model_dict_into_meta(
        restored,
        source_state,
        hf_quantizer=streaming_quantizer,
        unexpected_keys=unexpected_keys,
    )

    restored_state = restored.state_dict()
    for key in streamed_keys:
        assert torch.equal(restored_state[key].cpu(), source_state[key].cpu())
        assert key not in unexpected_keys
    x = torch.randn(2, 3, 16)
    assert torch.isfinite(restored.transformer_blocks[0]["attn"]["to_q"](x)).all()
    assert torch.isfinite(restored.transformer_blocks[0]["modulation"](x)).all()


def test_quantizer_dequantize_restores_torch_linear_modules_for_debugging():
    torch.manual_seed(1)
    model = TinyQuantizerTransformer()
    model.transformer_blocks[0]["modulation"] = torch.nn.Linear(16, 32)
    quantizer = OrbitQuantizer(OrbitQuantConfig(block_size=8), pre_quantized=False)

    quantizer._process_model_before_weight_loading(model)
    quantizer._process_model_after_weight_loading(model)
    assert isinstance(model.transformer_blocks[0]["attn"]["to_q"], OrbitQuantLinear)
    assert isinstance(model.transformer_blocks[0]["modulation"], RTNInt4Linear)

    dequantized = quantizer._dequantize(model)

    orbit_layer = dequantized.transformer_blocks[0]["attn"]["to_q"]
    adaln_layer = dequantized.transformer_blocks[0]["modulation"]
    assert isinstance(orbit_layer, torch.nn.Linear)
    assert isinstance(adaln_layer, torch.nn.Linear)
    assert orbit_layer.weight.requires_grad is False
    assert adaln_layer.weight.requires_grad is False
    x = torch.randn(2, 3, 16, device=orbit_layer.weight.device)
    assert torch.isfinite(orbit_layer(x)).all()
    assert torch.isfinite(adaln_layer(x.to(device=adaln_layer.weight.device))).all()
