import contextlib
import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from orbitquant import layers, trellis
from orbitquant.adaln import RTNInt4Linear
from orbitquant.artifacts import load_orbitquant_artifact, save_orbitquant_artifact
from orbitquant.artifacts.manifest import OrbitQuantManifest
from orbitquant.codebooks.stq import (
    GAUSSIAN_NMSE,
    HASH,
    INT8_FACTOR,
    STQ_BITS,
    UNIT_SCALE,
    decode_stq,
    get_stq_codebook,
    pack_stq_windows,
    packed_bytes,
    tile_slot_positions,
    unpack_stq_windows,
)
from orbitquant.config import OrbitQuantConfig
from orbitquant.gptq import (
    HessianCollector,
    _to_quantization_basis,
    load_rounded_codes,
    round_groups,
)
from orbitquant.kernels import cuda_stq, native_packed_matmul
from orbitquant.kernels.mps import mps_metal_available
from orbitquant.kernels.native_ops import matmul_stq, stq_decode
from orbitquant.kernels.native_packed_matmul import (
    STQ_VOLTA_FP16_ROWS,
    dense_stq_product_is_faster,
    has_low_precision_tensor_cores,
    native_cuda_operation_available,
    native_stq_available,
)
from orbitquant.layers import OrbitQuantLinear
from orbitquant.modeling import quantize_model
from orbitquant.recipes import recipe
from orbitquant.trellis import encode_stq, search_stq_windows, stq_encoder

# Widths with kernels of their own and without, with even steps of the trellis and uneven ones.
BITS = (1.125, 1.5, 1.75, 2, 2.5, 2.875, 3, 3.5, 4, 5, 6, 7.875)
SHADER_SEARCH_BITS = (2, 3, 4)
# Multiplier and masks per width, from the tables of https://github.com/beamivalice/sushi
# (src/trellis_spec.zig at a1ffcba): pair1-w16-v1 from 1.5 to less than 3 bits, spec1-w15 for the
# others. A pair1 row also has the rotation of the hash. 8 bits are only in orbitquant_stq.
SUSHI_ROWS = {
    1: (0x84D1CF89, 0x8FE08947),
    1.5: (0x58F41BF3, 0x8ED78C13, 0x8EEE8C03, 3),
    1.75: (0x7AA2BE15, 0x8ED78C13, 0x8ECE8C03, 3),
    2: (0x3B22BE15, 0x8ED78C13, 0x8ECE8C03, 3),
    2.25: (0x46C63E17, 0x8F9A8E6E, 0x8E258FFE, 19),
    2.5: (0x46C63E17, 0x8F9A8E6E, 0x8E258FFE, 19),
    2.875: (0xF75D60FF, 0x8E6E8F9A, 0x8E258FFE, 19),
    3: (0x84181FB5, 0x8FE08F80),
    3.5: (0x84081F73, 0x8FE08F80),
    4: (0x3FED4CEF, 0x8FF08FF0),
    4.5: (0x80081B7B, 0x8FF48FC0),
    5: (0x8000387B, 0x8FE08FF7),
    6: (0xD0003751, 0x8FF98FFF),
    7: (0xC00031F1, 0x8FFE8FFA),
    8: (0x80003811, 0x8FFC8FFC),
}
FORMAT_TEXT = Path("native-kernels/orbitquant-packed-matmul/orbitquant_stq/README.md")


def _cuda_triton_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from orbitquant.kernels import triton_stq  # noqa: F401
    except (ImportError, RuntimeError):
        return False
    return True


def _half(value: int) -> np.float16:
    return np.array([value], dtype=np.uint16).view(np.float16)[0]


def _half_pair(product: int) -> float:
    return float(np.float16(_half(product & 0xFFFF) + _half(product >> 16))) * 4096.0


def _reference_tile(tile_bytes: bytes, bits: int) -> np.ndarray:
    """One tile ``[output, input]`` in codebook units, read bit by bit from the format text."""
    words = np.frombuffer(tile_bytes, dtype="<u4")
    stream = [int(word) >> (31 - bit) & 1 for word in words for bit in range(32)]
    tile = np.zeros((16, 16), dtype=np.float32)
    for lane in range(32):
        for j in range(8):
            slot = 8 * lane + j
            multiplier, *masks = SUSHI_ROWS[bits]
            end = int(((slot | 1 if len(masks) > 1 else slot) + 1) * bits)
            window = 0
            for at in range(end - 16, end):
                window = window << 1 | stream[at % len(stream)]
            if len(masks) > 1:
                product, turn = window * multiplier & 0xFFFFFFFF, masks[2]
                rotated = (product << turn | product >> (32 - turn)) & 0xFFFFFFFF
                value = _half_pair(rotated & masks[1] if slot % 2 else product & masks[0])
            else:
                value = _half_pair((window & 0x7FFF) * multiplier & masks[0])
            tile[lane // 4 + 8 * (j // 4), 2 * (lane % 4) + (0, 1, 8, 9)[j % 4]] = value
    return tile


def _relative_error(approx: torch.Tensor, exact: torch.Tensor) -> float:
    return float((approx - exact).square().sum() / exact.square().sum())


@pytest.mark.parametrize("bits", [bits for bits in SUSHI_ROWS if bits in STQ_BITS])
def test_decoder_follows_the_format_bit_by_bit(bits):
    rng = np.random.default_rng(int(16 * bits))
    data = rng.integers(0, 256, packed_bytes(32 * 48, bits), dtype=np.uint8)
    decoded = decode_stq(torch.from_numpy(data), bits=bits, out_features=32, in_features=48)
    size = int(32 * bits)
    for index in range(6):
        row, column = divmod(index, 3)
        expected = _reference_tile(data[index * size : (index + 1) * size].tobytes(), bits)
        actual = decoded[16 * row : 16 * row + 16, 16 * column : 16 * column + 16]
        torch.testing.assert_close(
            actual, torch.from_numpy(expected) * UNIT_SCALE[bits], rtol=0, atol=0
        )


@pytest.mark.skipif(not FORMAT_TEXT.is_file(), reason="needs the repository")
def test_the_vectors_of_the_format_description():
    rows = {
        float(cells[1].split()[0]): [[float(v) for v in cell.split(",")] for cell in cells[2:4]]
        for line in FORMAT_TEXT.read_text(encoding="utf-8").splitlines()
        if len(cells := line.split("|")) == 5 and "." in (cells := [c.strip() for c in cells])[2]
    }
    assert set(rows) == set(SUSHI_ROWS)
    for bits, (first, last) in rows.items():
        data = bytes((37 * k + 11) % 256 for k in range(int(32 * bits)))
        tile = _reference_tile(data, bits)
        assert tile[0, :4].tolist() == first and tile[15, 12:].tolist() == last
        if bits not in STQ_BITS:
            continue
        decoded = decode_stq(
            torch.frombuffer(bytearray(data), dtype=torch.uint8),
            bits=bits, out_features=16, in_features=16,
        )  # fmt: skip
        expected = torch.tensor([first, last]) * UNIT_SCALE[bits]
        assert torch.equal(decoded[[0, 0, 0, 0], range(4)], expected[0])
        assert torch.equal(decoded[[15] * 4, range(12, 16)], expected[1])


@pytest.mark.skipif(not FORMAT_TEXT.is_file(), reason="needs the repository")
def test_the_constants_are_those_of_the_format_description():
    lines = FORMAT_TEXT.read_text(encoding="utf-8").splitlines()
    table = [[cell.strip(" `") for cell in line.split("|")[1:-1]] for line in lines]
    rows = {float(row[1]): row for row in table if len(row) == 8 and row[0].isdigit()}
    assert set(rows) == {*STQ_BITS, 8}
    for bits in STQ_BITS:
        rate, _, _, multiplier, masks, turn, unit_scale, int8_factor = rows[bits]
        masks = tuple(int(mask.strip("` "), 16) for mask in masks.split(","))
        assert int(rate) == 16 * bits
        assert HASH[bits] == (int(multiplier, 16), masks, int(turn or 0))
        assert (UNIT_SCALE[bits], INT8_FACTOR[bits]) == (float(unit_scale), float(int8_factor))


@pytest.mark.parametrize("bits", STQ_BITS)
def test_int8_codes_approximate_the_weights(bits):
    codebook = get_stq_codebook(bits)
    values = codebook.int8_table.float() * codebook.int8_scale
    assert 110 < codebook.int8_table.abs().max() <= 127
    assert (values - codebook.table).abs().max() <= 0.501 * codebook.int8_scale


def test_tile_slots_are_a_permutation():
    assert torch.equal(tile_slot_positions().sort().values, torch.arange(256))


@pytest.mark.parametrize("bits", BITS)
def test_search_reaches_the_trellis_error_on_gaussian_weights(bits):
    codebook = get_stq_codebook(bits)
    weight = torch.randn(16, 128, generator=torch.Generator().manual_seed(int(bits)))
    packed = encode_stq(weight, bits=bits)
    assert packed.numel() == packed_bytes(weight.numel(), bits)
    windows = unpack_stq_windows(packed, codebook)
    assert torch.equal(pack_stq_windows(windows, codebook).reshape(-1), packed)
    decoded = decode_stq(packed, bits=bits, out_features=16, in_features=128)
    assert _relative_error(decoded, weight) == pytest.approx(GAUSSIAN_NMSE[bits], rel=0.15)


@pytest.mark.parametrize("bits", BITS)
def test_search_is_optimal_for_its_closing_window(bits):
    codebook = get_stq_codebook(bits)
    slots = torch.randn(1, 256, generator=torch.Generator().manual_seed(9))
    windows = search_stq_windows(slots, codebook)[0].numpy()
    table = codebook.table.double().numpy()
    targets = slots.double().numpy().reshape(-1, codebook.values_per_window)

    # Lowest cost of a walk that ends in each window, over all walks from the closing window.
    lowest = np.full(len(table), np.inf)
    lowest[windows[-1]] = 0.0
    for target, added in zip(targets, np.diff([0, *codebook.ends]), strict=True):
        by_shared_bits = lowest.reshape(1 << added, -1).min(0)
        lowest = by_shared_bits[np.arange(len(table)) >> added] + np.square(table - target).sum(1)

    cost = np.square(table[windows] - targets).sum()
    assert cost == pytest.approx(lowest[windows[-1]], rel=1e-6)


def _devices():
    return [
        pytest.param("mps", marks=pytest.mark.skipif(not mps_metal_available(), reason="MPS")),
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not _cuda_triton_available(), reason="CUDA, Triton")
        ),
    ]


@pytest.mark.parametrize("bits", SHADER_SEARCH_BITS)
@pytest.mark.parametrize("device", _devices())
def test_device_search_finds_the_reference_windows(device, bits):
    codebook = get_stq_codebook(bits)
    slots = torch.randn(8, 256, generator=torch.Generator().manual_seed(1))
    windows = search_stq_windows(slots.to(device), codebook).cpu()
    reference = search_stq_windows(slots, codebook)
    error, expected = (
        (codebook.table[w].reshape(8, 256) - slots).square().sum(1) for w in (windows, reference)
    )
    torch.testing.assert_close(error, expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("device", ["cpu", *_devices()])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
def test_encoders_ignore_the_default_dtype(device, dtype):
    # Transformers quantizes while the dtype of the checkpoint is the default one.
    weight = torch.randn(32, 32, generator=torch.Generator().manual_seed(4)).to(device)
    expected = encode_stq(weight, bits=4)
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        assert torch.equal(encode_stq(weight, bits=4), expected)
    finally:
        torch.set_default_dtype(default)


@pytest.mark.parametrize("device", ["cpu", *_devices()])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("kind", ["stq", "lloyd_max", "adaln"])
def test_a_broken_weight_is_an_error_that_names_the_layer(device, value, kind):
    linear = nn.Linear(64, 48)
    linear.weight.data[20, 3] = value
    linear.to(device)
    with pytest.raises(ValueError, match="^p has NaN or infinite values in rows 0 to 47"):
        if kind == "adaln":
            RTNInt4Linear.from_linear(linear, config=OrbitQuantConfig(), module_name="p")
        else:
            _quantized(linear, weight_quantizer=kind)


@pytest.mark.skipif(not native_stq_available(), reason="native CPU library required")
@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("bf16_instructions", [False, True])
def test_native_cpu_layers_never_hold_the_whole_weight(
    monkeypatch, bits, dtype, bias, bf16_instructions
):
    # Any bytes are valid tiles, and these need no search.
    monkeypatch.setattr(
        layers,
        "encode_stq",
        lambda weight, *, bits: torch.randint(
            256, (packed_bytes(weight.numel(), bits),), dtype=torch.uint8
        ),
    )
    # 528 inputs: two blocks of the kernel and a tile. 288 outputs: a band and two tiles.
    layer = _quantized(nn.Linear(528, 288, bias=bias), weight_bits=bits)
    weight = layer._dequantize_weight(device=torch.device("cpu"), dtype=torch.float32)
    layer.clear_dequantized_cache()
    monkeypatch.setattr(layer, "_dequantize_weight", lambda **_: pytest.fail("whole weight"))
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(
        native_packed_matmul, "_cpu_multiplies_bf16", lambda: bf16_instructions
    )
    activations = []
    product = layers.matmul_stq_with_native_cpu_kernel
    monkeypatch.setattr(
        layers,
        "matmul_stq_with_native_cpu_kernel",
        lambda x, *args, **options: activations.append(x) or product(x, *args, **options),
    )
    x = torch.randn(40, 528, dtype=dtype)
    limit = {torch.float32: 1e-10, torch.bfloat16: 1e-4, torch.float16: 1e-5}[dtype]
    # Up to 8 rows multiply with the tiles, more with decoded bands.
    for rows in [x[:rows] for rows in (1, 3, 8, 9, 40)] + [x.reshape(2, 20, 528), x[:0]]:
        output = layer(rows)
        assert output.shape == (*rows.shape[:-1], 288) and output.dtype == dtype
        dense = nn.functional.linear(activations.pop().float(), weight, layer.bias)
        assert not rows.numel() or _relative_error(output.double(), dense.double()) < limit


@pytest.mark.skipif(not native_stq_available(), reason="native CPU package with STQ required")
@pytest.mark.parametrize("bits", BITS)
def test_native_cpu_codec_matches_the_reference(bits):
    from orbitquant.kernels.native_packed_matmul import (
        decode_stq_with_native_kernel,
        encode_stq_with_native_kernel,
    )

    codebook = get_stq_codebook(bits)
    weight = torch.randn(32, 64, generator=torch.Generator().manual_seed(2))
    packed = encode_stq_with_native_kernel(weight, bits=bits)
    slots = weight.reshape(2, 16, 4, 16).transpose(1, 2).reshape(-1, 256)[:, tile_slot_positions()]
    reference = codebook.table[search_stq_windows(slots, codebook)].reshape(-1, 256)
    decoded = decode_stq(packed, bits=bits, out_features=32, in_features=64)
    assert _relative_error(decoded, weight) == pytest.approx(
        _relative_error(reference, slots), rel=1e-4
    )
    scales = torch.rand(32)
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        native = decode_stq_with_native_kernel(
            packed, scales, bits=bits, out_features=32, in_features=64, dtype=dtype
        )
        assert torch.equal(native, (decoded * scales[:, None]).to(dtype))


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.skipif(not mps_metal_available(), reason="MPS required")
def test_metal_decoder_matches_the_reference(bits, dtype):
    from orbitquant.kernels.mps_stq import decode_stq_with_mps

    generator = torch.Generator().manual_seed(3)
    size = (packed_bytes(48 * 80, bits),)
    packed = torch.randint(0, 256, size, dtype=torch.uint8, generator=generator)
    scales = torch.rand(48, generator=generator)
    shape = {"out_features": 48, "in_features": 80}
    decoded = decode_stq_with_mps(
        packed.to("mps"), scales.to("mps"), bits=bits, dtype=dtype, **shape
    )
    expected = decode_stq(packed, bits=bits, **shape) * scales[:, None]
    torch.testing.assert_close(decoded.cpu(), expected.to(dtype))


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.skipif(not _cuda_triton_available(), reason="CUDA with Triton required")
def test_cuda_decoder_matches_the_int8_table(bits):
    from orbitquant.kernels.triton_stq import decode_stq_to_int8_with_triton

    packed = torch.randint(0, 256, (packed_bytes(48 * 336, bits),), dtype=torch.uint8)
    shape = {"out_features": 48, "in_features": 336}
    decoded = decode_stq_to_int8_with_triton(packed.cuda(), bits=bits, **shape)
    assert torch.equal(decoded.cpu(), decode_stq(packed, bits=bits, int8=True, **shape))


def _triton_product_available() -> bool:
    return _cuda_triton_available() and has_low_precision_tensor_cores(torch.device("cuda"))


@pytest.mark.parametrize(
    ("weight_bits", "activation_bits"),
    [(1.5, 4), (2, 4), (3, 4), (3.5, 8), (4, 4), (4, 8), (6, 8)],
)
@pytest.mark.skipif(not _triton_product_available(), reason="Triton and an Ampere GPU required")
def test_cuda_forward_matches_the_dense_reference(weight_bits, activation_bits):
    torch.manual_seed(0)
    linear = nn.Linear(512, 256)
    config = OrbitQuantConfig(weight_bits=weight_bits, activation_bits=activation_bits)
    layer = OrbitQuantLinear.from_linear(linear, config=config, module_name="p").cuda()
    x = torch.randn(40, 512, device="cuda", dtype=torch.bfloat16)
    layer.runtime_mode = "triton_packed_matmul"
    fast = layer(x)
    assert layer.last_effective_runtime_mode == "triton_packed_matmul"
    layer.runtime_mode = "dequant_bf16"
    assert _relative_error(fast.float(), layer(x).float()) < 1e-3


def test_new_packages_default_to_stq_and_legacy_ones_stay_lloyd_max():
    assert OrbitQuantConfig().weight_quantizer == "stq"
    assert OrbitQuantConfig(weight_bits=2).weight_quantizer == "stq"
    assert OrbitQuantConfig(weight_bits=8).weight_quantizer == "lloyd_max"
    assert recipe("w4a4", paper=True).weight_quantizer == "lloyd_max"
    # OrbitQuant 0.19 and older reject a configuration with the key, so only STQ writes it.
    legacy = OrbitQuantConfig(weight_quantizer="lloyd_max").to_dict()
    assert "weight_quantizer" not in legacy
    assert OrbitQuantConfig.from_dict(legacy).weight_quantizer == "lloyd_max"
    assert OrbitQuantConfig.from_dict(OrbitQuantConfig().to_dict()).weight_quantizer == "stq"
    with pytest.raises(ValueError, match="weight_quantizer"):
        OrbitQuantConfig(weight_quantizer="gptq")


def test_manifest_records_only_the_new_quantizer():
    fields = dict(
        source_model_id="m",
        source_revision="r",
        source_license="l",
        quantized_modules=[],
        skipped_modules=[],
    )
    new = OrbitQuantManifest.from_config(OrbitQuantConfig(), **fields).to_dict()
    old = OrbitQuantManifest.from_config(
        OrbitQuantConfig(weight_quantizer="lloyd_max"), **fields
    ).to_dict()
    assert new["weight_quantizer"] == "stq"
    assert "weight_quantizer" not in old
    assert OrbitQuantManifest.from_dict(new).weight_quantizer == "stq"
    assert OrbitQuantManifest.from_dict(old).weight_quantizer == "lloyd_max"


def _legacy_weight() -> torch.Tensor:
    grid = torch.arange(32 * 128, dtype=torch.float32).reshape(32, 128)
    return (grid * 0.37).sin() + 0.25 * (grid * 0.011).cos()


@pytest.mark.parametrize(
    ("bits", "digest"),
    [(2, "76dcb979cd3a039c"), (3, "7ea8f83306ce3354"), (4, "5e5cf28a3ae2ceef")],
)
def test_legacy_packages_keep_their_bytes_and_their_reading(bits, digest):
    # Digests of the packed codes OrbitQuant 0.19.1 wrote for this weight.
    config = OrbitQuantConfig(
        weight_bits=bits,
        activation_bits=4,
        runtime_mode="dequant_bf16",
        weight_quantizer="lloyd_max",
    )
    source = nn.Linear(128, 32, bias=False)
    source.weight.data = _legacy_weight()
    written = OrbitQuantLinear.from_linear(source, config=config, module_name="p")
    packed = written.packed_weight_indices.numpy().tobytes()
    assert hashlib.sha256(packed).hexdigest()[:16] == digest

    loaded = OrbitQuantLinear.empty_from_linear(
        source, config=OrbitQuantConfig.from_dict(config.to_dict()), module_name="p"
    )
    loaded.load_state_dict(written.state_dict())
    x = torch.randn(5, 128)
    assert torch.equal(loaded(x), written(x))


@pytest.mark.parametrize("bits", [2, 3, 4, 6])
def test_stq_layers_keep_the_tensor_shapes_and_lower_the_error(bits):
    torch.manual_seed(bits)
    linear = nn.Linear(256, 64, bias=False).requires_grad_(False)
    stq = OrbitQuantConfig(
        weight_bits=bits, activation_bits=4, runtime_mode="debug_no_activation_quant"
    )
    layers = {
        name: OrbitQuantLinear.from_linear(
            linear, config=replace(stq, weight_quantizer=name), module_name="p"
        )
        for name in ("stq", "lloyd_max")
    }
    shapes = {
        name: {key: value.shape for key, value in layer.state_dict().items()}
        for name, layer in layers.items()
    }
    assert shapes["stq"] == shapes["lloyd_max"]
    x = torch.randn(64, 256)
    errors = {name: _relative_error(layer(x), linear(x)) for name, layer in layers.items()}
    assert errors["stq"] < 0.75 * errors["lloyd_max"]


def test_shapes_without_whole_tiles_keep_lloyd_max_codes():
    config = OrbitQuantConfig(weight_bits=4, activation_bits=4, runtime_mode="dequant_bf16")
    layer = OrbitQuantLinear.from_linear(nn.Linear(64, 24), config=config, module_name="p")
    assert layer.weight_quantizer == "lloyd_max"
    assert layer(torch.randn(2, 64)).shape == (2, 24)
    with pytest.raises(ValueError, match="1.5-bit weights are STQ tiles.*24x64"):
        _quantized(nn.Linear(64, 24), weight_bits=1.5)


def test_fractional_widths_need_stq_and_whole_tiles():
    assert OrbitQuantConfig(weight_bits=2.0).to_dict()["weight_bits"] == 2
    with pytest.raises(ValueError, match="need weight_quantizer='stq'"):
        OrbitQuantConfig(weight_bits=1.5, weight_quantizer="lloyd_max")
    with pytest.raises(ValueError, match="weight_bits must be 8 or a multiple of 1/8 bit"):
        OrbitQuantConfig(weight_bits=2.3)
    # One width with STQ tiles is enough for STQ, whatever the others are.
    assert OrbitQuantConfig(weight_bits=8, module_bits={"p": 3}).weight_quantizer == "stq"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_calibrated_fractional_widths_survive_a_saved_artifact(device, tmp_path):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(128, 64), nn.Linear(64, 32), nn.Linear(32, 32)).to(device)
    plan = {"0": 1.5, "1": 1.875, "2": 6}
    config = OrbitQuantConfig(
        weight_bits=2,
        activation_bits=8,
        target_policy="universal",
        lowbit_boundary_protection=0,
        module_bits=plan,
    )
    groups, source = [[name] for name in plan], copy.deepcopy(model)
    with HessianCollector(model, groups, config) as hessians:
        model(torch.randn(512, 128, device=device))
    codes = round_groups(model, groups, hessians, config)
    summary = quantize_model(model, config, quantization_device=None)
    load_rounded_codes(model, codes)
    save_orbitquant_artifact(
        model,
        tmp_path,
        config=config,
        source_model_id="example/model",
        source_revision="abc123",
        source_license="apache-2.0",
        summary=summary,
    )
    loaded = copy.deepcopy(source)
    load_orbitquant_artifact(loaded, tmp_path)
    assert {name: loaded.get_submodule(name).weight_bits for name in plan} == plan
    sizes = {n: loaded.get_submodule(n).packed_weight_indices.numel() for n in plan}
    assert sizes == {"0": 128 * 64 * 3 // 16, "1": 64 * 32 * 15 // 64, "2": 32 * 32 * 3 // 4}
    x = torch.randn(40, 128, device=device)
    loaded.to(device)
    assert torch.equal(loaded(x), model(x))
    expected = "dequant_transient" if native_stq_available(device) else "dequant_bf16"
    if _native_cuda_product_available() and device == "cuda":
        expected = "native_packed_matmul"
    assert loaded[0].last_effective_runtime_mode == expected
    dense = loaded[0]._dequantize_weight(device=torch.device("cpu"), dtype=torch.float32)
    weight = _to_quantization_basis(loaded[0].rotation, loaded[0].pre_rotation, source[0].weight)
    assert _relative_error(dense, weight.detach().cpu()) < 0.2


@pytest.mark.parametrize(("version", "quantizer"), [(2, "lloyd_max"), (3, "stq")])
@pytest.mark.parametrize("widths", [{"module_bits": {"1": 6}}, {"lowbit_protected_bits": 6}])
def test_six_bit_weights_keep_the_format_of_their_artifact(version, quantizer, widths, tmp_path):
    torch.manual_seed(0)
    source = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 32))
    protected = "lowbit_protected_bits" in widths
    options = OrbitQuantConfig(
        weight_bits=4,
        activation_bits=8,
        target_policy="universal",
        lowbit_boundary_protection=1 if protected else 0,
        **widths,
    ).to_dict()
    assert options["artifact_format_version"] == 3
    # Version 2 gives the artifact that OrbitQuant 0.24 wrote with these options.
    config = OrbitQuantConfig.from_dict(options | {"artifact_format_version": version})
    model = copy.deepcopy(source)
    summary = quantize_model(model, config, quantization_device=None)
    assert (model[1].weight_bits, model[1].weight_quantizer) == (6, quantizer)
    save_orbitquant_artifact(
        model,
        tmp_path,
        config=config,
        source_model_id="example/model",
        source_revision="abc123",
        source_license="apache-2.0",
        summary=summary,
    )
    saved = json.loads((tmp_path / "quantization_config.json").read_text(encoding="utf-8"))
    assert saved["artifact_format_version"] == version
    loaded = copy.deepcopy(source)
    load_orbitquant_artifact(loaded, tmp_path)
    assert loaded[1].weight_quantizer == quantizer
    x = torch.randn(4, 64)
    assert torch.equal(loaded(x), model(x))
    assert _relative_error(loaded(x), source(x)) < 0.05


@pytest.mark.parametrize("bits", [2, 4])
def test_calibration_lowers_the_output_error_and_loads(bits):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(128, 64), nn.Linear(64, 32))
    mix = torch.randn(128, 128) * torch.logspace(0, -1.5, 128)
    config = OrbitQuantConfig(
        weight_bits=bits,
        activation_bits=4,
        runtime_mode="dequant_bf16",
        target_policy="universal",
        lowbit_boundary_protection=0,
        lowbit_interior_protection=False,
        modules_to_convert=["0", "1"],
    )
    groups = [["0"], ["1"]]
    with HessianCollector(model, groups, config) as hessians:
        model(torch.randn(512, 128) @ mix)
    codes = round_groups(model, groups, hessians, config)
    assert all(code.gptq_error < 0.7 * code.rtn_error for code in codes.values())
    quantize_model(model, config)
    load_rounded_codes(model, codes)
    assert torch.equal(model[0].packed_weight_indices.cpu(), codes["0"].packed.cpu())
    with pytest.raises(ValueError, match="stq module"):
        load_rounded_codes(model, {"0": replace(codes["0"], weight_quantizer="lloyd_max")})


def test_state_dicts_of_the_other_format_are_refused():
    tiles = _quantized(nn.Linear(32, 32))
    codes = _quantized(nn.Linear(32, 32), weight_quantizer="lloyd_max")
    # Both have the same names, shapes and types.
    for target, state, stored in (
        (tiles, codes.state_dict(), "lloyd_max"),
        (codes, tiles.state_dict(), "stq"),
    ):
        with pytest.raises(RuntimeError, match=f"weight_quantizer='{stored}'"):
            target.load_state_dict(state)
        # Tensors from safetensors files carry no version: their configuration has the format.
        target.load_state_dict(dict(state))
    tiles.load_state_dict(tiles.state_dict())
    # The state dict of the source model has no packed weights.
    tiles.load_state_dict(nn.Linear(32, 32).state_dict(), strict=False)


@pytest.mark.parametrize("quantizer", ["stq", "lloyd_max"])
@pytest.mark.parametrize("runtime_mode", ["auto_fused", "dequant_bf16"])
def test_a_state_dict_replaces_what_a_forward_left_behind(quantizer, runtime_mode):
    options = {"weight_quantizer": quantizer, "runtime_mode": runtime_mode}
    first, second = (_quantized(nn.Linear(32, 32), **options) for _ in range(2))
    x = torch.randn(12, 32, dtype=torch.bfloat16)
    before = first(x)
    first.load_state_dict(second.state_dict())
    assert torch.equal(first(x), second(x)) and not torch.equal(first(x), before)


def test_modules_pickled_before_stq_keep_working():
    layer = _quantized(nn.Linear(32, 32), weight_quantizer="lloyd_max")
    x = torch.randn(2, 32)
    expected = layer(x)
    del layer.__dict__["weight_quantizer"]
    assert torch.equal(layer(x), expected)


@pytest.mark.skipif(not mps_metal_available(), reason="MPS")
@pytest.mark.parametrize("cast", [None, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_bias_on_an_apple_gpu_keeps_the_type_of_the_product(cast, dtype):
    linear = nn.Linear(64, 32).to("mps")
    x = torch.randn(3, 64, device="mps", dtype=dtype)
    with torch.autocast("mps", dtype=cast, enabled=cast is not None):
        output = _quantized(linear)(x)
    assert output.dtype == (cast or dtype)


@pytest.mark.skipif(not mps_metal_available(), reason="MPS")
@pytest.mark.parametrize("kind", ["stq", "lloyd_max", "adaln"])
def test_an_input_left_on_the_host_does_not_change_a_layer_on_an_apple_gpu(kind):
    linear = nn.Linear(64, 32)
    if kind == "adaln":
        layer = RTNInt4Linear.from_linear(linear, config=OrbitQuantConfig(), module_name="p")
    else:
        layer = _quantized(linear, weight_quantizer=kind)
    layer.to("mps")
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    expected = layer(x.to("mps"))
    for _ in range(5):
        with contextlib.suppress(Exception):
            layer(x)
    assert torch.equal(layer.bias.cpu(), linear.bias)
    assert torch.equal(layer(x.to("mps")), expected)


@pytest.mark.skipif(not mps_metal_available(), reason="MPS")
@pytest.mark.parametrize("quantizer", ["stq", "lloyd_max"])
def test_weights_quantized_on_an_apple_gpu_come_back_exact(quantizer):
    """PyTorch before 2.15 spoils tensors that it casts and moves off the GPU in one call."""
    linear = nn.Linear(32, 4096, bias=False, dtype=torch.float64)
    config = OrbitQuantConfig(
        weight_quantizer=quantizer, target_policy="universal", modules_to_convert=["0"]
    )
    on_the_gpu = nn.Sequential(copy.deepcopy(linear).float().to("mps"))
    quantize_model(on_the_gpu, config)
    expected = on_the_gpu[0].row_norms.cpu()
    for _ in range(20):
        model = nn.Sequential(copy.deepcopy(linear))
        quantize_model(model, config)
        assert model[0].row_norms.device.type == "cpu"
        assert torch.equal(model[0].row_norms, expected)


def test_calibration_that_never_reaches_a_projection_keeps_its_codes(caplog):
    names = ["0", "1", "2", "3"]
    model = nn.Sequential(*(nn.Linear(32, 32) for _ in names))
    config = OrbitQuantConfig(target_policy="universal", modules_to_convert=names)
    with HessianCollector(model, [["0", "1"], ["2"], ["3"]], config) as hessians:
        model[0](torch.randn(64, 32))
        model[2](torch.zeros(64, 32))
    with caplog.at_level("WARNING", logger="orbitquant"):
        # A group may be rounded in parts.
        first = round_groups(model, [["0"]], hessians, config, release=False)
        codes = round_groups(model, [["1"], ["2"], ["3"]], hessians, config)
    assert [*first, *codes] == ["0", "1"]
    assert "reached 2." in caplog.text and "reached 3." in caplog.text
    assert not hessians._hessians


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
@pytest.mark.parametrize("bits", BITS)
def test_every_cuda_search_finds_the_same_windows(bits):
    from orbitquant.kernels.cuda_stq import cuda_stq_available, encode_stq_with_cuda

    assert cuda_stq_available(torch.device("cuda"))
    codebook = get_stq_codebook(bits)
    weight = torch.randn(64, 96, generator=torch.Generator().manual_seed(int(bits)))
    slots = weight.reshape(4, 16, 6, 16).transpose(1, 2).reshape(-1, 256)[:, tile_slot_positions()]
    reference = pack_stq_windows(search_stq_windows(slots, codebook), codebook).reshape(-1)
    searched = pack_stq_windows(search_stq_windows(slots.cuda(), codebook), codebook).reshape(-1)

    packed = encode_stq_with_cuda(weight.cuda(), codebook).cpu()

    assert torch.equal(packed, reference)
    assert torch.equal(searched.cpu(), reference)


@pytest.mark.parametrize("bits", BITS)
def test_zero_rows_stay_zero(bits):
    torch.manual_seed(0)
    linear = nn.Linear(64, 48, bias=False)
    linear.weight.data[16:32] = 0
    linear.weight.data[36:48] = 0
    config = OrbitQuantConfig(weight_bits=bits, block_size=64)
    layer = OrbitQuantLinear.from_linear(linear, config=config, module_name="p")
    assert layer.row_norms.isfinite().all()
    output = layer(torch.randn(3, 64))
    assert output.isfinite().all()
    assert not output[:, 16:32].any() and not output[:, 36:48].any()


def _packed_layer(in_features, out_features, bits=4, **options):
    config = OrbitQuantConfig(weight_bits=bits, block_size=8, **options)
    linear = nn.Linear(in_features, out_features, bias=False)
    return OrbitQuantLinear.from_linear(linear, config=config, module_name="p")


def test_fused_groups_take_the_format_their_layers_hold():
    from orbitquant.fused.groups import PackedGroup, RowSource

    root = nn.ModuleDict(
        {
            "tiles": _packed_layer(64, 32),
            "rows": _packed_layer(64, 40),
            "columns": _packed_layer(264, 32),
        }
    )

    def widths(*names):
        return PackedGroup.source_stq_widths(
            [root[name] for name in names], [RowSource(name) for name in names]
        )

    assert widths("tiles") == {4}
    # These layers hold Lloyd-Max codes although their config asks for STQ.
    assert not widths("rows") and not widths("columns")
    with pytest.raises(ValueError, match="16-row tiles"):
        widths("tiles", "rows")
    root["rows"] = _packed_layer(64, 40, 6, weight_quantizer="lloyd_max")
    assert widths("tiles", "rows") == {4}
    # A row of 80 weights of 1.125 bits has 11.25 bytes.
    root["narrow"] = _packed_layer(80, 32, 1.125)
    with pytest.raises(ValueError, match="no whole number of bytes"):
        PackedGroup.source_segments([root["narrow"]], [RowSource("narrow")])


def test_a_fused_group_pickled_by_an_older_release_keeps_its_formats():
    from orbitquant.fused.groups import PackedGroup, RowSource

    root = nn.ModuleDict({"p": _packed_layer(64, 32)})
    group = PackedGroup.from_sources(root, [RowSource("p")], activation_bits=8)
    state = group.__dict__.copy()
    del state["stq_widths"]
    old = PackedGroup.__new__(PackedGroup)
    old.__setstate__(state | {"weight_quantizer": "stq"})
    assert old.stores_stq(4) and not old.stores_stq(6)
    old.__setstate__(state | {"weight_quantizer": "lloyd_max"})
    assert not old.stores_stq(4)


@pytest.mark.skipif(not _cuda_triton_available(), reason="CUDA with Triton required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("activation_quantizer", ["lloyd_max", "absmax_int8"])
def test_cuda_forward_takes_every_input_type_and_a_layer_left_on_the_host(
    dtype, activation_quantizer
):
    torch.manual_seed(0)
    config = OrbitQuantConfig(
        weight_bits=4, activation_bits=8, activation_quantizer=activation_quantizer
    )
    linear = nn.Linear(512, 256).cuda()  # the search is slow on the CPU
    layer = OrbitQuantLinear.from_linear(linear, config=config, module_name="p").cpu()
    x = torch.randn(40, 512, dtype=dtype)
    reference = layer(x.float())
    output = layer(x.cuda())
    assert output.dtype == dtype
    assert _relative_error(output.float().cpu(), reference) < 2e-3


@pytest.mark.parametrize("weight_quantizer", ["stq", "lloyd_max"])
def test_quantization_ignores_the_default_device_of_the_user(weight_quantizer):
    linear = nn.Linear(256, 64)
    config = OrbitQuantConfig(
        weight_bits=4, activation_bits=4, weight_quantizer=weight_quantizer
    )
    x = torch.randn(3, 256)
    expected = OrbitQuantLinear.from_linear(linear, config=config, module_name="p")(x)
    tile_slot_positions.cache_clear()
    with torch.device("meta"):
        layer = OrbitQuantLinear.from_linear(linear, config=config, module_name="p")
        output = layer(x)
    assert torch.equal(output, expected)


@pytest.mark.skipif(
    not _cuda_triton_available() or torch.cuda.device_count() < 2, reason="two GPUs, Triton"
)
@pytest.mark.parametrize("weight_quantizer", ["stq", "lloyd_max"])
@pytest.mark.parametrize("activation_bits", [4, 8])
@pytest.mark.parametrize("rows", [2, 40])
def test_layers_run_on_a_gpu_that_is_not_the_current_one(weight_quantizer, activation_bits, rows):
    torch.manual_seed(0)
    config = OrbitQuantConfig(
        weight_bits=4, activation_bits=activation_bits, weight_quantizer=weight_quantizer
    )
    linear = nn.Linear(1024, 512)
    x = torch.randn(rows, 1024, dtype=torch.bfloat16)
    outputs = []
    for device in ("cuda:0", "cuda:1"):
        layer = OrbitQuantLinear.from_linear(
            linear, config=config, module_name="p", quantization_device=torch.device(device)
        )
        outputs.append(layer.to(device)(x.to(device)).cpu())
    assert torch.cuda.current_device() == 0
    torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-2, atol=1e-2)


def _quantized(linear: nn.Linear, **options) -> OrbitQuantLinear:
    return OrbitQuantLinear.from_linear(
        linear, config=OrbitQuantConfig(**options), module_name="p"
    )


@pytest.mark.skipif(torch.version.cuda is None, reason="CUDA build of PyTorch required")
@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("architecture", ["sm_75", "sm_86", "sm_120"])
def test_the_cuda_search_compiles_without_a_gpu(bits, architecture):
    if architecture == "sm_120" and tuple(map(int, torch.version.cuda.split("."))) < (12, 8):
        pytest.skip("Blackwell needs the compiler of CUDA 12.8 or later")
    binary, name = cuda_stq._compile(cuda_stq._search_width(bits), architecture)
    assert binary.startswith(b"\x7fELF")
    assert (b"encode_kernel" if bits in (1.5, 1.75, 2, 2.5, 3, 4, 5) else b"encode_any") in name


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            "cpu",
            marks=pytest.mark.skipif(
                not native_stq_available(), reason="native CPU library required"
            ),
        ),
        pytest.param("mps", marks=_devices()[0].marks),
    ],
)
@pytest.mark.parametrize("bits", [1.75, 4])
def test_layers_off_cuda_decode_their_weight_for_each_forward(device, bits):
    layer = _quantized(nn.Linear(64, 32), weight_bits=bits)
    assert layer.weight_quantizer == "stq"
    layer.to(device)(torch.randn(3, 64, device=device))
    assert layer.last_effective_runtime_mode == "dequant_transient"


@pytest.mark.parametrize(
    ("change", "obstacle"),
    [
        ({}, None),
        ({"dtype": torch.float16}, None),
        ({"dtype": torch.float32}, None),
        ({"activation_bits": 8}, None),
        ({"dtype": torch.float64}, "torch.float64"),
        ({"activation_bits": 8, "activation_quantizer": "lloyd_max"}, "8-bit Lloyd-Max"),
        ({"hip": True}, "NVIDIA"),
        ({"native": False}, None),
        ({"triton": False}, None),
        ({"native": False, "triton": False}, "Triton"),
    ],
)
def test_cuda_runtime_follows_the_input_and_the_platform(monkeypatch, change, obstacle):
    options = {key: value for key, value in change.items() if key.startswith("activation")}
    layer = _quantized(nn.Linear(64, 32), **options)
    monkeypatch.setattr(layers, "_torch_uses_hip", lambda: change.get("hip", False))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))
    native, triton = change.get("native", True), change.get("triton", True)
    monkeypatch.setattr(layers, "native_stq_product_available", lambda rows, device: native)
    monkeypatch.setattr(
        layer, "_cached_runtime_probe", lambda name, probe: triton if "triton" in name else native
    )
    x = SimpleNamespace(
        is_cuda=True, device=torch.device("cuda"), dtype=change.get("dtype", torch.bfloat16),
        shape=(40, 64), numel=lambda: 40 * 64,
    )  # fmt: skip
    int8 = "native_packed_matmul" if native else "triton_packed_matmul"
    assert layer._resolve_stq_runtime(x) == ("dequant_transient" if obstacle else int8)
    layer.runtime_mode = "triton_packed_matmul"
    if obstacle is None and triton:
        assert layer._resolve_stq_runtime(x) == "triton_packed_matmul"
    else:
        with pytest.raises(RuntimeError, match=obstacle or "Triton"):
            layer._resolve_stq_runtime(x)


@pytest.mark.parametrize(
    ("mode", "rows", "triton", "expected"),
    [
        ("auto_fused", 768, True, "native_packed_matmul"),
        ("auto_fused", 769, True, "triton_packed_matmul"),
        ("auto_fused", 769, False, "native_packed_matmul"),
        ("native_packed_matmul", 4096, True, "native_packed_matmul"),
    ],
)
def test_many_rows_take_the_triton_gemm_where_there_is_one(
    monkeypatch, mode, rows, triton, expected
):
    layer = _quantized(nn.Linear(64, 32))
    layer.runtime_mode = mode
    monkeypatch.setattr(layers, "_torch_uses_hip", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))
    monkeypatch.setattr(
        layer,
        "_stq_int8_obstacle",
        lambda x, mode: None if triton or mode.startswith("native") else "it needs Triton",
    )
    x = SimpleNamespace(
        is_cuda=True, device=torch.device("cuda"), dtype=torch.bfloat16, shape=(rows, 64),
        numel=lambda: rows * 64,
    )  # fmt: skip
    assert layer._resolve_stq_runtime(x) == expected


@pytest.mark.parametrize(
    ("capability", "dtype", "activations", "rows", "expected"),
    [
        ((7, 0), torch.float16, "lloyd_max", 128, "native_packed_matmul"),
        ((6, 1), torch.bfloat16, "lloyd_max", 8, "native_packed_matmul"),
        ((6, 1), torch.bfloat16, "lloyd_max", 9, "dequant_transient"),
        ((7, 0), torch.bfloat16, "lloyd_max", 4096, "native_packed_matmul"),
        ((7, 0), torch.float32, "lloyd_max", 4096, "native_packed_matmul"),
        ((7, 0), torch.float16, "lloyd_max", STQ_VOLTA_FP16_ROWS, "native_packed_matmul"),
        ((7, 0), torch.float16, "lloyd_max", STQ_VOLTA_FP16_ROWS + 1, "dequant_transient"),
        ((7, 0), torch.float16, "absmax_int8", 4096, "native_packed_matmul"),
        ((7, 5), torch.float16, "lloyd_max", 4096, "native_packed_matmul"),
    ],
)
def test_older_gpus_take_the_faster_product(
    monkeypatch, capability, dtype, activations, rows, expected
):
    options = {"activation_bits": 8} if activations == "absmax_int8" else {}
    layer = _quantized(nn.Linear(64, 32), activation_quantizer=activations, **options)
    monkeypatch.setattr(layers, "_torch_uses_hip", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(native_packed_matmul, "native_cuda_operation_available", lambda name: True)
    monkeypatch.setattr(layer, "_cached_runtime_probe", lambda name, probe: True)
    monkeypatch.setattr(layer, "_native_rotation_available", lambda device: True)
    x = SimpleNamespace(
        is_cuda=True, device=torch.device("cuda"), dtype=dtype, shape=(rows, 64),
        numel=lambda: rows * 64,
    )  # fmt: skip
    assert layer._resolve_stq_runtime(x) == expected
    if capability == (7, 0) and dtype == torch.float16 and activations == "lloyd_max":
        layer.weight_bits = 5  # without an FP16 kernel for Volta
        dense = rows > STQ_VOLTA_FP16_ROWS // 2
        assert (layer._resolve_stq_runtime(x) == "dequant_transient") == dense
    # Triton does not compile its INT8 product for these GPUs.
    with pytest.raises(RuntimeError, match="compute capability 8.0"):
        layer.runtime_mode = "triton_packed_matmul"
        layer._resolve_stq_runtime(x)


def test_small_inputs_do_not_wait_for_answers_that_cannot_change(monkeypatch):
    """The Python code around the kernels takes most of a decoding step of a language model."""

    def asked(device=None):
        raise AssertionError("a small input takes the native product on every GPU")

    monkeypatch.setattr(torch.cuda, "get_device_capability", asked)
    monkeypatch.setattr(native_packed_matmul, "native_cuda_operation_available", lambda name: True)
    device = torch.device("cuda")
    for rows in (1, native_packed_matmul.STQ_DIRECT_ROWS):
        assert native_packed_matmul.native_stq_product_available(rows, device)
        assert not native_packed_matmul.dense_stq_product_is_faster(
            rows, torch.bfloat16, True, device, 4
        )


def test_status_fields_are_plain_attributes():
    layer = _quantized(nn.Linear(64, 32))
    assert {name for name in vars(layer) if name.startswith("last_")} == layers._STATUS_FIELDS
    layer(torch.randn(2, 64))
    assert copy.deepcopy(layer).last_forward_device_type == "cpu"


def test_slow_fallbacks_are_announced_once(monkeypatch, caplog):
    for module in (layers, trellis):
        monkeypatch.setattr(module, "native_stq_available", lambda device_type="cpu": False)
    trellis._warn_reference_search.cache_clear()
    layers._warn_dense_cpu_weights.cache_clear()
    layers._warn_reference_stq_decoder.cache_clear()
    layers.available_backends()  # warns on a host without a C compiler
    caplog.clear()
    assert stq_encoder(torch.device("cpu")) == "torch_reference"
    linear = nn.Linear(16, 16)
    for _ in range(2):
        layer = _quantized(linear)
        layer(torch.randn(2, 16))
        # The slow decoder runs once: the layer keeps its dense weight.
        assert layer.last_effective_runtime_mode == "dequant_bf16"
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 3
    assert "PyTorch search" in messages[0] and "weight_quantizer='lloyd_max'" in messages[0]
    assert "keep a dense copy of their weights" in messages[1]
    assert "decode with PyTorch operations" in messages[2]


def _native_cuda_product_available() -> bool:
    return torch.cuda.is_available() and native_cuda_operation_available("matmul_stq")


@pytest.mark.skipif(not _native_cuda_product_available(), reason="native CUDA library required")
@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("activation_bits", [4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_the_row_count_changes_no_result(bits, activation_bits, dtype):
    # Every range of rows has its own kernel; the largest batch goes through Triton if there is one.
    if dense_stq_product_is_faster(800, dtype, activation_bits == 8, torch.device("cuda"), bits):
        pytest.skip("this GPU multiplies many such rows by a dense weight, with other rounding")
    torch.manual_seed(bits)
    linear = nn.Linear(1040, 528).cuda()
    layer = _quantized(linear, weight_bits=bits, activation_bits=activation_bits)
    x = torch.randn(800, 1040, device="cuda", dtype=dtype)
    batch = layer(x)
    assert layer.last_effective_runtime_mode == (
        "triton_packed_matmul" if _triton_product_available() else "native_packed_matmul"
    )
    for rows in (0, 1, 3, 8, 9, 40, 100, 300):
        assert torch.equal(layer(x[:rows]), batch[:rows])
        assert layer.last_effective_runtime_mode == "native_packed_matmul"


@pytest.mark.skipif(not _native_cuda_product_available(), reason="native CUDA library required")
@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize(
    ("inputs", "options"),
    [
        (1040, {}),
        (1040, {"rotation_rounds": 1}),
        (4096, {"activation_bits": 8}),
        (1536, {"activation_bits": 6}),
    ],
)
def test_native_cuda_forward_matches_the_dense_reference(bits, inputs, options):
    torch.manual_seed(bits)
    layer = _quantized(nn.Linear(inputs, 256).cuda(), weight_bits=bits, **options)
    layer.runtime_mode = "native_packed_matmul"
    x = torch.randn(20, inputs, device="cuda", dtype=torch.bfloat16)
    fast = layer(x)
    assert layer.last_activation_kernel_backend.startswith("native_cuda")
    layer.runtime_mode = "dequant_bf16"
    assert _relative_error(fast.float(), layer(x).float()) < 2e-3


@pytest.mark.skipif(not _native_cuda_product_available(), reason="native CUDA library required")
def test_the_cuda_operations_reject_a_width_that_is_none():
    rejected = (ValueError, RuntimeError)  # PyTorch 2.16 gives every native error as RuntimeError.
    packed = torch.zeros(64 * 64 * 9 // 8, dtype=torch.uint8, device="cuda")
    scales = torch.ones(64, device="cuda")
    with pytest.raises(rejected, match="STQ widths are 1 to 8 bits"):
        stq_decode(packed, scales, 64, 64, bits=9)
    x = torch.zeros(2, 64, dtype=torch.int8, device="cuda")
    with pytest.raises(rejected, match="STQ widths are 1 to 8 bits"):
        matmul_stq(x, scales[:2], packed, scales, bits=9, scale=1)
