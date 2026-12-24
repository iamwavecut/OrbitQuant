from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from orbitquant.adaln import RTNInt4Linear
from orbitquant.config import OrbitQuantConfig
from orbitquant.layers import OrbitQuantLinear
from orbitquant.linear_adapters import linear_module_spec
from orbitquant.progress import quantization_progress

_DTYPE_SIZES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
}
# Converted tensors leave the memory in files of about this size.
_PART_BYTES = 5_000_000_000


@dataclass(frozen=True)
class StreamingCheckpoint:
    directory: tempfile.TemporaryDirectory[str]
    packed_files: tuple[Path, ...]
    replaced_source_keys: tuple[str, ...]
    source_tensor_bytes: int


@dataclass(frozen=True)
class StreamingConversion:
    # The tensors, or the files that hold them.
    packed_state: dict[str, torch.Tensor]
    packed_files: tuple[Path, ...]
    replaced_source_keys: tuple[str, ...]
    source_tensor_bytes: int


class _SafetensorsCanonicalRows:
    ndim = 2
    device = torch.device("cpu")

    def __init__(self, tensor_slice: Any, source_weight_layout: str) -> None:
        source_shape = tuple(tensor_slice.get_shape())
        self._slice = tensor_slice
        self._source_weight_layout = source_weight_layout
        self.shape = (
            source_shape
            if source_weight_layout == "out_in"
            else (source_shape[1], source_shape[0])
        )

    def __getitem__(self, rows: slice) -> torch.Tensor:
        if self._source_weight_layout == "out_in":
            return self._slice[rows, :]
        return self._slice[:, rows].transpose(0, 1)


def _tensor_index(
    checkpoint_files: list[Any],
) -> dict[str, tuple[str, tuple[int, ...], int]]:
    index: dict[str, tuple[str, tuple[int, ...], int]] = {}
    for checkpoint_file in checkpoint_files:
        path = str(checkpoint_file)
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():  # noqa: SIM118 - safe_open is not iterable
                tensor_slice = handle.get_slice(key)
                dtype = tensor_slice.get_dtype()
                index[key] = (
                    path,
                    tuple(tensor_slice.get_shape()),
                    _DTYPE_SIZES.get(dtype, 1),
                )
    return index


def _check_free_space(directory: Path, needed: int) -> None:
    free = shutil.disk_usage(directory).free
    if needed > free:
        raise RuntimeError(
            f"the converted weights need {needed / 1e9:.1f} GB in {directory.parent}, which has "
            f"{free / 1e9:.1f} GB free; set TMPDIR to a directory on another disk"
        )


def _convert_streaming_checkpoint(
    model: torch.nn.Module,
    config: OrbitQuantConfig,
    checkpoint_files: list[Any],
    *,
    orbit_module_names: list[str],
    orbit_module_bits: dict[str, int] | None,
    adaln_module_names: list[str],
    base_model_prefix: str,
    quantization_device: torch.device | None,
    apply_transformers_mapping: bool,
    directory: Path | None = None,
) -> StreamingConversion:
    """Convert selected safetensors rows with one source mapping open at a time.

    With ``directory`` the converted tensors go to files there.
    """

    tensor_index = _tensor_index(checkpoint_files)
    target_to_source = {key: key for key in tensor_index}
    if apply_transformers_mapping:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import (
            WeightConverter,
            WeightRenaming,
            rename_source_key,
        )

        model_conversions = get_model_conversion_mapping(model, hf_quantizer=None)
        renamings = [item for item in model_conversions if isinstance(item, WeightRenaming)]
        converters = [item for item in model_conversions if isinstance(item, WeightConverter)]
        meta_state_dict = model.state_dict()
        for source_key in tensor_index:
            target_key, _ = rename_source_key(
                source_key,
                renamings,
                converters,
                base_model_prefix=getattr(model, "base_model_prefix", ""),
                meta_state_dict=meta_state_dict,
            )
            target_to_source.setdefault(target_key, source_key)

    packed_state: dict[str, torch.Tensor] = {}
    packed_files: list[Path] = []

    def write_part() -> None:
        path = directory / f"orbitquant-streaming-{len(packed_files) + 1:05d}.safetensors"
        save_file(packed_state, path, metadata={"format": "pt"})
        packed_files.append(path)
        packed_state.clear()

    def source_key_for(module_name: str) -> str:
        candidates = [f"{module_name}.weight"]
        if base_model_prefix and module_name.startswith(f"{base_model_prefix}."):
            candidates.append(
                f"{module_name.removeprefix(f'{base_model_prefix}.')}.weight"
            )
        try:
            return next(
                target_to_source.get(key, key)
                for key in candidates
                if key in target_to_source or key in tensor_index
            )
        except StopIteration as exc:
            raise RuntimeError(
                f"OrbitQuant could not find a safetensors source for {module_name}.weight"
            ) from exc

    source_keys = {
        name: source_key_for(name) for name in orbit_module_names + adaln_module_names
    }
    weights = {name: prod(tensor_index[key][1]) for name, key in source_keys.items()}
    if directory is not None:
        bits = {name: config.weight_bits for name in orbit_module_names}
        bits |= orbit_module_bits or {}
        # A BF16 scale per group of the 4-bit AdaLN weights.
        bits |= dict.fromkeys(adaln_module_names, 4 + 16 / config.adaln_group_size)
        _check_free_space(directory, int(sum(weights[name] * bits[name] / 8 for name in weights)))

    progress = quantization_progress(sum(weights.values()), quantization_device)
    for module_name, source_key in source_keys.items():
        module = model.get_submodule(module_name)
        checkpoint_file = tensor_index[source_key][0]
        spec = linear_module_spec(module)
        if spec is None:
            raise TypeError(f"no OrbitQuant linear adapter registered for {type(module).__name__}")
        with torch.device("cpu"), safe_open(
            checkpoint_file, framework="pt", device="cpu"
        ) as handle:
            weight = _SafetensorsCanonicalRows(
                handle.get_slice(source_key),
                spec.weight_layout,
            )
            if module_name in orbit_module_names:
                module_bits = (orbit_module_bits or {}).get(
                    module_name, config.weight_bits
                )
                module_config = (
                    config
                    if module_bits == config.weight_bits
                    else replace(config, weight_bits=module_bits)
                )
                quantized = OrbitQuantLinear.from_weight(
                    weight,
                    bias=None,
                    in_features=weight.shape[1],
                    out_features=weight.shape[0],
                    source_weight_layout=spec.weight_layout,
                    config=module_config,
                    module_name=module_name,
                    quantization_device=quantization_device,
                )
                if quantized.debug_weight is not None:
                    packed_state[f"{module_name}.debug_weight"] = quantized.debug_weight.detach()
                else:
                    packed_state[f"{module_name}.packed_weight_indices"] = (
                        quantized.packed_weight_indices.detach()
                    )
                    packed_state[f"{module_name}.row_norms"] = quantized.row_norms.detach()
            else:
                quantized = RTNInt4Linear.from_weight(
                    weight,
                    bias=None,
                    in_features=weight.shape[1],
                    out_features=weight.shape[0],
                    source_weight_layout=spec.weight_layout,
                    config=config,
                    module_name=module_name,
                    quantization_device=quantization_device,
                )
                packed_state[f"{module_name}.packed_weight"] = quantized.packed_weight.detach()
                packed_state[f"{module_name}.scales"] = quantized.scales.detach()
        progress.update(weights[module_name])
        if directory is not None and (
            sum(tensor.nbytes for tensor in packed_state.values()) >= _PART_BYTES
        ):
            write_part()
    progress.close()
    if directory is not None and packed_state:
        write_part()

    return StreamingConversion(
        packed_state=packed_state,
        packed_files=tuple(packed_files),
        replaced_source_keys=tuple(source_keys.values()),
        source_tensor_bytes=sum(
            weights[name] * tensor_index[key][2] for name, key in source_keys.items()
        ),
    )


def build_transformers_streaming_checkpoint(
    model: torch.nn.Module,
    config: OrbitQuantConfig,
    checkpoint_files: list[Any],
    *,
    orbit_module_names: list[str],
    orbit_module_bits: dict[str, int] | None = None,
    adaln_module_names: list[str],
    base_model_prefix: str,
    quantization_device: torch.device | None,
) -> StreamingCheckpoint:
    # Windows does not delete a file while tensors are mapped to it. That must not cost the model.
    directory = tempfile.TemporaryDirectory(
        prefix="orbitquant-streaming-", ignore_cleanup_errors=True
    )
    try:
        conversion = _convert_streaming_checkpoint(
            model,
            config,
            checkpoint_files,
            orbit_module_names=orbit_module_names,
            orbit_module_bits=orbit_module_bits,
            adaln_module_names=adaln_module_names,
            base_model_prefix=base_model_prefix,
            quantization_device=quantization_device,
            apply_transformers_mapping=True,
            directory=Path(directory.name),
        )
    except BaseException:
        # A notebook keeps the exception, and with it this frame and the files.
        directory.cleanup()
        raise
    return StreamingCheckpoint(
        directory=directory,
        packed_files=conversion.packed_files,
        replaced_source_keys=conversion.replaced_source_keys,
        source_tensor_bytes=conversion.source_tensor_bytes,
    )


def build_diffusers_streaming_conversion(
    model: torch.nn.Module,
    config: OrbitQuantConfig,
    checkpoint_files: list[Any],
    *,
    orbit_module_names: list[str],
    orbit_module_bits: dict[str, int] | None = None,
    adaln_module_names: list[str],
    quantization_device: torch.device | None,
) -> StreamingConversion:
    return _convert_streaming_checkpoint(
        model,
        config,
        checkpoint_files,
        orbit_module_names=orbit_module_names,
        orbit_module_bits=orbit_module_bits,
        adaln_module_names=adaln_module_names,
        base_model_prefix="",
        quantization_device=quantization_device,
        apply_transformers_mapping=False,
    )


__all__ = [
    "StreamingCheckpoint",
    "StreamingConversion",
    "build_diffusers_streaming_conversion",
    "build_transformers_streaming_checkpoint",
]
