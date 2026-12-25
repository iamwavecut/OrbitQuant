from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from typing import Any, ClassVar

import torch
from filelock import FileLock, Timeout
from safetensors import SafetensorError, safe_open
from safetensors.torch import load, load_file, save_file

from orbitquant.adaln import RTNInt4Linear
from orbitquant.config import OrbitQuantConfig
from orbitquant.layers import OrbitQuantLinear
from orbitquant.linear_adapters import linear_module_spec
from orbitquant.parallel import map_in_order, quantization_devices
from orbitquant.progress import quantization_progress

logger = logging.getLogger("orbitquant")

_DTYPE_SIZES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
}
# Converted tensors go to a file at about this size, or after this time: an interruption costs no
# more work than that.
_PART_BYTES = 5_000_000_000
_PART_SECONDS = 300.0


class ConversionDirectory:
    """Files with converted weights, until the model has loaded them.

    Its name follows from the source weights and the settings, so the same conversion finds the
    files of a run that did not finish. A second process that runs it at the same time gets a
    directory of its own, which does not outlive it.
    """

    # The open directories of this process, by path and thread.
    _open: ClassVar[dict[tuple[Path, int], ConversionDirectory]] = {}

    def __init__(self, identity: str):
        root = Path(
            os.environ.get("ORBITQUANT_CONVERSION_DIR") or "~/.cache/orbitquant/conversions"
        ).expanduser()
        self._lock: FileLock | None = None
        self._key = root / identity, threading.get_ident()
        previous = self._open.get(self._key)
        if previous is not None:
            # The load after that conversion failed: the thread would not be here otherwise.
            previous.keep(silent=True)
        try:
            root.mkdir(parents=True, exist_ok=True)
            lock = FileLock(root / f"{identity}.lock")
            lock.acquire(timeout=0)
            self._lock = lock
            self.path = root / identity
            self.path.mkdir(exist_ok=True)
        except (OSError, NotImplementedError, Timeout) as error:
            # Another process has it, or the directory does not take files.
            parent = root if isinstance(error, Timeout) else None
            self.path = Path(tempfile.mkdtemp(prefix="orbitquant-", dir=parent))
        self._open[self._key] = self
        atexit.register(self.keep)

    @property
    def resumable(self) -> bool:
        return self._lock is not None

    def parts(self) -> list[Path]:
        return sorted(self.path.glob("orbitquant-streaming-*.safetensors"))

    def cleanup(self) -> None:
        if not self._close():
            return
        # Windows does not delete a file while tensors are mapped to it. That must not cost the
        # model.
        shutil.rmtree(self.path, ignore_errors=True)
        self._release()

    def keep(self, silent: bool = False) -> None:
        """Leave the finished files to the next run, after an error."""
        parts = self.parts()
        if not self.resumable or not parts:
            self.cleanup()
            return
        if not self._close():
            return
        if not silent:
            logger.warning(
                "%.1f GB of converted weights are in %s. The same conversion continues from them; "
                "delete the directory if you do not need it.",
                sum(part.stat().st_size for part in parts) / 1e9,
                self.path,
            )
        self._release()

    def _close(self) -> bool:
        """False if it is closed already: the files may belong to another run by now."""
        atexit.unregister(self.keep)
        if self._open.get(self._key) is not self:
            return False
        del self._open[self._key]
        return True

    def _release(self) -> None:
        # The empty lock file stays: another process may have it open, and would lock a file that a
        # third one no longer sees.
        if self._lock is not None:
            self._lock.release()
            self._lock = None


@dataclass(frozen=True)
class StreamingCheckpoint:
    directory: ConversionDirectory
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
    directory: ConversionDirectory | None = None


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


def _missing_space(directory: Path, needed: int) -> str | None:
    free = shutil.disk_usage(directory).free
    if needed <= free:
        return None
    return (
        f"the converted weights need {needed / 1e9:.1f} GB in {directory.parent}, which has "
        f"{free / 1e9:.1f} GB free; set ORBITQUANT_CONVERSION_DIR to a directory on another disk"
    )


def _write_part(state: dict[str, torch.Tensor], path: Path) -> None:
    """A file that is there is complete, even after a power failure."""
    partial = path.with_suffix(".partial")
    save_file(state, partial, metadata={"format": "pt"})
    with partial.open("rb+") as file:
        os.fsync(file.fileno())
    partial.replace(path)


def _finished_tensors(parts: list[Path]) -> set[str]:
    names: set[str] = set()
    for part in parts:
        try:
            with safe_open(part, framework="pt", device="cpu") as handle:
                names.update(handle.keys())
        except (OSError, SafetensorError):
            part.unlink()
    return names


class _Conversion:
    """The selected weights of a checkpoint and what each of them becomes."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: OrbitQuantConfig,
        checkpoint_files: list[Any],
        *,
        orbit_module_names: list[str],
        orbit_module_bits: dict[str, int] | None,
        adaln_module_names: list[str],
        base_model_prefix: str,
        quantization_device: torch.device | None,
        every_gpu: bool,
        apply_transformers_mapping: bool,
    ):
        self.model, self.config = model, config
        self.device, self.every_gpu = quantization_device, every_gpu
        self.orbit_bits = dict.fromkeys(orbit_module_names, config.weight_bits)
        self.orbit_bits |= orbit_module_bits or {}
        self.tensor_index = _tensor_index(checkpoint_files)
        target_to_source = {key: key for key in self.tensor_index}
        if apply_transformers_mapping:
            target_to_source = self._transformers_mapping() | target_to_source
        self.source_keys = {
            name: self._source_key(name, target_to_source, base_model_prefix)
            for name in orbit_module_names + adaln_module_names
        }
        self.weights = {
            name: prod(self.tensor_index[key][1]) for name, key in self.source_keys.items()
        }

    def _transformers_mapping(self) -> dict[str, str]:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import (
            WeightConverter,
            WeightRenaming,
            rename_source_key,
        )

        model_conversions = get_model_conversion_mapping(self.model, hf_quantizer=None)
        renamings = [item for item in model_conversions if isinstance(item, WeightRenaming)]
        converters = [item for item in model_conversions if isinstance(item, WeightConverter)]
        meta_state_dict = self.model.state_dict()
        mapping: dict[str, str] = {}
        for source_key in self.tensor_index:
            target_key, _ = rename_source_key(
                source_key,
                renamings,
                converters,
                base_model_prefix=getattr(self.model, "base_model_prefix", ""),
                meta_state_dict=meta_state_dict,
            )
            mapping.setdefault(target_key, source_key)
        return mapping

    def _source_key(
        self, module_name: str, target_to_source: dict[str, str], base_model_prefix: str
    ) -> str:
        candidates = [f"{module_name}.weight"]
        if base_model_prefix and module_name.startswith(f"{base_model_prefix}."):
            candidates.append(f"{module_name.removeprefix(f'{base_model_prefix}.')}.weight")
        for key in candidates:
            if key in target_to_source:
                return target_to_source[key]
        raise RuntimeError(
            f"OrbitQuant could not find a safetensors source for {module_name}.weight"
        )

    def identity(self) -> str:
        """A name for this conversion: the same source files, weights and settings give the same
        one."""
        from orbitquant import __version__

        files = {}
        for name in sorted({path for path, _, _ in self.tensor_index.values()}):
            path = Path(name).resolve()
            status = path.stat()
            files[str(path)] = [status.st_size, status.st_mtime_ns]
        content = {
            "version": __version__,
            "config": self.config.to_dict(),
            "files": files,
            "weights": {
                name: [key, self.orbit_bits.get(name)] for name, key in self.source_keys.items()
            },
        }
        text = json.dumps(content, sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:24]

    def stored_bytes(self, names: list[str]) -> int:
        # A BF16 scale per group of the 4-bit AdaLN weights.
        adaln_bits = 4 + 16 / self.config.adaln_group_size
        bits = {name: self.orbit_bits.get(name, adaln_bits) for name in names}
        return int(sum(self.weights[name] * bits[name] / 8 for name in names))

    def convert(self, module_name: str, device: torch.device | None) -> dict[str, torch.Tensor]:
        module = self.model.get_submodule(module_name)
        source_key = self.source_keys[module_name]
        spec = linear_module_spec(module)
        if spec is None:
            raise TypeError(f"no OrbitQuant linear adapter registered for {type(module).__name__}")
        with torch.device("cpu"), safe_open(
            self.tensor_index[source_key][0], framework="pt", device="cpu"
        ) as handle:
            weight = _SafetensorsCanonicalRows(handle.get_slice(source_key), spec.weight_layout)
            config, layer = self.config, RTNInt4Linear
            if module_name in self.orbit_bits:
                layer = OrbitQuantLinear
                if self.orbit_bits[module_name] != config.weight_bits:
                    config = replace(config, weight_bits=self.orbit_bits[module_name])
            quantized = layer.from_weight(
                weight,
                bias=None,
                in_features=weight.shape[1],
                out_features=weight.shape[0],
                source_weight_layout=spec.weight_layout,
                config=config,
                module_name=module_name,
                quantization_device=device,
            )
        if layer is RTNInt4Linear:
            names = ("packed_weight", "scales")
        elif quantized.debug_weight is not None:
            names = ("debug_weight",)
        else:
            names = ("packed_weight_indices", "row_norms")
        return {f"{module_name}.{name}": getattr(quantized, name).detach() for name in names}

    def run(self, directory: Path, *, needs_files: bool) -> StreamingConversion:
        """Convert the weights with one source mapping per device open at a time.

        The converted tensors go to files in ``directory``, and weights that already are in such
        files are not converted again. Unless the loader ``needs_files``, tensors that the disk does
        not take stay in memory.
        """
        packed_state: dict[str, torch.Tensor] = {}
        packed_files = sorted(directory.glob("orbitquant-streaming-*.safetensors"))
        finished = {key.rpartition(".")[0] for key in _finished_tensors(packed_files)}
        packed_files = [path for path in packed_files if path.exists()]
        names = [name for name in self.source_keys if name not in finished]
        writes = True
        problem = _missing_space(directory, self.stored_bytes(names))
        if problem is not None:
            if needs_files:
                raise RuntimeError(problem)
            writes = False
        first_number = int(packed_files[-1].stem.rpartition("-")[2]) + 1 if packed_files else 1
        written = 0

        def write_part() -> None:
            nonlocal written, writes
            path = directory / f"orbitquant-streaming-{first_number + written:05d}.safetensors"
            try:
                _write_part(packed_state, path)
            except (OSError, SafetensorError) as error:
                if needs_files:
                    raise
                logger.warning("The converted weights stay in memory: %s", error)
                writes = False
                return
            packed_files.append(path)
            packed_state.clear()
            written += 1

        devices = quantization_devices(self.device, every_gpu=self.every_gpu)
        total, left = sum(self.weights.values()), sum(self.weights[name] for name in names)
        label = self.device if len(devices) == 1 else f"{len(devices)} GPUs"
        progress = quantization_progress(total, label)
        progress.update(total - left)
        if left < total:
            logger.info("%.0f%% of the weights are converted already", 100 * (1 - left / total))
        last_write = time.monotonic()
        try:
            for name, tensors in map_in_order(self.convert, names, devices):
                packed_state.update(tensors)
                progress.update(self.weights[name])
                if writes and (
                    sum(tensor.nbytes for tensor in packed_state.values()) >= _PART_BYTES
                    or time.monotonic() - last_write >= _PART_SECONDS
                ):
                    write_part()
                    last_write = time.monotonic()
        except BaseException:
            if writes and packed_state:
                with suppress(Exception):
                    write_part()
            raise
        finally:
            progress.close()
        if writes and packed_state:
            write_part()

        return StreamingConversion(
            packed_state=packed_state,
            packed_files=tuple(packed_files),
            replaced_source_keys=tuple(self.source_keys.values()),
            source_tensor_bytes=sum(
                self.weights[name] * self.tensor_index[key][2]
                for name, key in self.source_keys.items()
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
    every_gpu: bool = False,
) -> StreamingCheckpoint:
    conversion = _Conversion(
        model,
        config,
        checkpoint_files,
        orbit_module_names=orbit_module_names,
        orbit_module_bits=orbit_module_bits,
        adaln_module_names=adaln_module_names,
        base_model_prefix=base_model_prefix,
        quantization_device=quantization_device,
        every_gpu=every_gpu,
        apply_transformers_mapping=True,
    )
    directory = ConversionDirectory(conversion.identity())
    try:
        result = conversion.run(directory.path, needs_files=True)
    except BaseException:
        directory.keep()
        raise
    return StreamingCheckpoint(
        directory=directory,
        packed_files=result.packed_files,
        replaced_source_keys=result.replaced_source_keys,
        source_tensor_bytes=result.source_tensor_bytes,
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
    every_gpu: bool = False,
) -> StreamingConversion:
    conversion = _Conversion(
        model,
        config,
        checkpoint_files,
        orbit_module_names=orbit_module_names,
        orbit_module_bits=orbit_module_bits,
        adaln_module_names=adaln_module_names,
        base_model_prefix="",
        quantization_device=quantization_device,
        every_gpu=every_gpu,
        apply_transformers_mapping=False,
    )
    directory = ConversionDirectory(conversion.identity())
    try:
        # The files only serve a later run: the loader takes the tensors from the memory.
        result = conversion.run(directory.path, needs_files=False)
        state = dict(result.packed_state)
        for path in result.packed_files:
            # Windows cannot delete a file that tensors are mapped to.
            state |= load(path.read_bytes()) if os.name == "nt" else load_file(path)
    except BaseException:
        directory.keep()
        raise
    return replace(result, packed_state=state, directory=directory)


__all__ = [
    "ConversionDirectory",
    "StreamingCheckpoint",
    "StreamingConversion",
    "build_diffusers_streaming_conversion",
    "build_transformers_streaming_checkpoint",
]
