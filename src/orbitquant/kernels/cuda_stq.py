"""STQ trellis search on NVIDIA GPUs with the CUDA kernels of the ``orbitquant_stq`` library.

NVRTC, which PyTorch ships on Linux and Windows, compiles the kernels at first use, so the search
needs neither nvcc nor Triton. Both libraries are called through ctypes.
"""

from __future__ import annotations

import ctypes
import logging
import re
import sys
from functools import cache

import torch

from orbitquant.codebooks.stq import HASH, TILE, UNIT_SCALE, STQCodebook, packed_bytes
from orbitquant.kernels.native_ops import stq_width
from orbitquant.kernels.provision import kernel_source_root

logger = logging.getLogger(__name__)

_THREADS = 512
# The widths (``stq_width``) with a search of their own, which is faster than the one for any width.
_OWN_SEARCH = (2, 3, 4, 5, 24, 28, 40)
# Costs of the search for any width that fit into the shared memory: kSharedCosts of the library.
_SHARED_COSTS = 4096
# More tiles than a GPU searches at once; each needs up to 4 MiB for its back pointers.
_MAX_TILES = 1024


class _Format(ctypes.Structure):
    _fields_ = [
        ("bits", ctypes.c_int),
        ("window_bits", ctypes.c_int),
        ("values_per_window", ctypes.c_int),
    ]


class _Codebook(ctypes.Structure):
    _fields_ = [
        ("multiplier", ctypes.c_uint32),
        ("masks", ctypes.c_uint32 * 2),
        ("turn", ctypes.c_int),
    ]


def _load(names: tuple[str, ...]) -> ctypes.CDLL:
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError(f"none of the libraries {', '.join(names)} can be loaded")


@cache
def _driver() -> ctypes.CDLL:
    return _load(("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1",))


@cache
def _nvrtc() -> ctypes.CDLL:
    major = str(torch.version.cuda).split(".")[0]
    if sys.platform == "win32":
        return _load((f"nvrtc64_{major}0_0.dll", f"nvrtc64_{major}2_0.dll"))
    return _load((f"libnvrtc.so.{major}", f"libnvrtc.so.{major}.2", "libnvrtc.so"))


def _search_width(bits: int | float) -> int | None:
    """What :func:`_compile` takes for this width: None is the search for any width."""
    width = stq_width(bits)
    return width if width in _OWN_SEARCH else None


def _check(status: int, what: str) -> None:
    if status:
        raise RuntimeError(f"STQ CUDA search: {what} failed with code {status}")


def _source() -> str:
    root = kernel_source_root()
    if root is None:
        raise RuntimeError("the STQ CUDA kernel sources are not installed")
    include = root / "orbitquant_stq" / "include" / "orbitquant"
    text = "".join(
        (include / name).read_text(encoding="utf-8") for name in ("stq_format.h", "stq_kernels.cuh")
    )
    return re.sub(r'^#(pragma once|include "orbitquant/.*")$', "", text, flags=re.MULTILINE)


@cache
def _compile(width: int | None, architecture: str) -> tuple[bytes, bytes]:
    """Cubin and mangled name of the encoder of one ``stq_width``, or of the one for any width."""
    nvrtc = _nvrtc()
    program = ctypes.c_void_p()
    kernel = "encode_any_kernel<>" if width is None else f"encode_kernel<{width}>"
    expression = f"orbitquant::stq::cuda::{kernel}".encode()
    _check(
        nvrtc.nvrtcCreateProgram(
            ctypes.byref(program), _source().encode(), b"orbitquant_stq.cu", 0, None, None
        ),
        "nvrtcCreateProgram",
    )
    try:
        _check(nvrtc.nvrtcAddNameExpression(program, expression), "nvrtcAddNameExpression")
        flags = (b"-std=c++17", f"--gpu-architecture={architecture}".encode())
        options = (ctypes.c_char_p * len(flags))(*flags)
        size = ctypes.c_size_t()
        if nvrtc.nvrtcCompileProgram(program, len(flags), options):
            nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"STQ CUDA search does not compile:\n{log.value.decode()}")
        name = ctypes.c_char_p()
        _check(
            nvrtc.nvrtcGetLoweredName(program, expression, ctypes.byref(name)),
            "nvrtcGetLoweredName",
        )
        _check(nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size)), "nvrtcGetCUBINSize")
        binary = ctypes.create_string_buffer(size.value)
        _check(nvrtc.nvrtcGetCUBIN(program, binary), "nvrtcGetCUBIN")
        return binary.raw, name.value
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))


@cache
def _kernel(width: int | None, device: int) -> ctypes.c_void_p:
    major, minor = torch.cuda.get_device_capability(device)
    binary, name = _compile(width, f"sm_{major}{minor}")
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    _check(_driver().cuModuleLoadData(ctypes.byref(module), binary), "cuModuleLoadData")
    _check(
        _driver().cuModuleGetFunction(ctypes.byref(function), module, name), "cuModuleGetFunction"
    )
    return function


@cache
def _available(device: int) -> bool:
    if getattr(torch.version, "hip", None) or torch.version.cuda is None:
        return False
    try:
        with torch.cuda.device(device):
            torch.cuda.mem_get_info(device)  # creates the context that the driver calls use
            _kernel(4, device)
    except (OSError, RuntimeError, AttributeError) as error:
        logger.warning("STQ weights quantize without the fast CUDA search: %s", error)
        return False
    return True


def cuda_stq_available(device: torch.device) -> bool:
    """Whether the kernels compile and load on ``device``."""
    return _available(torch.cuda.current_device() if device.index is None else device.index)


def search_batch(device: torch.device, tile_bytes: int, maximum: int = _MAX_TILES) -> int:
    """Tiles to search at once: at most half of the free memory, and at least one tile."""
    free = torch.cuda.mem_get_info(device)[0]
    free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return max(1, min(maximum, free // 2 // tile_bytes))


def encode_stq_with_cuda(weight: torch.Tensor, codebook: STQCodebook) -> torch.Tensor:
    """``orbitquant.trellis.encode_stq`` on a CUDA device."""
    weight = weight.to(torch.float32).contiguous()
    outputs, inputs = weight.shape
    rows, columns = outputs // TILE, inputs // TILE
    tiles, bits, device = rows * columns, codebook.bits, weight.device
    prefixes = 1 << (codebook.window_bits - codebook.fresh_bits)
    own_search = _search_width(bits) is not None
    tile_bytes = codebook.windows_per_tile * prefixes
    if not own_search and prefixes > _SHARED_COSTS:
        tile_bytes += 8 * prefixes
    batch = min(tiles, search_batch(device, tile_bytes))
    with torch.cuda.device(device):
        kernel = _kernel(_search_width(bits), device.index)
        leading = ()
        if not own_search:
            multiplier, masks, turn = HASH[bits]
            leading = (
                _Format(stq_width(bits), codebook.window_bits, codebook.values_per_window),
                _Codebook(multiplier, (masks[0], masks[-1]), turn),
            )
        packed = torch.empty(
            packed_bytes(outputs * inputs, bits), dtype=torch.uint8, device=device
        )
        workspace = torch.empty(batch * tile_bytes, dtype=torch.uint8, device=device)
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        for first in range(0, tiles, batch):
            values = (
                *leading,
                ctypes.c_void_p(weight.data_ptr()),
                ctypes.c_int64(inputs),
                ctypes.c_int64(rows),
                ctypes.c_int64(columns),
                ctypes.c_int64(first),
                ctypes.c_bool(True),
                ctypes.c_float(1.0 / UNIT_SCALE[bits]),
                ctypes.c_void_p(packed.data_ptr()),
                ctypes.c_void_p(workspace.data_ptr()),
            )
            arguments = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
            blocks = min(batch, tiles - first)
            _check(
                _driver().cuLaunchKernel(
                    kernel, blocks, 1, 1, _THREADS, 1, 1, 0, stream, arguments, None
                ),
                "cuLaunchKernel",
            )
    return packed


__all__ = ["cuda_stq_available", "encode_stq_with_cuda", "search_batch"]
