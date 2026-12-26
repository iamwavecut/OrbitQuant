"""Trellis search for STQ weight tiles (``orbitquant.codebooks.stq``).

A tile is a closed walk over trellis windows: consecutive windows share all but the bits that the
later one adds and the last window runs into the first. The search is a Viterbi pass
over every window in two rounds: a short pass across the closing point picks the window the walk
starts and ends with, then a full pass finds the best walk through it.
"""

from __future__ import annotations

import logging
from functools import cache

import torch

from orbitquant.codebooks.lloyd_max import LLOYD_MAX_BITS
from orbitquant.codebooks.stq import (
    TILE,
    TILE_VALUES,
    STQCodebook,
    get_stq_codebook,
    pack_stq_windows,
    supports_stq,
    tile_slot_positions,
)
from orbitquant.kernels import current_gpu
from orbitquant.kernels.cuda_stq import cuda_stq_available, encode_stq_with_cuda
from orbitquant.kernels.mps import mps_metal_available
from orbitquant.kernels.native_packed_matmul import (
    encode_stq_with_native_kernel,
    native_stq_available,
)
from orbitquant.kernels.provision import library_detail

logger = logging.getLogger("orbitquant")

# Weights on each side of the closing point that the first pass looks at.
_CLOSING_VALUES = 64
# The widths with a search in Triton and in Metal.
_SHADER_SEARCH_BITS = (2, 3, 4)
_TILES_PER_CHUNK = {"cpu": 16, "mps": 64, "cuda": 64}


def uses_stq(config, weight_bits: int | float, out_features: int, in_features: int) -> bool:
    """Whether a projection stores STQ tiles; every other one keeps Lloyd-Max indices."""
    stq = config.stores_stq(weight_bits) and supports_stq(weight_bits, out_features, in_features)
    if not stq and weight_bits not in LLOYD_MAX_BITS:
        raise ValueError(
            f"{weight_bits}-bit weights are STQ tiles, which need dimensions divisible by {TILE}, "
            f"got {out_features}x{in_features}"
        )
    return stq


def _viterbi(targets, table, energy, codebook, steps, closing=None):
    """Best windows for ``targets`` ``[B, T, V]`` at ``steps``; ``closing`` pins the window right
    before the first step and at the last one."""
    batch = targets.shape[0]
    ends = codebook.ends
    fresh = [end - start for start, end in zip([0, *ends], ends, strict=False)]
    fresh = [fresh[step] for step in steps]
    states = 1 << codebook.window_bits
    prefixes = states >> fresh[0]
    cost = targets.new_zeros((batch, prefixes))
    if closing is not None:
        cost.fill_(1e9).scatter_(1, (closing & (prefixes - 1))[:, None], 0.0)
    choices = []
    for position, step in enumerate(steps):
        distance = torch.addmm(energy, targets[:, step], table, alpha=-2.0)
        total = cost[:, :, None] + distance.view(batch, -1, 1 << fresh[position])
        if position + 1 < len(steps):
            # Windows that differ only in their oldest bits continue to the same prefix.
            cost, choice = total.view(batch, 1 << fresh[position + 1], -1).min(1)
            cost -= cost.amin(1, keepdim=True)
            choices.append(choice.to(torch.uint8))
    window = total.view(batch, states).argmin(1) if closing is None else closing
    path = [window]
    for choice, added in zip(reversed(choices), reversed(fresh), strict=False):
        prefix = window >> added
        oldest = choice.gather(1, prefix[:, None])[:, 0].long()
        window = (oldest << (codebook.window_bits - added)) | prefix
        path.append(window)
    return torch.stack(path[::-1], dim=1)


def search_stq_windows(slots: torch.Tensor, codebook: STQCodebook) -> torch.Tensor:
    """``[tiles, 256]`` unit-variance weights in stream order -> ``[tiles, windows]``."""
    device = slots.device
    shader = codebook.bits in _SHADER_SEARCH_BITS
    if shader and device.type == "cuda" and _triton_search_available():
        from orbitquant.kernels.triton_stq import search_stq_windows_with_triton

        with current_gpu(device):
            return search_stq_windows_with_triton(slots, codebook, _CLOSING_VALUES)
    if shader and device.type == "mps" and mps_metal_available():
        from orbitquant.kernels.mps_stq import search_stq_windows_with_mps

        return search_stq_windows_with_mps(slots, codebook, _CLOSING_VALUES)
    table = codebook.table.to(device).T.contiguous()
    energy = table.square().sum(0)
    steps = codebook.windows_per_tile
    margin = _CLOSING_VALUES // codebook.values_per_window
    around = [*range(steps - margin, steps), *range(margin)]
    result = torch.empty((len(slots), steps), dtype=torch.int64, device=device)
    chunk = _TILES_PER_CHUNK.get(device.type, 64)
    for start in range(0, len(slots), chunk):
        part = slots[start : start + chunk].reshape(-1, steps, codebook.values_per_window)
        closing = _viterbi(part, table, energy, codebook, around)[:, margin - 1]
        result[start : start + chunk] = _viterbi(
            part, table, energy, codebook, range(steps), closing
        )
    return result


@cache
def _triton_search_available() -> bool:
    try:
        from orbitquant.kernels import triton_stq  # noqa: F401
    except (ImportError, RuntimeError):
        return False
    return True


def stq_encoder(device: torch.device, bits: int | float = 4) -> str:
    """The implementation that :func:`encode_stq` uses on ``device``. All find the same tiles."""
    shader = bits in _SHADER_SEARCH_BITS
    if device.type == "cuda" and cuda_stq_available(device):
        return "nvrtc_cuda"
    if shader and device.type == "cuda" and _triton_search_available():
        return "triton_rocm" if getattr(torch.version, "hip", None) else "triton_cuda"
    if shader and device.type == "mps" and mps_metal_available():
        return "metal"
    if (device.type == "cpu" or not shader) and native_stq_available():
        return "native_cpu"
    return "torch_reference"


@cache
def _warn_reference_search(device_type: str) -> None:
    if native_stq_available():
        advice = "quantization_device='cpu' uses the compiled search"
    else:
        advice = f"The native CPU library is not available: {library_detail('cpu')}"
    logger.warning(
        "STQ weights quantize with the PyTorch search on %s, which is many times slower than the "
        "compiled ones. %s. weight_quantizer='lloyd_max' needs no search.",
        device_type,
        advice,
    )


def encode_stq(weight: torch.Tensor, *, bits: int | float) -> torch.Tensor:
    """``[out, in]`` weights of unit variance -> packed UINT8 tiles."""
    codebook = get_stq_codebook(bits)
    out_features, in_features = weight.shape
    if out_features % TILE or in_features % TILE:
        raise ValueError(f"STQ tiles need dimensions divisible by {TILE}")
    encoder = stq_encoder(weight.device, bits)
    if encoder == "native_cpu":
        return encode_stq_with_native_kernel(weight.to("cpu"), bits=bits).to(weight.device)
    if encoder == "nvrtc_cuda":
        return encode_stq_with_cuda(weight, codebook)
    if encoder == "torch_reference":
        _warn_reference_search(weight.device.type)
    tiles = weight.to(torch.float32).reshape(out_features // TILE, TILE, in_features // TILE, TILE)
    slots = tiles.transpose(1, 2).reshape(-1, TILE_VALUES)
    slots = slots[:, tile_slot_positions().to(weight.device)]
    return pack_stq_windows(search_stq_windows(slots, codebook), codebook).reshape(-1)


__all__ = ["encode_stq", "search_stq_windows", "stq_encoder", "uses_stq"]
