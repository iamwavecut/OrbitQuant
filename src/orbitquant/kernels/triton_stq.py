"""Triton kernels of STQ weight tiles: the INT8 decoder and the trellis search."""

from __future__ import annotations

from functools import cache

import torch

from orbitquant.codebooks.stq import (
    HASH,
    INT8_FACTOR,
    STQCodebook,
    get_stq_codebook,
)
from orbitquant.kernels.cuda_stq import search_batch
from orbitquant.kernels.triton_cuda import _load_triton

triton, tl = _load_triton()

try:
    from triton.language.extra import libdevice
except ImportError:  # Triton builds without the dispatching module
    from triton.language.extra.cuda import libdevice


@triton.jit
def _half_sum(product):
    low = (product & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
    high = (product >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return (low + high).to(tl.float32) * 4096.0


@triton.jit
def _decode_stq_kernel(
    words_ptr,
    out_ptr,
    in_features,
    columns,
    factor,
    RATE: tl.constexpr,
    VALUES: tl.constexpr,
    TURN: tl.constexpr,
    MULTIPLIER: tl.constexpr,
    MASK: tl.constexpr,
    ROTATED_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    inputs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = inputs < in_features
    r = row & 15
    i = inputs & 15
    slot = 32 * (r & 7) + 8 * ((i & 7) >> 1) + 4 * (r >> 3) + 2 * (i >> 3) + (i & 1)
    # Stream position of the 16-bit window the slot reads, wrapping around the tile.
    # RATE is the bits of 16 weights.
    WORDS: tl.constexpr = RATE // 2
    start = (slot // VALUES + 1) * RATE * VALUES // 16 - 16
    start = tl.where(start < 0, start + 32 * WORDS, start)
    first = start >> 5
    second = tl.where(first + 1 == WORDS, 0, first + 1)
    offset = (start & 31).to(tl.uint32)
    base = ((row >> 4) * columns + (inputs >> 4)).to(tl.int64) * WORDS
    high = tl.load(words_ptr + base + first, mask=mask, other=0).to(tl.uint32)
    low = tl.load(words_ptr + base + second, mask=mask, other=0).to(tl.uint32)
    pair = (high << offset) | ((low >> 1) >> (31 - offset))
    window = pair >> 16
    if VALUES == 2:
        product = window * MULTIPLIER
        rotated = (product << TURN) | (product >> (32 - TURN))
        product = tl.where((i & 1) == 0, product & MASK, rotated & ROTATED_MASK)
    else:
        product = ((window & 0x7FFF) * MULTIPLIER) & MASK
    codes = libdevice.rint(_half_sum(product.to(tl.uint32)) * factor)
    tl.store(
        out_ptr + row.to(tl.int64) * in_features + inputs, codes.to(tl.int8), mask=mask
    )


def decode_stq_to_int8_with_triton(
    packed: torch.Tensor,
    *,
    bits: int | float,
    out_features: int,
    in_features: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Packed STQ tiles -> INT8 codes ``[out, in]`` (``STQCodebook.int8_scale`` apart from
    unit-variance weights)."""
    if out is None:
        out = torch.empty((out_features, in_features), device=packed.device, dtype=torch.int8)
    flat = packed.reshape(-1)
    if flat.storage_offset() % 4:
        flat = flat.clone()
    block = 256
    multiplier, masks, turn = HASH[bits]
    _decode_stq_kernel[(out_features, triton.cdiv(in_features, block))](
        flat.view(torch.int32),
        out,
        in_features,
        in_features // 16,
        INT8_FACTOR[bits],
        RATE=int(16 * bits),
        VALUES=len(masks),
        TURN=turn,
        MULTIPLIER=multiplier,
        MASK=masks[0],
        ROTATED_MASK=masks[-1],
        BLOCK=block,
        num_warps=4,
        # Contraction would fold the binary16 rounding of the codebook sum.
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _stq_step_kernel(
    targets_ptr,
    table_ptr,
    cost_ptr,
    next_ptr,
    choices_ptr,
    step,
    position,
    STEPS: tl.constexpr,
    VALUES: tl.constexpr,
    FRESH: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    PREFIXES: tl.constexpr = 1 << (WINDOW - FRESH)
    tile = tl.program_id(0).to(tl.int64)
    prefix = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x0 = tl.load(targets_ptr + (tile * STEPS + step) * VALUES)
    x1 = tl.load(targets_ptr + (tile * STEPS + step) * VALUES + VALUES - 1)
    best = tl.full((BLOCK,), 1e30, dtype=tl.float32)
    choice = tl.zeros((BLOCK,), dtype=tl.int32)
    for branch in tl.static_range(0, 1 << FRESH):
        window = (branch << (WINDOW - FRESH)) | prefix
        total = tl.load(cost_ptr + tile * PREFIXES + (window >> FRESH))
        d0 = tl.load(table_ptr + window * VALUES) - x0
        total += d0 * d0
        if VALUES == 2:
            d1 = tl.load(table_ptr + window * VALUES + 1) - x1
            total += d1 * d1
        choice = tl.where(total < best, branch, choice)
        best = tl.minimum(best, total)
    tl.store(next_ptr + tile * PREFIXES + prefix, best)
    tl.store(
        choices_ptr + (tile * STEPS + position) * PREFIXES + prefix, choice.to(tl.uint8)
    )


@cache
def _table(bits: int, device: str) -> torch.Tensor:
    return get_stq_codebook(bits).table.to(device).contiguous()


def _viterbi(targets, codebook, order, closing=None):
    table = _table(codebook.bits, str(targets.device))
    tiles, steps, fresh = len(targets), codebook.windows_per_tile, codebook.fresh_bits
    prefixes = (1 << codebook.window_bits) >> fresh
    cost = targets.new_zeros((tiles, prefixes))
    if closing is not None:
        cost.fill_(1e9).scatter_(1, (closing & (prefixes - 1))[:, None], 0.0)
    following = torch.empty_like(cost)
    choices = torch.empty((tiles, steps, prefixes), device=targets.device, dtype=torch.uint8)
    block = 128
    for position, step in enumerate(order[:-1]):
        _stq_step_kernel[(tiles, prefixes // block)](
            targets,
            table,
            cost,
            following,
            choices,
            step,
            position,
            STEPS=steps,
            VALUES=codebook.values_per_window,
            FRESH=fresh,
            WINDOW=codebook.window_bits,
            BLOCK=block,
            num_warps=4,
            enable_fp_fusion=True,
        )
        cost, following = following, cost
    if closing is None:
        last = targets.reshape(tiles, steps, -1)[:, order[-1]]
        closing = torch.cat(
            [
                (
                    c.repeat_interleave(1 << fresh, dim=1)
                    + (table[None] - x[:, None]).square().sum(-1)
                ).argmin(1)
                for c, x in zip(cost.split(64), last.split(64), strict=True)
            ]
        )
    path = [closing]
    rows = torch.arange(tiles, device=targets.device)
    for position in range(len(order) - 2, -1, -1):
        prefix = path[-1] >> fresh
        oldest = choices[rows, position, prefix].long()
        path.append((oldest << (codebook.window_bits - fresh)) | prefix)
    return torch.stack(path[::-1], dim=1)


def search_stq_windows_with_triton(
    slots: torch.Tensor, codebook: STQCodebook, closing_values: int
) -> torch.Tensor:
    """``orbitquant.trellis.search_stq_windows`` on a CUDA device."""
    steps = codebook.windows_per_tile
    margin = closing_values // codebook.values_per_window
    around = [*range(steps - margin, steps), *range(margin)]
    # Back pointers, path costs and temporaries of one tile.
    tile_bytes = (steps + 32) << (codebook.window_bits - codebook.fresh_bits)
    result = []
    for part in slots.to(torch.float32).split(search_batch(slots.device, tile_bytes)):
        part = part.contiguous()
        closing = _viterbi(part, codebook, around)[:, margin - 1]
        result.append(_viterbi(part, codebook, list(range(steps)), closing))
    return torch.cat(result)


__all__ = ["decode_stq_to_int8_with_triton", "search_stq_windows_with_triton"]
