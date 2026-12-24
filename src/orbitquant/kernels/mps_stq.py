"""Metal kernels of STQ weight tiles: the trellis search and the decoder."""

from __future__ import annotations

from functools import cache

import torch

from orbitquant.codebooks.stq import TILE_VALUES, STQCodebook, get_stq_codebook

_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

// One step of the search for every tile: thread (prefix, tile) keeps the cheapest of the BRANCHES
// windows that run into its prefix. A window continues the prefix made of its older bits.
template <int VALUES, int FRESH, int WINDOW>
inline void orbitquant_stq_step(
    const device float* targets, const device float* table, const device float* cost,
    device float* next, device uchar* choices, constant int& step, constant int& steps,
    constant int& position, uint2 at) {
  constexpr int prefixes = 1 << (WINDOW - FRESH);
  const int prefix = int(at.x), tile = int(at.y);
  const device float* x = targets + (tile * steps + step) * VALUES;
  const device float* carried = cost + tile * prefixes;
  const float x0 = x[0], x1 = VALUES > 1 ? x[1] : 0.0f;
  float best = INFINITY;
  uint choice = 0;
  for (int branch = 0; branch < (1 << FRESH); ++branch) {
    const int window = (branch << (WINDOW - FRESH)) | prefix;
    const float d0 = table[window * VALUES] - x0;
    const float d1 = VALUES > 1 ? table[window * VALUES + 1] - x1 : 0.0f;
    const float total = carried[window >> FRESH] + d0 * d0 + d1 * d1;
    choice = select(choice, uint(branch), total < best);
    best = min(best, total);
  }
  next[tile * prefixes + prefix] = best;
  choices[(position * prefixes + prefix) + tile * steps * prefixes] = uchar(choice);
}

#define ORBITQUANT_STQ_STEP(NAME, VALUES, FRESH, WINDOW)                                        \
kernel void NAME(const device float* targets [[buffer(0)]],                                     \
    const device float* table [[buffer(1)]],                                                     \
    const device float* cost [[buffer(2)]], device float* next [[buffer(3)]],                    \
    device uchar* choices [[buffer(4)]], constant int& step [[buffer(5)]],                       \
    constant int& steps [[buffer(6)]], constant int& position [[buffer(7)]],                     \
    uint2 at [[thread_position_in_grid]]) {                                                      \
  orbitquant_stq_step<VALUES, FRESH, WINDOW>(targets, table, cost, next, choices, step, steps,   \
                                             position, at);                                      \
}
ORBITQUANT_STQ_STEP(orbitquant_stq_step_w2, 2, 4, 16)
ORBITQUANT_STQ_STEP(orbitquant_stq_step_w3, 1, 3, 15)
ORBITQUANT_STQ_STEP(orbitquant_stq_step_w4, 1, 4, 15)

// Walks the choices of `count` steps back from the window of the last one.
kernel void orbitquant_stq_trace(
    const device uchar* choices [[buffer(0)]], device int* path [[buffer(1)]],
    constant int& steps [[buffer(2)]], constant int& count [[buffer(3)]],
    constant int& fresh [[buffer(4)]], constant int& window_bits [[buffer(5)]],
    uint tile [[thread_position_in_grid]]) {
  const int prefixes = 1 << (window_bits - fresh);
  const device uchar* tile_choices = choices + int(tile) * steps * prefixes;
  device int* tile_path = path + int(tile) * steps;
  int window = tile_path[count - 1];
  for (int k = count - 2; k >= 0; --k) {
    const int prefix = window >> fresh;
    window = (int(tile_choices[k * prefixes + prefix]) << (window_bits - fresh)) | prefix;
    tile_path[k] = window;
  }
}

// Weights [out, in] of a tile matrix; thread = (slot, tile).
template <typename value_t, typename out_t>
inline void orbitquant_stq_decode_impl(
    const device uint* words, const device value_t* table, const device float* row_scales,
    device out_t* output, constant int& in_features, constant int& bits, uint2 at) {
  const int values = bits == 2 ? 2 : 1, slot = int(at.x), tile = int(at.y);
  const int total = 256 * bits, count = total / 32, columns = in_features / 16;
  const int start = ((slot / values + 1) * bits * values - 16 + total) % total;
  const int first = start >> 5, offset = start & 31;
  const device uint* tile_words = words + tile * count;
  const uint high = tile_words[first] << offset;
  const uint low = offset == 0 ? 0u : tile_words[(first + 1) % count] >> (32 - offset);
  const uint window = ((high | low) >> 16) & (bits == 2 ? 0xFFFFu : 0x7FFFu);
  const int row = (tile / columns) * 16 + slot / 32 + 8 * ((slot % 8) / 4);
  const int column = (tile % columns) * 16 + 2 * ((slot / 8) % 4) + (slot & 1) +
      8 * ((slot >> 1) & 1);
  output[row * in_features + column] =
      out_t(float(table[int(window) * values + slot % values]) * row_scales[row]);
}

#define ORBITQUANT_STQ_DECODE(NAME, OUT)                                                        \
kernel void NAME(const device uint* words [[buffer(0)]], const device float* table [[buffer(1)]], \
    const device float* row_scales [[buffer(2)]], device OUT* output [[buffer(3)]],              \
    constant int& in_features [[buffer(4)]], constant int& bits [[buffer(5)]],                   \
    uint2 at [[thread_position_in_grid]]) {                                                      \
  orbitquant_stq_decode_impl<float, OUT>(words, table, row_scales, output, in_features, bits, at); \
}
ORBITQUANT_STQ_DECODE(orbitquant_stq_decode_f32, float)
ORBITQUANT_STQ_DECODE(orbitquant_stq_decode_f16, half)
ORBITQUANT_STQ_DECODE(orbitquant_stq_decode_bf16, bfloat)
"""

_TILES_PER_CHUNK = 256
_DECODE_KERNELS = {
    torch.float32: "orbitquant_stq_decode_f32",
    torch.float16: "orbitquant_stq_decode_f16",
    torch.bfloat16: "orbitquant_stq_decode_bf16",
}


@cache
def _shader():
    return torch.mps.compile_shader(_SOURCE)


@cache
def _table(bits: int) -> torch.Tensor:
    return get_stq_codebook(bits).table.to("mps").contiguous()


def _viterbi(targets, codebook, order, closing=None):
    shader, table = _shader(), _table(codebook.bits)
    tiles, steps = targets.shape[0], codebook.windows_per_tile
    states, prefixes = 1 << codebook.window_bits, (1 << codebook.window_bits) >> codebook.fresh_bits
    step_kernel = getattr(shader, f"orbitquant_stq_step_w{codebook.bits}")
    cost = torch.zeros((tiles, prefixes), device="mps")
    if closing is not None:
        cost.fill_(1e9).scatter_(1, (closing.long() & (prefixes - 1))[:, None], 0.0)
    following = torch.empty_like(cost)
    choices = torch.empty((tiles, steps, prefixes), device="mps", dtype=torch.uint8)
    for position, step in enumerate(order[:-1]):
        step_kernel(
            targets, table, cost, following, choices, step, steps, position,
            threads=[prefixes, tiles], group_size=[256, 1],
        )
        cost, following = following, cost
    if closing is None:
        last = targets.reshape(tiles, steps, -1)[:, order[-1]]
        distance = (table[None] - last[:, None]).square().sum(-1)
        total = cost.repeat_interleave(states // prefixes, dim=1) + distance
        closing = total.argmin(1)
    path = torch.empty((tiles, steps), device="mps", dtype=torch.int32)
    path[:, len(order) - 1] = closing.to(torch.int32)
    shader.orbitquant_stq_trace(
        choices, path, steps, len(order), codebook.fresh_bits, codebook.window_bits,
        threads=[tiles], group_size=[1],
    )
    return path[:, : len(order)]


def search_stq_windows_with_mps(
    slots: torch.Tensor, codebook: STQCodebook, closing_values: int
) -> torch.Tensor:
    """``orbitquant.trellis.search_stq_windows`` on the GPU."""
    steps = codebook.windows_per_tile
    margin = closing_values // codebook.values_per_window
    around = [*range(steps - margin, steps), *range(margin)]
    result = []
    for part in slots.to(torch.float32).split(_TILES_PER_CHUNK):
        part = part.contiguous()
        closing = _viterbi(part, codebook, around)[:, margin - 1]
        result.append(_viterbi(part, codebook, list(range(steps)), closing))
    return torch.cat(result).long()


def decode_stq_with_mps(
    packed: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    bits: int,
    out_features: int,
    in_features: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Packed tiles -> ``[out, in]`` weights, each row times its scale."""
    output = torch.empty((out_features, in_features), device="mps", dtype=dtype)
    getattr(_shader(), _DECODE_KERNELS[dtype])(
        packed.reshape(-1).contiguous(),
        _table(bits),
        row_scales.to(device="mps", dtype=torch.float32).contiguous(),
        output,
        in_features,
        bits,
        threads=[TILE_VALUES, out_features * in_features // TILE_VALUES],
        group_size=[TILE_VALUES, 1],
    )
    return output


__all__ = ["decode_stq_with_mps", "search_stq_windows_with_mps"]
