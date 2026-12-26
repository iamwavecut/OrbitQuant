"""Metal kernels of STQ weight tiles: the trellis search and the decoder."""

from __future__ import annotations

from functools import cache

import torch

from orbitquant.codebooks.stq import (
    HASH,
    TILE_VALUES,
    UNIT_SCALE,
    STQCodebook,
    get_stq_codebook,
)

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

// The binary16 sum of the two halves of a hash, times 4096: a codebook value. The binary32 sum
// is exact; Metal may flush the subnormal halves of a binary16 addition to zero.
inline float orbitquant_stq_half_sum(uint hash) {
  const half2 halves = as_type<half2>(hash);
  return float(half((float(halves.x) + float(halves.y)) * 4096.0f));
}

// Weights [out, in] of a tile matrix; thread = (lane, tile). A lane is eight slots of the stream:
// the inputs 2 * (lane % 4) + {0, 1, 8, 9} of the outputs lane / 4 and lane / 4 + 8. RATE is the
// bits of 16 weights.
template <int RATE, uint MULTIPLIER, uint MASK, uint ROTATED_MASK, uint TURN, typename out_t>
inline void orbitquant_stq_decode_impl(
    const device uint* words, const device float* row_scales, device out_t* output,
    constant int& in_features, constant float& unit_scale, uint2 at) {
  constexpr int values = TURN == 0 ? 1 : 2, total = 16 * RATE, count = total / 32;
  const int lane = int(at.x), tile = int(at.y), columns = in_features / 16;
  const device uint* tile_words = words + tile * count;
  const int column = (tile % columns) * 16 + 2 * (lane % 4);
  for (int half_tile = 0; half_tile < 2; ++half_tile) {
    const int row = (tile / columns) * 16 + lane / 4 + 8 * half_tile;
    const float row_scale = row_scales[row];
    device out_t* target = output + row * in_features + column;
    for (int k = 0; k < 4; ++k) {
      const int slot = 8 * lane + 4 * half_tile + k;
      const int start = ((slot / values + 1) * values * RATE / 16 - 16 + total) % total;
      const int first = start >> 5, offset = start & 31;
      const ulong pair = (ulong(tile_words[first]) << 32) | tile_words[(first + 1) % count];
      const uint window = uint(pair >> (48 - offset)) & (values == 2 ? 0xFFFFu : 0x7FFFu);
      const uint hash = window * MULTIPLIER;
      const float value = values == 1 || k % 2 == 0
          ? orbitquant_stq_half_sum(hash & MASK)
          : orbitquant_stq_half_sum(((hash << TURN) | (hash >> (32 - TURN))) & ROTATED_MASK);
      target[k % 2 + 8 * (k / 2)] = out_t((value * unit_scale) * row_scale);
    }
  }
}

#define ORBITQUANT_STQ_DECODE(NAME, RATE, OUT)                                                  \
kernel void NAME(const device uint* words [[buffer(0)]],                                         \
    const device float* row_scales [[buffer(1)]], device OUT* output [[buffer(2)]],              \
    constant int& in_features [[buffer(3)]], constant float& unit_scale [[buffer(4)]],           \
    uint2 at [[thread_position_in_grid]]) {                                                      \
  orbitquant_stq_decode_impl<RATE, HASH_##RATE, OUT>(words, row_scales, output, in_features,     \
                                                     unit_scale, at);                            \
}
"""

_TILES_PER_CHUNK = 256
_DECODE_TYPES = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}


@cache
def _shader():
    return torch.mps.compile_shader(_SOURCE)


@cache
def _decoder(bits: int | float, name: str):
    """The decoder of one width. All of them in one library would take seconds to compile."""
    multiplier, masks, turn = HASH[bits]
    rate = int(16 * bits)
    lines = [
        _SOURCE,
        f"#define HASH_{rate} {multiplier}u, {masks[0]}u, {masks[-1]}u, {turn}u",
        f"ORBITQUANT_STQ_DECODE(orbitquant_stq_decode, {rate}, {name})",
    ]
    return torch.mps.compile_shader("\n".join(lines) + "\n").orbitquant_stq_decode


@cache
def _table(bits: int) -> torch.Tensor:
    return get_stq_codebook(bits).table.to("mps").contiguous()


def _viterbi(targets, codebook, order, closing=None):
    shader, table = _shader(), _table(codebook.bits)
    tiles, steps = targets.shape[0], codebook.windows_per_tile
    states, prefixes = 1 << codebook.window_bits, (1 << codebook.window_bits) >> codebook.fresh_bits
    step_kernel = getattr(shader, f"orbitquant_stq_step_w{codebook.bits}")
    # The kernels read FP32 whatever the default dtype is.
    cost = torch.zeros((tiles, prefixes), device="mps", dtype=torch.float32)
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
    bits: int | float,
    out_features: int,
    in_features: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Packed tiles -> ``[out, in]`` weights, each row times its scale."""
    output = torch.empty((out_features, in_features), device="mps", dtype=dtype)
    _decoder(bits, _DECODE_TYPES[dtype])(
        packed.reshape(-1).contiguous(),
        row_scales.to(device="mps", dtype=torch.float32).contiguous(),
        output,
        in_features,
        UNIT_SCALE[bits],
        threads=[TILE_VALUES // 8, out_features * in_features // TILE_VALUES],
        group_size=[TILE_VALUES // 8, 8],
    )
    return output


__all__ = ["decode_stq_with_mps", "search_stq_windows_with_mps"]
