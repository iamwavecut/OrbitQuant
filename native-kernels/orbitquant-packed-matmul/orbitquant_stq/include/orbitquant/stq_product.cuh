// CUDA kernels of the product of INT8 activations and STQ weight tiles, which they decode in
// registers (see stq_tile.cuh). The kernels with tensor cores need compute capability 7.5 (Turing),
// staged_product_kernel needs 8.0 (Ampere).
// Like every kernel header of this library the file includes no system header, so that NVRTC
// compiles it too.
//
// One row, and up to 8 rows on tensor cores, are read as they are. The other kernels take
// activations in blocks of 8 rows and 64 inputs: interleave_kernel writes the 512 bytes of a block
// in the order in which the 32 lanes of a warp read them.
#pragma once

#include "orbitquant/kernel_values.cuh"
#include "orbitquant/stq_format.h"
#include "orbitquant/stq_tile.cuh"

namespace orbitquant::stq::cuda {

inline constexpr int kOctet = 8;       // rows of one tensor core operand
inline constexpr int kGroupTiles = 4;  // tiles along the inputs of one activation block

__device__ __forceinline__ std::uint32_t part_of(uint4 values, int i) {
  return i == 0 ? values.x : i == 1 ? values.y : i == 2 ? values.z : values.w;
}

// Each block writes one activation block. Rows and inputs past the end are zero.
__global__ void interleave_kernel(const std::uint8_t* __restrict__ x,
                                  std::uint32_t* __restrict__ out, int rows, int inputs,
                                  int groups) {
  const int lane = threadIdx.x % 32, word = threadIdx.x / 32;
  const int block = blockIdx.x, octet = block / groups, group = block % groups;
  const int row = octet * kOctet + lane / 4;
  const int input = (group * kGroupTiles + word) * kTile + lane % 4 * 2;
  std::uint32_t value = 0;
  if (row < rows && input < inputs) {
    const auto* at = reinterpret_cast<const unsigned short*>(x + std::size_t(row) * inputs + input);
    value = std::uint32_t(at[0]) | std::uint32_t(at[4]) << 16;
  }
  out[std::size_t(block) * 32 * kGroupTiles + lane * kGroupTiles + word] = value;
}

// How a product scales its sums: out = sum * x_scales[row] * output_scales[output] * scale + bias.
struct Epilogue {
  void* out;  // [rows, outputs]
  const float* x_scales;  // [rows]
  const void* output_scales;  // [outputs]
  const void* bias;  // [outputs] of the type of `out`, or null
  ValueType type, output_scales_type;
  float scale;
  int rows, outputs;

  __device__ __forceinline__ void operator()(int row, int output, int sum) const {
    if (row >= rows) return;
    const float output_scale = load(output_scales, output_scales_type, output);
    const float scaled = __fmul_rn(__fmul_rn(float(sum), x_scales[row]), output_scale);
    const float value =
        bias ? __fmaf_rn(scaled, scale, load(bias, type, output)) : __fmul_rn(scaled, scale);
    store(out, type, std::size_t(row) * outputs + output, value);
  }
};

// Where the tile of an output band and an input column starts, in 32-bit words.
struct Tiles {
  const std::uint32_t* packed;
  std::int64_t band_words, column_words;
  int bands, columns;

  __device__ __forceinline__ const std::uint32_t* at(int band, int column) const {
    return packed + band * band_words + column * column_words;
  }
};

// The sums of a tile and an octet that a lane holds: value i is output lane / 4 + 8 * (i / 2) for
// row lane % 4 * 2 + i % 2.
__device__ __forceinline__ void finish_sum(const Epilogue& epilogue, int first_row, int band,
                                           int lane, int i, int sum) {
  epilogue(first_row + lane % 4 * 2 + i % 2, band * kTile + lane / 4 + i / 2 * 8, sum);
}

__device__ __forceinline__ void swap_if(bool condition, std::uint32_t& a, std::uint32_t& b) {
  const std::uint32_t first = condition ? b : a;
  b = condition ? a : b;
  a = first;
}

// The activations of tiles_kernel. `load` reads a group of 64 inputs. `multiply` adds its products
// with the codes of four tiles to the kSums sums of a lane. kLanes groups of lanes hold different
// sums; the kernel adds up those of a group. kThreads and kBlocks are launch bounds.
//
// One row, for any GPU, from the codes [inputs] themselves. A lane takes the halves of two words of
// each tile. Transposing whole tiles as FewRows does needs more registers than the kernel has.
struct OneRow {
  static constexpr int kRows = 1, kSums = 2, kLanes = 8, kThreads = 1024, kBlocks = 1;
  const std::uint32_t* words;
  std::uint32_t halves;
  int last;
  uint2 values[kGroupTiles];

  __device__ __forceinline__ OneRow(const void* x, const Tiles& tiles, int, int, int lane)
      : words(static_cast<const std::uint32_t*>(x) + lane % 4 / 2),
        halves(lane % 2 ? 0x7632u : 0x5410u),
        last(tiles.columns - 1) {}
  __device__ __forceinline__ void load(int group) {
#pragma unroll
    for (int i = 0; i < kGroupTiles; ++i) {
      const int tile = group * kGroupTiles + i;
      const std::uint32_t* at = words + (tile < last ? tile : last) * 4;
      values[i] = tile > last ? uint2{} : make_uint2(at[0], at[2]);
    }
  }
  __device__ __forceinline__ void multiply(int (&sums)[kSums],
                                           const uint2 (&codes)[kGroupTiles]) const {
#pragma unroll
    for (int i = 0; i < kGroupTiles; ++i) {
      const int inputs = int(__byte_perm(values[i].x, values[i].y, halves));
      sums[0] = dot4(inputs, int(codes[i].x), sums[0]);
      sums[1] = dot4(inputs, int(codes[i].y), sums[1]);
    }
  }
  __device__ __forceinline__ static void finish(const Epilogue& epilogue, int, int band, int i,
                                                int lane, int sum) {
    epilogue(0, band * kTile + i * 8 + lane, sum);
  }
};

// Up to 8 rows, on tensor cores, from the codes [rows][inputs] themselves: each lane of a quad
// loads the 16 inputs of one tile, and the quad transposes them.
struct FewRows {
  static constexpr int kRows = kOctet, kSums = 4, kLanes = 32, kThreads = 1024, kBlocks = 1;
  const std::uint32_t* words;
  int last, quad;
  bool aligned;
  uint4 values;

  __device__ __forceinline__ FewRows(const void* x, const Tiles& tiles, int, int rows, int lane)
      : words(static_cast<const std::uint32_t*>(x) +
              std::size_t(lane / 4 < rows ? lane / 4 : 0) * tiles.columns * 4),
        last(tiles.columns - 1),
        quad(lane % 4),
        aligned(reinterpret_cast<std::size_t>(x) % 16 == 0) {}
  __device__ __forceinline__ void load(int group) {
    const int tile = group * kGroupTiles + quad;
    const std::uint32_t* at = words + (tile < last ? tile : last) * 4;
    uint4 v = aligned ? *reinterpret_cast<const uint4*>(at)
                      : make_uint4(at[0], at[1], at[2], at[3]);
    if (tile > last) v = uint4{};
    std::uint32_t w[4] = {__byte_perm(v.x, v.z, 0x5410), __byte_perm(v.x, v.z, 0x7632),
                          __byte_perm(v.y, v.w, 0x5410), __byte_perm(v.y, v.w, 0x7632)};
    swap_words(w[0], w[2], w[1], w[3], 2);
    swap_words(w[0], w[1], w[2], w[3], 1);
    values = make_uint4(w[0], w[1], w[2], w[3]);
  }
  // Swaps b of the lanes without `bit` with a of the lanes with it, and d with c.
  __device__ __forceinline__ void swap_words(std::uint32_t& a, std::uint32_t& b, std::uint32_t& c,
                                             std::uint32_t& d, int bit) const {
    swap_if(quad & bit, a, b);
    swap_if(quad & bit, c, d);
    b = __shfl_xor_sync(0xffffffffu, b, bit);
    d = __shfl_xor_sync(0xffffffffu, d, bit);
    swap_if(quad & bit, a, b);
    swap_if(quad & bit, c, d);
  }
  __device__ __forceinline__ void multiply(int (&sums)[kSums],
                                           const uint2 (&codes)[kGroupTiles]) const {
#pragma unroll
    for (int i = 0; i < kGroupTiles; i += 2) {
      multiply_tiles(sums, codes[i], codes[i + 1], part_of(values, i), part_of(values, i + 1));
    }
  }
  __device__ __forceinline__ static void finish(const Epilogue& epilogue, int, int band, int i,
                                                int lane, int sum) {
    finish_sum(epilogue, 0, band, lane, i, sum);
  }
};

// kOctets * 8 rows of the blocks of interleave_kernel, on tensor cores.
template <int kOctets>
struct Octets {
  static constexpr int kRows = kOctets * kOctet, kSums = kOctets * 4, kLanes = 32;
  static constexpr int kThreads = kOctets == 16 ? 256 : 512, kBlocks = kOctets <= 4 ? 2 : 1;
  const uint4* blocks;
  int groups, octets;
  uint4 values[kOctets];

  __device__ __forceinline__ Octets(const void* x, const Tiles& tiles, int first_row, int rows,
                                    int lane)
      : groups((tiles.columns + kGroupTiles - 1) / kGroupTiles),
        octets((rows - first_row + kOctet - 1) / kOctet) {
    blocks = static_cast<const uint4*>(x) + std::size_t(first_row / kOctet) * groups * 32 + lane;
  }
  __device__ __forceinline__ void load(int group) {
#pragma unroll
    for (int o = 0; o < kOctets; ++o) {
      values[o] = blocks[(std::size_t(o < octets ? o : 0) * groups + group) * 32];
    }
  }
  __device__ __forceinline__ void multiply(int (&sums)[kSums],
                                           const uint2 (&codes)[kGroupTiles]) const {
#pragma unroll
    for (int i = 0; i < kGroupTiles; i += 2) {
#pragma unroll
      for (int o = 0; o < kOctets; ++o) {
        multiply_tiles(*reinterpret_cast<int(*)[4]>(&sums[o * 4]), codes[i], codes[i + 1],
                       part_of(values[o], i), part_of(values[o], i + 1));
      }
    }
  }
  __device__ __forceinline__ static void finish(const Epilogue& epilogue, int first_row, int band,
                                                int i, int lane, int sum) {
    finish_sum(epilogue, first_row + i / 4 * kOctet, band, lane, i % 4, sum);
  }
};

// kOctets * 8 rows of the blocks of interleave_kernel, for GPUs without tensor cores for INT8.
template <int kOctets>
struct DotOctets {
  static constexpr int kRows = kOctets * kOctet, kSums = kRows * 2, kLanes = 8;
  static constexpr int kThreads = 256, kBlocks = 2;
  const uint4 *blocks, *at;
  int groups, octets;

  __device__ __forceinline__ DotOctets(const void* x, const Tiles& tiles, int first_row, int rows,
                                       int lane)
      : groups((tiles.columns + kGroupTiles - 1) / kGroupTiles),
        octets((rows - first_row + kOctet - 1) / kOctet) {
    blocks = static_cast<const uint4*>(x) + std::size_t(first_row / kOctet) * groups * 32;
    blocks += lane % 4;
  }
  __device__ __forceinline__ void load(int group) { at = blocks + std::size_t(group) * 32; }
  __device__ __forceinline__ void multiply(int (&sums)[kSums],
                                           const uint2 (&codes)[kGroupTiles]) const {
#pragma unroll
    for (int o = 0; o < kOctets; ++o) {
      if (o >= octets) break;
#pragma unroll
      for (int r = 0; r < kOctet; ++r) {
        const uint4 values = at[std::size_t(o) * groups * 32 + r * 4];
        int* sum = &sums[(o * kOctet + r) * 2];
#pragma unroll
        for (int i = 0; i < kGroupTiles; ++i) {
          sum[0] = dot4(int(part_of(values, i)), int(codes[i].x), sum[0]);
          sum[1] = dot4(int(part_of(values, i)), int(codes[i].y), sum[1]);
        }
      }
    }
  }
  __device__ __forceinline__ static void finish(const Epilogue& epilogue, int first_row, int band,
                                                int i, int lane, int sum) {
    epilogue(first_row + i / 2, band * kTile + i % 2 * 8 + lane, sum);
  }
};

// The product for Inputs::kRows rows and band_warps * kBands bands of 16 outputs a block. The warps
// split the inputs into blockDim.x / 32 / band_warps parts, so a block is as short as it has parts,
// and their sums meet in shared memory. A tile is decoded once for all rows of a block. The grid is
// [bands, rows].
template <int kBits, int kBands, class Inputs>
__global__ void __launch_bounds__(Inputs::kThreads, Inputs::kBlocks)
    tiles_kernel(const void* __restrict__ x, Tiles tiles, int first_row, int band_warps,
                 Epilogue epilogue) {
  constexpr int kSums = Inputs::kSums, kLanes = Inputs::kLanes, kMaxBandWarps = 4 / kBands;
  __shared__ int total[kMaxBandWarps * kBands * kSums][kLanes];
  const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
  const int parts = int(blockDim.x) / 32 / band_warps, part = warp / band_warps;
  const int own = warp % band_warps * kBands, block_band = blockIdx.x * band_warps * kBands;
  const int count = band_warps * kBands * kSums * kLanes;
  first_row += blockIdx.y * Inputs::kRows;
  for (int i = thread; i < count; i += blockDim.x) total[i / kLanes][i % kLanes] = 0;
  __syncthreads();

  const LaneWindow<kBits> window(lane);
  const int groups = (tiles.columns + kGroupTiles - 1) / kGroupTiles, last = tiles.columns - 1;
  Inputs inputs(x, tiles, first_row, epilogue.rows, lane);
  const std::uint32_t* bands[kBands];
#pragma unroll
  for (int b = 0; b < kBands; ++b) {
    const int band = block_band + own + b;
    bands[b] = tiles.at(band < tiles.bands ? band : 0, 0);
  }
  int sums[kBands][kSums] = {};
  for (int g = part; g < groups; g += parts) {
    uint2 codes[kBands][kGroupTiles];
#pragma unroll
    for (int i = 0; i < kGroupTiles; ++i) {
      // The inputs past the last tile are zero.
      const int column = g * kGroupTiles + i;
      const std::int64_t at = (column < last ? column : last) * tiles.column_words;
#pragma unroll
      for (int b = 0; b < kBands; ++b) codes[b][i] = window.words(bands[b] + at);
    }
    inputs.load(g);
#pragma unroll
    for (int b = 0; b < kBands; ++b) {
#pragma unroll
      for (int i = 0; i < kGroupTiles; ++i) codes[b][i] = window.codes(codes[b][i]);
      inputs.multiply(sums[b], codes[b]);
    }
  }
#pragma unroll
  for (int i = 0; i < kBands * kSums; ++i) {
    int sum = sums[i / kSums][i % kSums];
#pragma unroll
    for (int step = 1; step < 32 / kLanes; step *= 2) {
      sum += __shfl_xor_sync(0xffffffffu, sum, step);
    }
    if (lane % (32 / kLanes) == 0) atomicAdd(&total[own * kSums + i][lane * kLanes / 32], sum);
  }
  __syncthreads();
  for (int i = thread; i < count; i += blockDim.x) {
    const int at = i / kLanes, band = block_band + at / kSums;
    if (band < tiles.bands) {
      Inputs::finish(epilogue, first_row, band, at % kSums, i % kLanes, total[at][i % kLanes]);
    }
  }
}

__device__ __forceinline__ void copy_async(uint4* to, const uint4* from) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :
               : "r"(std::uint32_t(__cvta_generic_to_shared(to))), "l"(from));
#endif
}
__device__ __forceinline__ void commit_copies() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;");
#endif
}
__device__ __forceinline__ void wait_for_copies() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;");
#endif
}

// The product for many rows. A block computes kRowWarps * 64 rows of 64 outputs. While it
// multiplies one chunk of 64 inputs it decodes the tiles of the next one, once for all of its rows,
// and copies the packed tiles of the one after into shared memory. The grid is [rows, bands].
// The launch bounds keep a thread within 128 registers, so that a multiprocessor holds 16 warps.
template <int kBits, int kRowWarps>
__global__ void __launch_bounds__(kRowWarps * 64, 8 / kRowWarps) staged_product_kernel(
    const uint4* __restrict__ x, Tiles tiles, int first_row, Epilogue epilogue) {
  constexpr int kBandWarps = 2, kWarps = kRowWarps * kBandWarps, kOctets = 8, kWarpBands = 2;
  constexpr int kBands = kBandWarps * kWarpBands, kUnits = format(kBits).tile_words() / 4;
  constexpr int kRowOctets = kRowWarps * kOctets;
  __shared__ uint4 raw[2][kBands][kGroupTiles][kUnits];
  __shared__ uint4 inputs[2][kRowOctets][32];
  __shared__ uint2 codes[2][kBands][kGroupTiles][32];
  const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
  const int row_warp = warp % kRowWarps, band_warp = warp / kRowWarps;
  const int row = first_row + blockIdx.x * kRowOctets * kOctet, band = blockIdx.y * kBands;
  const int chunks = (tiles.columns + kGroupTiles - 1) / kGroupTiles;
  const int octets = (epilogue.rows + kOctet - 1) / kOctet;
  const LaneWindow<kBits> window(lane);
  const auto fetch_tiles = [&](int chunk) {
    for (int at = thread; at < kBands * kGroupTiles * kUnits; at += kWarps * 32) {
      const int b = at / kUnits / kGroupTiles, i = at / kUnits % kGroupTiles, unit = at % kUnits;
      const int column = chunk * kGroupTiles + i;
      if (band + b < tiles.bands && column < tiles.columns) {
        copy_async(&raw[chunk % 2][b][i][unit],
                   reinterpret_cast<const uint4*>(tiles.at(band + b, column)) + unit);
      }
    }
  };
  const auto fetch_inputs = [&](int chunk) {
    if (chunk >= chunks) return;
    for (int at = thread; at < kRowOctets * 32; at += kWarps * 32) {
      const int octet = row / kOctet + at / 32;
      if (octet < octets) {
        copy_async(&inputs[chunk % 2][at / 32][lane],
                   x + (std::size_t(octet) * chunks + chunk) * 32 + lane);
      }
    }
  };
  const auto decode = [&](int chunk) {
#pragma unroll
    for (int at = warp; at < kBands * kGroupTiles; at += kWarps) {
      const int b = at / kGroupTiles, i = at % kGroupTiles;
      codes[chunk % 2][b][i][lane] =
          window.codes(reinterpret_cast<const std::uint32_t*>(raw[chunk % 2][b][i]));
    }
  };
  fetch_tiles(0);
  commit_copies();
  wait_for_copies();
  __syncthreads();
  decode(0);
  fetch_tiles(1);
  fetch_inputs(0);
  commit_copies();
  int sums[kWarpBands][kOctets][4] = {};
  for (int chunk = 0; chunk < chunks; ++chunk) {
    wait_for_copies();
    __syncthreads();
    fetch_tiles(chunk + 2);
    fetch_inputs(chunk + 1);
    commit_copies();
    decode(chunk + 1);
#pragma unroll
    for (int i = 0; i < kGroupTiles; i += 2) {
      // The codes of all bands first: the inputs of all octets would take more registers. The
      // inputs past the last tile are zero, whatever the codes for them.
      uint2 tile_codes[kWarpBands][2];
#pragma unroll
      for (int b = 0; b < kWarpBands; ++b) {
        const auto& tile = codes[chunk % 2][band_warp * kWarpBands + b];
        tile_codes[b][0] = tile[i][lane];
        tile_codes[b][1] = tile[i + 1][lane];
      }
#pragma unroll
      for (int o = 0; o < kOctets; ++o) {
        const uint2 values = reinterpret_cast<const uint2*>(
            &inputs[chunk % 2][row_warp * kOctets + o][lane])[i / 2];
#pragma unroll
        for (int b = 0; b < kWarpBands; ++b) {
          multiply_tiles(sums[b][o], tile_codes[b][0], tile_codes[b][1], values.x, values.y);
        }
      }
    }
  }
  // The sums pass through shared memory: stores straight from the registers would be unrolled, and
  // need more registers than the products.
  __syncthreads();
  int(*own)[32] = reinterpret_cast<int(*)[32]>(&inputs[0][0][0]) + warp * kOctets * 4;
  static_assert(sizeof(inputs) >= sizeof(int) * 32 * kOctets * 4 * kWarps);
#pragma unroll
  for (int b = 0; b < kWarpBands; ++b) {
    const int at = band + band_warp * kWarpBands + b;
#pragma unroll
    for (int i = 0; i < kOctets * 4; ++i) own[i][lane] = sums[b][i / 4][i % 4];
#pragma unroll 1
    for (int i = 0; i < kOctets * 4 && at < tiles.bands; ++i) {
      finish_sum(epilogue, row + (row_warp * kOctets + i / 4) * kOctet, at, lane, i % 4,
                 own[i][lane]);
    }
  }
}

}  // namespace orbitquant::stq::cuda
