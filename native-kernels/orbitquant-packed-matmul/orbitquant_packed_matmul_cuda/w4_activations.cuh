// The activations of W4A4 and W2A4 layers with Lloyd-Max weights: a row divided by its norm, then
// the RPBH rotation, then 4-bit Lloyd-Max codes. orbitquant::stq::cuda divides after the rotation,
// so its results have other bits.
#pragma once

#include "orbitquant/kernel_values.cuh"
#include "orbitquant/rpbh_cells.cuh"

namespace orbitquant::w4 {

inline constexpr int kLevels = 16;
inline constexpr int kMaxThreads = 512;
inline constexpr int kMaxSums = 512;
inline constexpr int kStaticBytes = 96;  // room for the shared arrays of the kernel
// How many blocks of kMaxThreads a multiprocessor has to hold: three leave a thread 40 registers.
// Turing (7.5) runs no more than 1024 threads at once.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
inline constexpr int kBlocksAtOnce = 2;
#else
inline constexpr int kBlocksAtOnce = 3;
#endif

struct Activations {
  const void* x;               // [rows, dim], BF16 or FP16 at any address
  const void* permutation;     // [dim], INT64 if `wide`, or else INT32
  const signed char* signs;    // [dim], 1 or -1
  const float* boundaries;     // [kLevels - 1], ascending
  const signed char* codes;    // [kLevels], unused for packed indices
  stq::ValueType type;
  bool wide;
  int dim;                     // up to 16384 and a multiple of 512
  int stages;                  // log2 of the Hadamard block
  int sums;                    // 128, 256 or 512: the squares add up in this many sums first
  float eps;
  float normalization;         // 1 / sqrt(block)
};

// Threads for a row: a power of two, so that each sum of squares belongs to one thread, or to one
// thread at a time.
constexpr int threads_for(int dim, int cell) {
  int threads = 32;
  while (threads * (cell << stq::cuda::kCellBits) < dim) threads *= 2;
  return threads;
}

// The squares of v go into kSums sums that take turns: the sums `first`, `first` + step, ...
template <int kSums, int kValues>
__device__ __forceinline__ void add_squares(const float (&v)[kValues], int count, float* sums,
                                            int first, int step, bool started) {
  if constexpr (kSums < kValues) {
    if (count > kSums) return add_squares<kSums * 2>(v, count, sums, first, step, started);
  }
#pragma unroll
  for (int s = 0; s < kSums; ++s) {
    float sum = started ? sums[first + s * step] : 0.0f;
#pragma unroll
    for (int i = s; i < kValues; i += kSums) sum = __fmaf_rn(v[i], v[i], sum);
    sums[first + s * step] = sum;
  }
}

// The sum of `sums`. It adds pairs at half the distance of all sums first, and neighbors last.
__device__ __forceinline__ float add_sums(const float* sums, int count) {
  constexpr int kWarps = kMaxSums / 32;
  float sum[kWarps];
#pragma unroll
  for (int w = 0; w < kWarps; ++w) sum[w] = w * 32 < count ? sums[w * 32 + threadIdx.x % 32] : 0.0f;
#pragma unroll
  for (int half = kWarps / 2; half > 0; half /= 2) {
    if (half * 32 >= count) continue;
#pragma unroll
    for (int w = 0; w < half; ++w) sum[w] += sum[w + half];
  }
#pragma unroll
  for (int step = 16; step > 0; step /= 2) sum[0] += __shfl_xor_sync(0xffffffffu, sum[0], step);
  return sum[0];
}

// One CUDA block per row, with threads_for threads and dim + sums floats of shared memory. Writes
// two indices to a byte, the first in the low bits, or INT8 codes.
template <int kCell, bool kPacked>
__global__ void __launch_bounds__(kMaxThreads, kCell == 4 ? 2 : kBlocksAtOnce)
    quantize_kernel(Activations a, void* __restrict__ out, float* __restrict__ norms) {
  constexpr int kValues = kCell << stq::cuda::kCellBits;
  extern __shared__ __align__(16) float shared[];
  __shared__ float boundaries[kLevels - 1];
  __shared__ signed char codes[kLevels];
  float* sums = shared + a.dim;
  const int thread = threadIdx.x, threads = blockDim.x;
  const std::size_t row = std::size_t(blockIdx.x) * a.dim;
  if (thread < kLevels) {
    if (thread < kLevels - 1) boundaries[thread] = a.boundaries[thread];
    if (!kPacked) codes[thread] = a.codes[thread];
  }

  // Column i of the permuted row counts in sum i % a.sums, in ascending order. A thread takes
  // columns of its own sums. If there are more threads than sums, groups of threads take turns.
  const int group = thread / a.sums, step = threads < a.sums ? threads : a.sums;
  const int first = thread % a.sums + group * a.sums * kValues;
  int from[kValues];
  float v[kValues];
#pragma unroll
  for (int i = 0; i < kValues; ++i) {
    const int at = first + i * step;
    from[i] = 0;
    if (at < a.dim) {
      from[i] = a.wide ? int(static_cast<const long long*>(a.permutation)[at])
                       : static_cast<const int*>(a.permutation)[at];
    }
  }
  // Shared memory serves the permuted reads faster. The copy starts at a multiple of 16 bytes.
  const auto address = reinterpret_cast<std::uintptr_t>(a.x) + row * 2;
  const int before = address % 16, units = (before + a.dim * 2 + 15) / 16;
  const auto* source = reinterpret_cast<const uint4*>(address - before);
  uint4 unit[kValues / 8 + 1];
#pragma unroll
  for (int i = 0; i <= kValues / 8; ++i) {
    if (thread + i * threads < units) unit[i] = source[thread + i * threads];
  }
#pragma unroll
  for (int i = 0; i <= kValues / 8; ++i) {
    if (thread + i * threads < units) reinterpret_cast<uint4*>(shared)[thread + i * threads] = unit[i];
  }
  __syncthreads();
  if (a.type == stq::ValueType::kBfloat16) {
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      v[i] = stq::cuda::load(shared, stq::ValueType::kBfloat16, before / 2 + from[i]);
    }
  } else {
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      v[i] = stq::cuda::load(shared, stq::ValueType::kFloat16, before / 2 + from[i]);
    }
  }
  __syncthreads();

  // The values move on to the threads that begin the transform with them.
#pragma unroll
  for (int i = 0; i < kValues; ++i) {
    const int at = first + i * step;
    if (at < a.dim) {
      shared[stq::cuda::cell_place<0>(at / kCell) * kCell + at % kCell] = v[i];
    } else {
      v[i] = 0.0f;
    }
  }
  for (int turn = 0; turn * a.sums < threads; ++turn) {
    if (turn == group) add_squares<1>(v, a.sums / step, sums, thread % a.sums, step, turn > 0);
    __syncthreads();
  }
  const float norm = __fsqrt_rn(add_sums(sums, a.sums));
  if (thread == 0) norms[blockIdx.x] = norm;
  if (thread * kValues >= a.dim) return;
#pragma unroll
  for (int i = 0; i < kValues / kCell; ++i) {
    const int place = stq::cuda::cell_place<0>(stq::cuda::cell_index(i, 0));
    stq::cuda::load_cell<kCell>(shared, place * kCell * 4, v + i * kCell);
  }
  // The intrinsic keeps the product out of a fused multiply-add with the first sums.
  const float inverse = __frcp_rn(norm + a.eps);
  const signed char* signs = a.signs + thread * kValues;
  const bool aligned = reinterpret_cast<std::uintptr_t>(a.signs) % 8 == 0;
#pragma unroll
  for (int i = 0; i < kValues; i += 8) {
    uint2 eight{};
    if (aligned) {
      eight = *reinterpret_cast<const uint2*>(signs + i);
    } else {
      for (int j = 0; j < 4; ++j) {
        eight.x |= std::uint32_t(signs[i + j] & 255) << (8 * j);
        eight.y |= std::uint32_t(signs[i + 4 + j] & 255) << (8 * j);
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const std::uint32_t sign = ((j < 4 ? eight.x : eight.y) << (24 - j % 4 * 8)) & 0x80000000u;
      v[i + j] = __uint_as_float(__float_as_uint(__fmul_rn(v[i + j], inverse)) ^ sign);
    }
  }
  // Each thread first writes to the cells that it has just read, so this needs no barrier.
  stq::cuda::register_transform<kCell>(v, shared, a.stages);

  int code[kValues];
#pragma unroll
  for (int i = 0; i < kValues; ++i) {
    v[i] *= a.normalization;
    code[i] = 0;
  }
#pragma unroll
  for (int half = kLevels / 2; half > 0; half /= 2) {
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      if (v[i] > boundaries[code[i] + half - 1]) code[i] += half;
    }
  }
  if (!kPacked) {
#pragma unroll
    for (int i = 0; i < kValues; ++i) code[i] = codes[code[i]];
  }
  const int shift = stq::cuda::last_cell_shift(a.stages - stq::cuda::cell_stages(kCell));
  stq::cuda::store_codes<kCell>(code, shift, [&](int at, std::uint32_t word) {
    if constexpr (kPacked) {
      word |= word >> 4;
      static_cast<unsigned short*>(out)[(row + at) / 4] = (word & 255) | (word >> 8 & 0xFF00);
    } else {
      static_cast<std::uint32_t*>(out)[(row + at) / 4] = word;
    }
  });
}

}  // namespace orbitquant::w4
