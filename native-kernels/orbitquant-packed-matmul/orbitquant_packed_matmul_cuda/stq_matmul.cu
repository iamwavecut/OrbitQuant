// STQ weight tiles on CUDA: the decoder to dense weights, and the INT8 product for a few rows of
// activations, which reads the tiles directly instead of expanding the whole weight first.
#include "../torch-ext/torch_binding.h"
#include "../torch-ext/torch_stable_cuda.h"

#include <cstdint>
#include <type_traits>

#include "orbitquant/stq.h"

namespace stq = orbitquant::stq;
using torch::headeronly::ScalarType;

namespace {

constexpr int kThreads = 256;
constexpr int kMaxRows = 8;

__device__ __forceinline__ float bfloat16_value(uint16_t bits) {
  return __uint_as_float(uint32_t(bits) << 16);
}

// INT8 codes of four consecutive slots as one word. `high` and `low` hold 64 bits of the stream
// that start with the window of slot 0; `first` is 0 or 4.
template <int kBits>
__device__ __forceinline__ int four_codes(uint32_t high, uint32_t low, int first, float factor) {
  constexpr stq::Format f = stq::format(kBits);
  int codes[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int shift = (first + i) / f.values_per_window * f.fresh_bits();
    const uint32_t window =
        shift <= 16 ? high >> (16 - shift) : __funnelshift_l(low, high, shift) >> 16;
    codes[i] = __float2int_rn(
        stq::decode_window(f, window & ((1u << f.window_bits) - 1u), i % f.values_per_window) *
        factor);
  }
  return int(__byte_perm(
      __byte_perm(codes[0], codes[1], 0x0040), __byte_perm(codes[2], codes[3], 0x0040), 0x5410));
}

// A block computes one row of tiles (16 outputs) for `kRows` rows of activations. Its warps share
// the tiles. A lane decodes the same eight consecutive slots of every tile: the weights of outputs
// lane / 4 and lane / 4 + 8 for inputs i, i + 1, i + 8 and i + 9 with i = 2 * (lane % 4).
template <int kBits, int kRows, typename T>
__global__ void orbitquant_stq_rows_kernel(
    T *__restrict__ out, const int8_t *__restrict__ x, const float *__restrict__ x_scales,
    const uint32_t *__restrict__ packed, const float *__restrict__ row_scales,
    const uint16_t *__restrict__ row_scales_bf16, const T *__restrict__ bias, float factor,
    float scale, int rows, int columns) {
  constexpr stq::Format f = stq::format(kBits);
  constexpr int kWords = f.tile_words(), kWarps = kThreads / 32;
  constexpr int kLaneBits = 8 * kBits, kTileBits = 32 * kWords;
  __shared__ int partial[kWarps][kRows * stq::kTile];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, pair = lane % 4;
  const int start = (lane * kLaneBits + f.fresh_bits() - 16 + kTileBits) % kTileBits;
  const int first = start / 32, offset = start % 32, second = first + 1 == kWords ? 0 : first + 1;
  const uint32_t *tiles = packed + size_t(blockIdx.x) * columns * kWords;
  const int first_row = blockIdx.y * kRows;
  const uint32_t *inputs = reinterpret_cast<const uint32_t *>(x) +
                           size_t(first_row) * columns * 4 + pair / 2;
  const uint32_t halves = pair % 2 ? 0x7632u : 0x5410u;
  int low_sums[kRows] = {}, high_sums[kRows] = {};
  for (int t = warp; t < columns; t += kWarps) {
    const uint32_t *tile = tiles + size_t(t) * kWords;
    const uint32_t next = tile[second];
    const uint32_t high = __funnelshift_l(next, tile[first], offset), low = next << offset;
    const int low_codes = four_codes<kBits>(high, low, 0, factor);
    const int high_codes = four_codes<kBits>(high, low, 4, factor);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (first_row + r < rows) {
        const uint32_t *at = inputs + (size_t(r) * columns + t) * 4;
        const int values = int(__byte_perm(at[0], at[2], halves));
        low_sums[r] = __dp4a(values, low_codes, low_sums[r]);
        high_sums[r] = __dp4a(values, high_codes, high_sums[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int step = 1; step <= 2; step *= 2) {
      low_sums[r] += __shfl_xor_sync(0xffffffffu, low_sums[r], step);
      high_sums[r] += __shfl_xor_sync(0xffffffffu, high_sums[r], step);
    }
    if (pair == 0) {
      partial[warp][r * stq::kTile + lane / 4] = low_sums[r];
      partial[warp][r * stq::kTile + lane / 4 + 8] = high_sums[r];
    }
  }
  __syncthreads();
  const int at = threadIdx.x, row = first_row + at / stq::kTile;
  if (at >= kRows * stq::kTile || row >= rows) return;
  int sum = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) sum += partial[w][at];
  // The rounding of matmul_int8_scaled_with_triton, so that the row count changes no result.
  const int output = blockIdx.x * stq::kTile + at % stq::kTile;
  const float row_scale =
      row_scales ? row_scales[output] : bfloat16_value(row_scales_bf16[output]);
  const float scaled = __fmul_rn(__fmul_rn(float(sum), x_scales[row]), row_scale);
  const float value = bias ? __fmaf_rn(scaled, scale, static_cast<float>(bias[output]))
                           : __fmul_rn(scaled, scale);
  out[size_t(row) * gridDim.x * stq::kTile + output] = static_cast<T>(value);
}

// Each thread writes four consecutive inputs of one output.
template <int kBits, typename T>
__global__ void orbitquant_stq_decode_kernel(
    T *__restrict__ out, const uint32_t *__restrict__ packed, const float *__restrict__ row_scales,
    float unit_scale, int64_t outputs, int64_t columns) {
  constexpr stq::Format f = stq::format(kBits);
  constexpr int kGroups = stq::kTile / 4;
  const int64_t at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t output = at / (columns * kGroups), group = at % (columns * kGroups);
  if (output >= outputs) return;
  const uint32_t *tile =
      packed + (output / stq::kTile * columns + group / kGroups) * f.tile_words();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int slot = stq::weight_slot(int(output % stq::kTile), int(group % kGroups) * 4 + i);
    const uint32_t window = stq::read_window(tile, f, slot / f.values_per_window);
    const float value = stq::decode_window(f, window, slot % f.values_per_window);
    out[at * 4 + i] = static_cast<T>(value * unit_scale * row_scales[output]);
  }
}

const uint32_t *packed_words(OrbitQuantTensor const &packed, int64_t outputs, int64_t inputs,
                             int bits) {
  STD_TORCH_CHECK(packed.scalar_type() == ScalarType::Byte && packed.is_contiguous(),
                  "packed must be contiguous uint8");
  STD_TORCH_CHECK(size_t(packed.numel()) == stq::packed_bytes(outputs, inputs, bits),
                  "packed has the wrong size");
  STD_TORCH_CHECK(reinterpret_cast<uintptr_t>(packed.data_ptr()) % 4 == 0,
                  "packed must be 4-byte aligned");
  return reinterpret_cast<const uint32_t *>(packed.data_ptr());
}

// Calls `function` with the weight width, which packed_words has checked, as a constant.
template <typename Function>
void dispatch_bits(int64_t bits, Function &&function) {
  if (bits == 2) {
    function(std::integral_constant<int, 2>{});
  } else if (bits == 3) {
    function(std::integral_constant<int, 3>{});
  } else {
    function(std::integral_constant<int, 4>{});
  }
}

template <int kBits, typename T>
void launch_rows(OrbitQuantTensor &out, OrbitQuantTensor const &x, OrbitQuantTensor const &x_scales,
                 const uint32_t *packed, OrbitQuantTensor const &row_scales,
                 OrbitQuantTensor const &bias, bool has_bias, double scale) {
  const int rows = int(x.size(0)), columns = int(x.size(1) / stq::kTile);
  const unsigned bands = unsigned(out.size(1) / stq::kTile), groups = unsigned(rows + 3) / 4;
  const bool wide = row_scales.scalar_type() == ScalarType::Float;
  const float *scales = wide ? row_scales.mutable_data_ptr<float>() : nullptr;
  const auto *scales_bf16 =
      wide ? nullptr : reinterpret_cast<const uint16_t *>(row_scales.data_ptr());
  const T *offsets = has_bias ? bias.mutable_data_ptr<T>() : nullptr;
  const auto stream = orbitquant::cuda::current_stream();
  if (rows == 1) {
    orbitquant_stq_rows_kernel<kBits, 1, T><<<bands, kThreads, 0, stream>>>(
        out.mutable_data_ptr<T>(), x.mutable_data_ptr<int8_t>(), x_scales.mutable_data_ptr<float>(),
        packed, scales, scales_bf16, offsets, stq::int8_factor(kBits), float(scale), rows, columns);
  } else {
    orbitquant_stq_rows_kernel<kBits, 4, T><<<dim3(bands, groups), kThreads, 0, stream>>>(
        out.mutable_data_ptr<T>(), x.mutable_data_ptr<int8_t>(), x_scales.mutable_data_ptr<float>(),
        packed, scales, scales_bf16, offsets, stq::int8_factor(kBits), float(scale), rows, columns);
  }
}

template <int kBits, typename T>
void launch_decode(OrbitQuantTensor &out, const uint32_t *packed,
                   OrbitQuantTensor const &row_scales) {
  const auto blocks = unsigned((out.numel() / 4 + kThreads - 1) / kThreads);
  const auto stream = orbitquant::cuda::current_stream();
  orbitquant_stq_decode_kernel<kBits, T><<<blocks, kThreads, 0, stream>>>(
      out.mutable_data_ptr<T>(), packed, row_scales.mutable_data_ptr<float>(),
      float(stq::unit_scale(kBits)), out.size(0), out.size(1) / stq::kTile);
}

}  // namespace

void matmul_stq_rows(OrbitQuantTensor &out, OrbitQuantTensor const &x,
                     OrbitQuantTensor const &x_scales, OrbitQuantTensor const &packed,
                     OrbitQuantTensor const &row_scales, OrbitQuantTensor const &bias,
                     bool has_bias, double scale, int64_t bits) {
  STD_TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == ScalarType::Char &&
                      x.dim() == 2 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 4 == 0,
                  "x must be a contiguous, 4-byte aligned CUDA INT8 matrix");
  const int64_t rows = x.size(0);
  STD_TORCH_CHECK(rows >= 1 && rows <= kMaxRows, "matmul_stq_rows takes 1 to 8 rows");
  const auto on_device = [&](OrbitQuantTensor const &tensor) {
    return tensor.device() == x.device() && tensor.is_contiguous();
  };
  STD_TORCH_CHECK(on_device(out) && out.dim() == 2 && out.size(0) == rows &&
                      (out.scalar_type() == ScalarType::BFloat16 ||
                       out.scalar_type() == ScalarType::Half),
                  "out must be a contiguous BF16 or FP16 matrix with the rows of x");
  STD_TORCH_CHECK(on_device(x_scales) && x_scales.scalar_type() == ScalarType::Float &&
                      x_scales.numel() == rows,
                  "x_scales must be one contiguous float32 per row");
  STD_TORCH_CHECK(on_device(row_scales) && row_scales.numel() == out.size(1) &&
                      (row_scales.scalar_type() == ScalarType::Float ||
                       row_scales.scalar_type() == ScalarType::BFloat16),
                  "row_scales must be one contiguous float32 or bfloat16 per output");
  STD_TORCH_CHECK(!has_bias || (on_device(bias) && bias.scalar_type() == out.scalar_type() &&
                                bias.numel() == out.size(1)),
                  "bias must be one contiguous value of the output type per output");
  STD_TORCH_CHECK(packed.device() == x.device(), "packed must be on the device of x");
  const uint32_t *words = packed_words(packed, out.size(1), x.size(1), int(bits));
  const orbitquant::cuda::DeviceGuard guard(x);
  dispatch_bits(bits, [&](auto width) {
    constexpr int kBits = decltype(width)::value;
    if (out.scalar_type() == ScalarType::BFloat16) {
      launch_rows<kBits, c10::BFloat16>(out, x, x_scales, words, row_scales, bias, has_bias, scale);
    } else {
      launch_rows<kBits, c10::Half>(out, x, x_scales, words, row_scales, bias, has_bias, scale);
    }
  });
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

void stq_decode(OrbitQuantTensor &out, OrbitQuantTensor const &packed,
                OrbitQuantTensor const &row_scales, int64_t bits) {
  STD_TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.is_contiguous(),
                  "out must be a contiguous CUDA matrix");
  STD_TORCH_CHECK(row_scales.device() == out.device() && row_scales.is_contiguous() &&
                      row_scales.scalar_type() == ScalarType::Float &&
                      row_scales.numel() == out.size(0),
                  "row_scales must be one contiguous float32 per output");
  STD_TORCH_CHECK(packed.device() == out.device(), "packed must be on the device of out");
  const uint32_t *words = packed_words(packed, out.size(0), out.size(1), int(bits));
  const orbitquant::cuda::DeviceGuard guard(out);
  dispatch_bits(bits, [&](auto width) {
    constexpr int kBits = decltype(width)::value;
    switch (out.scalar_type()) {
      case ScalarType::Float:
        return launch_decode<kBits, float>(out, words, row_scales);
      case ScalarType::Half:
        return launch_decode<kBits, c10::Half>(out, words, row_scales);
      case ScalarType::BFloat16:
        return launch_decode<kBits, c10::BFloat16>(out, words, row_scales);
      default:
        STD_TORCH_CHECK(false, "out must be float32, float16 or bfloat16");
    }
  });
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

// Whether this library has machine code or PTX that runs on the GPU of `tensor`.
bool has_code_for(OrbitQuantTensor const &tensor) {
  STD_TORCH_CHECK(tensor.is_cuda(), "has_code_for takes a CUDA tensor");
  const orbitquant::cuda::DeviceGuard guard(tensor);
  cudaFuncAttributes attributes;
  if (cudaFuncGetAttributes(&attributes, orbitquant_stq_decode_kernel<4, float>) == cudaSuccess) {
    // Code for GPUs before 8.0 also runs on newer ones, but its tensor core kernels are empty.
    return attributes.ptxVersion >= 80 ||
           orbitquant::cuda::current_device_properties()->major < 8;
  }
  cudaGetLastError();  // The failed query must not turn up in a later check.
  return false;
}
