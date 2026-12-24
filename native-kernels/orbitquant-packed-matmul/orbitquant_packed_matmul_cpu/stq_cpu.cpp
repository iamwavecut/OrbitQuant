#include "cpu_pool.h"
#include "cpu_threads.h"
#include "../orbitquant_stq/include/orbitquant/stq.h"
#include "../torch-ext/torch_binding.h"

#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Half.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace {

namespace stq = orbitquant::stq;
using torch::headeronly::ScalarType;

// Splits [0, count) over the package's worker pool in small ranges.
void parallel(std::int64_t count, std::function<void(std::int64_t)> const &body) {
  const std::int64_t pieces =
      std::min<std::int64_t>(count, 8 * std::int64_t(orbitquant::cpu::requested_threads()));
  std::vector<std::pair<std::int64_t, std::int64_t>> ranges;
  for (std::int64_t i = 0; i < pieces; ++i) {
    ranges.emplace_back(count * i / pieces, count * (i + 1) / pieces);
  }
  orbitquant::cpu::run_ranges(ranges, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; ++i) {
      body(i);
    }
  });
}

// Columns that are decoded at once: 16 rows of them fit in the first-level cache.
constexpr std::int64_t kBlock = 256;

// Calls body(first, width, values) for every block of columns of 16 outputs. Row r of the block is
// values[r * kBlock]: the exact codebook values times 4096.
template <typename body_t>
void decode_blocks(
    std::uint8_t const *tiles, std::int64_t in_features, int bits, body_t const &body) {
  const std::int64_t tile_bytes = stq::format(bits).tile_bytes();
  alignas(64) std::int16_t values[stq::kTile * kBlock];
  for (std::int64_t first = 0; first < in_features; first += kBlock) {
    const std::int64_t width = std::min(kBlock, in_features - first);
    for (std::int64_t i = 0; i < width; i += stq::kTile) {
      stq::decode_tile(tiles + (first + i) / stq::kTile * tile_bytes, bits, values + i, kBlock);
    }
    body(first, width, values);
  }
}

template <typename value_t>
void decode_rows(
    std::uint8_t const *packed,
    float const *scales,
    std::int64_t out_features,
    std::int64_t in_features,
    int bits,
    value_t *out) {
  const std::size_t band_bytes = stq::packed_bytes(stq::kTile, in_features, bits);
  const float unit = static_cast<float>(stq::unit_scale(bits));
  parallel(out_features / stq::kTile, [&](std::int64_t band) {
    decode_blocks(
        packed + static_cast<std::size_t>(band) * band_bytes,
        in_features,
        bits,
        [&](std::int64_t first, std::int64_t width, std::int16_t const *values) {
          for (std::int64_t row = 0; row < stq::kTile; ++row) {
            const std::int64_t output = band * stq::kTile + row;
            const float scale = scales[output];
            std::int16_t const *from = values + row * kBlock;
            value_t *to = out + output * in_features + first;
            for (std::int64_t i = 0; i < width; ++i) {
              to[i] = static_cast<value_t>(
                  static_cast<float>(from[i]) * (1.0f / 4096.0f) * unit * scale);
            }
          }
        });
  });
}

// Floats in a vector register of the baseline instruction set.
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
using Lanes = __m128;
inline Lanes add_product(Lanes sum, Lanes a, Lanes b) { return _mm_add_ps(sum, _mm_mul_ps(a, b)); }
#else
#if defined(__GNUC__) || defined(__clang__)
using Lanes = float __attribute__((vector_size(16)));
#else
using Lanes = float;
#endif
inline Lanes add_product(Lanes sum, Lanes a, Lanes b) { return sum + a * b; }
#endif

// Sum of the products of `count` floats, a multiple of 16.
inline float dot(float const *a, float const *b, std::int64_t count) {
  constexpr std::int64_t kLanes = sizeof(Lanes) / sizeof(float), kRegisters = 8;
  const auto load = [](float const *from) {
    Lanes lanes;
    std::memcpy(&lanes, from, sizeof(lanes));
    return lanes;
  };
  Lanes sums[kRegisters] = {};
  std::int64_t i = 0;
  for (; i + kRegisters * kLanes <= count; i += kRegisters * kLanes) {
    for (std::int64_t k = 0; k < kRegisters; ++k) {
      sums[k] = add_product(sums[k], load(a + i + k * kLanes), load(b + i + k * kLanes));
    }
  }
  for (std::int64_t k = 0; i < count; i += kLanes, ++k) {
    sums[k] = add_product(sums[k], load(a + i), load(b + i));
  }
  float values[kRegisters * kLanes];
  std::memcpy(values, sums, sizeof(values));
  return std::accumulate(values, values + kRegisters * kLanes, 0.0f);
}

// out[r][o] = scales[o] * sum(x[r][i] * weight[o][i]) + bias[o], reading each tile once.
template <typename value_t>
void multiply_rows(
    value_t const *x,
    std::uint8_t const *packed,
    float const *scales,
    float const *bias,
    std::int64_t rows,
    std::int64_t out_features,
    std::int64_t in_features,
    int bits,
    value_t *out) {
  const std::size_t band_bytes = stq::packed_bytes(stq::kTile, in_features, bits);
  const float unit = static_cast<float>(stq::unit_scale(bits)) / 4096.0f;
  std::vector<float> inputs(static_cast<std::size_t>(rows * in_features));
  std::transform(x, x + rows * in_features, inputs.begin(), [](value_t value) {
    return static_cast<float>(value);
  });
  parallel(out_features / stq::kTile, [&](std::int64_t band) {
    std::vector<float> sums(static_cast<std::size_t>(rows * stq::kTile), 0.0f);
    decode_blocks(
        packed + static_cast<std::size_t>(band) * band_bytes,
        in_features,
        bits,
        [&](std::int64_t first, std::int64_t width, std::int16_t const *values) {
          for (std::int64_t i = 0; i < stq::kTile; ++i) {
            alignas(64) float weight[kBlock];
            std::transform(
                values + i * kBlock, values + i * kBlock + width, weight, [](std::int16_t value) {
                  return static_cast<float>(value);
                });
            for (std::int64_t row = 0; row < rows; ++row) {
              sums[static_cast<std::size_t>(row * stq::kTile + i)] +=
                  dot(weight, inputs.data() + row * in_features + first, width);
            }
          }
        });
    for (std::int64_t row = 0; row < rows; ++row) {
      for (std::int64_t i = 0; i < stq::kTile; ++i) {
        const std::int64_t output = band * stq::kTile + i;
        const float sum =
            sums[static_cast<std::size_t>(row * stq::kTile + i)] * unit * scales[output];
        out[row * out_features + output] =
            static_cast<value_t>(bias == nullptr ? sum : sum + bias[output]);
      }
    }
  });
}

// The checks that the products and the decoder share.
void check_matrix(
    OrbitQuantTensor const &packed,
    OrbitQuantTensor const &row_scales,
    std::int64_t out_features,
    std::int64_t in_features,
    int64_t bits) {
  STD_TORCH_CHECK(
      packed.scalar_type() == ScalarType::Byte && packed.is_contiguous(),
      "packed must be contiguous uint8");
  STD_TORCH_CHECK(
      row_scales.scalar_type() == ScalarType::Float && row_scales.is_contiguous() &&
          row_scales.numel() == out_features,
      "row_scales must be one contiguous float32 per output");
  STD_TORCH_CHECK(
      static_cast<std::size_t>(packed.numel()) ==
          stq::packed_bytes(out_features, in_features, static_cast<int>(bits)),
      "packed has the wrong size");
}

}  // namespace

void stq_encode_cpu(OrbitQuantTensor &packed, OrbitQuantTensor const &weight, int64_t bits) {
  STD_TORCH_CHECK(weight.dim() == 2, "weight must be a matrix");
  STD_TORCH_CHECK(weight.scalar_type() == ScalarType::Float, "weight must be float32");
  STD_TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
  STD_TORCH_CHECK(packed.scalar_type() == ScalarType::Byte, "packed must be uint8");
  const std::size_t bytes =
      stq::packed_bytes(weight.size(0), weight.size(1), static_cast<int>(bits));
  STD_TORCH_CHECK(
      static_cast<std::size_t>(packed.numel()) == bytes, "packed has the wrong size");
  stq::encode(
      weight.const_data_ptr<float>(),
      weight.size(1),
      weight.size(0),
      weight.size(1),
      static_cast<int>(bits),
      stq::TileOrder::kOutputMajor,
      packed.mutable_data_ptr<std::uint8_t>(),
      parallel);
}

void stq_decode_cpu(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &packed,
    OrbitQuantTensor const &row_scales,
    int64_t bits) {
  STD_TORCH_CHECK(out.dim() == 2 && out.is_contiguous(), "out must be a contiguous matrix");
  const std::int64_t rows = out.size(0), columns = out.size(1);
  check_matrix(packed, row_scales, rows, columns, bits);
  auto const *data = packed.const_data_ptr<std::uint8_t>();
  auto const *scales = row_scales.const_data_ptr<float>();
  const int width = static_cast<int>(bits);
  switch (out.scalar_type()) {
    case ScalarType::Float:
      decode_rows(data, scales, rows, columns, width, out.mutable_data_ptr<float>());
      break;
    case ScalarType::Half:
      decode_rows(
          data, scales, rows, columns, width, out.mutable_data_ptr<torch::headeronly::Half>());
      break;
    case ScalarType::BFloat16:
      decode_rows(
          data, scales, rows, columns, width, out.mutable_data_ptr<torch::headeronly::BFloat16>());
      break;
    default:
      STD_TORCH_CHECK(false, "out must be float32, float16 or bfloat16");
  }
}

void matmul_stq_rows_cpu(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &x,
    OrbitQuantTensor const &packed,
    OrbitQuantTensor const &row_scales,
    OrbitQuantTensor const &bias,
    bool has_bias,
    int64_t bits) {
  STD_TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "x must be a contiguous matrix");
  STD_TORCH_CHECK(
      out.dim() == 2 && out.is_contiguous() && out.size(0) == x.size(0) &&
          out.scalar_type() == x.scalar_type(),
      "out must be a contiguous matrix with the rows and the dtype of x");
  const std::int64_t rows = x.size(0), in_features = x.size(1), out_features = out.size(1);
  check_matrix(packed, row_scales, out_features, in_features, bits);
  STD_TORCH_CHECK(
      !has_bias || (bias.scalar_type() == ScalarType::Float && bias.is_contiguous() &&
                    bias.numel() == out_features),
      "bias must be one contiguous float32 per output");
  const auto run = [&](auto const *input, auto *output) {
    multiply_rows(
        input,
        packed.const_data_ptr<std::uint8_t>(),
        row_scales.const_data_ptr<float>(),
        has_bias ? bias.const_data_ptr<float>() : nullptr,
        rows,
        out_features,
        in_features,
        static_cast<int>(bits),
        output);
  };
  using torch::headeronly::BFloat16;
  using torch::headeronly::Half;
  switch (x.scalar_type()) {
    case ScalarType::Float:
      run(x.const_data_ptr<float>(), out.mutable_data_ptr<float>());
      break;
    case ScalarType::Half:
      run(x.const_data_ptr<Half>(), out.mutable_data_ptr<Half>());
      break;
    case ScalarType::BFloat16:
      run(x.const_data_ptr<BFloat16>(), out.mutable_data_ptr<BFloat16>());
      break;
    default:
      STD_TORCH_CHECK(false, "x must be float32, float16 or bfloat16");
  }
}
