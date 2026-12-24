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
#include <utility>
#include <vector>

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

template <typename value_t>
void decode_rows(
    std::uint8_t const *packed,
    float const *scales,
    std::int64_t out_features,
    std::int64_t in_features,
    int bits,
    value_t *out) {
  const std::size_t band_bytes = stq::packed_bytes(stq::kTile, in_features, bits);
  const auto inline_run = [](std::int64_t count, std::function<void(std::int64_t)> const &body) {
    for (std::int64_t i = 0; i < count; ++i) {
      body(i);
    }
  };
  parallel(out_features / stq::kTile, [&](std::int64_t band) {
    thread_local std::vector<float> rows;
    rows.resize(static_cast<std::size_t>(stq::kTile * in_features));
    stq::decode(
        packed + static_cast<std::size_t>(band) * band_bytes,
        stq::kTile,
        in_features,
        bits,
        stq::TileOrder::kOutputMajor,
        rows.data(),
        in_features,
        inline_run);
    for (std::int64_t row = 0; row < stq::kTile; ++row) {
      const std::int64_t output = band * stq::kTile + row;
      for (std::int64_t i = 0; i < in_features; ++i) {
        out[output * in_features + i] =
            static_cast<value_t>(rows[static_cast<std::size_t>(row * in_features + i)] *
                                 scales[output]);
      }
    }
  });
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
  STD_TORCH_CHECK(
      packed.scalar_type() == ScalarType::Byte && packed.is_contiguous(),
      "packed must be contiguous uint8");
  STD_TORCH_CHECK(
      row_scales.scalar_type() == ScalarType::Float && row_scales.is_contiguous() &&
          row_scales.numel() == out.size(0),
      "row_scales must be one contiguous float32 per output");
  const std::int64_t rows = out.size(0), columns = out.size(1);
  STD_TORCH_CHECK(
      static_cast<std::size_t>(packed.numel()) ==
          stq::packed_bytes(rows, columns, static_cast<int>(bits)),
      "packed has the wrong size");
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
