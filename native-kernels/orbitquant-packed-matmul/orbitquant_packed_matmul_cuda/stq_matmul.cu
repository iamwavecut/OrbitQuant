// STQ weight tiles on CUDA: the decoder to dense weights, the product of INT8 activations and
// tiles, and the rotation that quantizes the activations.
#include "../torch-ext/torch_binding.h"
#include "../torch-ext/torch_stable_cuda.h"

#include <cstdint>
#include <optional>
#include <type_traits>

#include "orbitquant/rpbh_cuda.h"
#include "orbitquant/stq.h"
#include "orbitquant/stq_product.h"

namespace stq = orbitquant::stq;
using torch::headeronly::ScalarType;

namespace {

constexpr int kThreads = 256;

// Each thread writes four consecutive inputs of one output.
template <typename T>
__device__ __forceinline__ void decode_group(const stq::Format f, const stq::Codebook codebook,
                                             T *__restrict__ out,
                                             const uint32_t *__restrict__ packed,
                                             const float *__restrict__ row_scales,
                                             float unit_scale, int64_t outputs, int64_t columns) {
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
    const float value = stq::decode_window(codebook, window, slot % f.values_per_window);
    out[at * 4 + i] = static_cast<T>(value * unit_scale * row_scales[output]);
  }
}

template <int kBits, typename T>
__global__ void orbitquant_stq_decode_kernel(
    T *__restrict__ out, const uint32_t *__restrict__ packed, const float *__restrict__ row_scales,
    float unit_scale, int64_t outputs, int64_t columns) {
  constexpr stq::Format f = stq::format(kBits);
  constexpr stq::Codebook c = stq::codebook_constants(kBits);
  decode_group(f, c, out, packed, row_scales, unit_scale, outputs, columns);
}

// The widths without a kernel of their own.
template <typename T>
__global__ void orbitquant_stq_decode_any_kernel(
    stq::Format f, stq::Codebook c, T *__restrict__ out, const uint32_t *__restrict__ packed,
    const float *__restrict__ row_scales, float unit_scale, int64_t outputs, int64_t columns) {
  decode_group(f, c, out, packed, row_scales, unit_scale, outputs, columns);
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

std::optional<stq::ValueType> value_type(OrbitQuantTensor const &tensor) {
  switch (tensor.scalar_type()) {
    case ScalarType::Float:
      return stq::ValueType::kFloat32;
    case ScalarType::BFloat16:
      return stq::ValueType::kBfloat16;
    case ScalarType::Half:
      return stq::ValueType::kFloat16;
    default:
      return std::nullopt;
  }
}

bool is_aligned(OrbitQuantTensor const &tensor, uintptr_t bytes) {
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % bytes == 0;
}

bool is_vector(OrbitQuantTensor const &tensor, OrbitQuantTensor const &like, ScalarType type,
               int64_t size) {
  return tensor.device() == like.device() && tensor.is_contiguous() &&
         tensor.scalar_type() == type && tensor.numel() == size;
}

// Checks what the rotation kernels read, and returns the device tables of the rotation.
stq::cuda::RotationTables rotation_tables(OrbitQuantTensor const &x,
                                          OrbitQuantTensor const &permutation,
                                          OrbitQuantTensor const &signs, int64_t block) {
  STD_TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && value_type(x),
                  "x must be a contiguous CUDA matrix of float32, float16 or bfloat16");
  STD_TORCH_CHECK(is_vector(permutation, x, ScalarType::Int, x.size(1)),
                  "permutation must be one contiguous int32 per input");
  STD_TORCH_CHECK(is_vector(signs, x, ScalarType::Char, x.size(1)),
                  "signs must be one contiguous int8 per input");
  return {permutation.mutable_data_ptr<int32_t>(), signs.mutable_data_ptr<int8_t>(), x.size(1),
          block};
}

template <typename T>
void launch_decode(OrbitQuantTensor &out, const uint32_t *packed,
                   OrbitQuantTensor const &row_scales, int bits) {
  const auto blocks = unsigned((out.numel() / 4 + kThreads - 1) / kThreads);
  const auto stream = orbitquant::cuda::current_stream();
  const auto launch = [&](auto *kernel, auto... leading) {
    kernel<<<blocks, kThreads, 0, stream>>>(
        leading..., out.mutable_data_ptr<T>(), packed, row_scales.mutable_data_ptr<float>(),
        float(stq::unit_scale(bits)), out.size(0), out.size(1) / stq::kTile);
  };
  const stq::Format f = stq::format(bits);
  switch (f.bits) {
    case 2: return launch(orbitquant_stq_decode_kernel<2, T>);
    case 3: return launch(orbitquant_stq_decode_kernel<3, T>);
    case 4: return launch(orbitquant_stq_decode_kernel<4, T>);
    case 5: return launch(orbitquant_stq_decode_kernel<5, T>);
    case 24: return launch(orbitquant_stq_decode_kernel<24, T>);
    case 28: return launch(orbitquant_stq_decode_kernel<28, T>);
    case 40: return launch(orbitquant_stq_decode_kernel<40, T>);
    default:
      return launch(orbitquant_stq_decode_any_kernel<T>, f, stq::codebook_constants(bits));
  }
}

}  // namespace

void matmul_stq(OrbitQuantTensor &out, OrbitQuantTensor const &x, OrbitQuantTensor const &x_scales,
                OrbitQuantTensor const &packed, OrbitQuantTensor const &row_scales,
                OrbitQuantTensor const &bias, bool has_bias, OrbitQuantTensor const &workspace,
                double scale, int64_t bits) {
  STD_TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == ScalarType::Char &&
                      x.dim() == 2 && is_aligned(x, 4),
                  "x must be a contiguous, 4-byte aligned CUDA INT8 matrix");
  const int64_t rows = x.size(0);
  const auto on_device = [&](OrbitQuantTensor const &tensor) {
    return tensor.device() == x.device() && tensor.is_contiguous();
  };
  STD_TORCH_CHECK(on_device(out) && out.dim() == 2 && out.size(0) == rows && value_type(out),
                  "out must be a contiguous floating point matrix with the rows of x");
  STD_TORCH_CHECK(is_vector(x_scales, x, ScalarType::Float, rows),
                  "x_scales must be one contiguous float32 per row");
  STD_TORCH_CHECK(on_device(row_scales) && row_scales.numel() == out.size(1) &&
                      value_type(row_scales),
                  "row_scales must be one contiguous floating point value per output");
  STD_TORCH_CHECK(!has_bias || is_vector(bias, x, out.scalar_type(), out.size(1)),
                  "bias must be one contiguous value of the output type per output");
  STD_TORCH_CHECK(packed.device() == x.device() && is_aligned(packed, 16),
                  "packed must be 16-byte aligned on the device of x");
  packed_words(packed, out.size(1), x.size(1), int(bits));
  const size_t scratch = stq::cuda::product_workspace_bytes(rows, x.size(1));
  STD_TORCH_CHECK(scratch == 0 ||
                      (on_device(workspace) && workspace.scalar_type() == ScalarType::Char &&
                       size_t(workspace.numel()) >= scratch && is_aligned(workspace, 16)),
                  "workspace must be 16-byte aligned INT8 values for every block of 8 rows and 64 "
                  "inputs");
  const orbitquant::cuda::DeviceGuard guard(x);
  stq::cuda::Product product{};
  product.x = x.mutable_data_ptr<int8_t>();
  product.x_scales = x_scales.mutable_data_ptr<float>();
  product.packed = packed.mutable_data_ptr<uint8_t>();
  product.bits = int(bits);
  product.order = stq::TileOrder::kOutputMajor;
  product.output_scales = row_scales.data_ptr();
  product.output_scales_type = *value_type(row_scales);
  product.scale = float(scale);
  product.bias = has_bias ? bias.data_ptr() : nullptr;
  product.out = out.mutable_data_ptr();
  product.type = *value_type(out);
  product.rows = rows;
  product.outputs = out.size(1);
  product.inputs = x.size(1);
  stq::cuda::multiply(product, scratch == 0 ? nullptr : workspace.mutable_data_ptr(),
                      orbitquant::cuda::current_stream());
}

void rpbh_rotate(OrbitQuantTensor &out, OrbitQuantTensor const &x,
                 OrbitQuantTensor const &permutation, OrbitQuantTensor const &signs,
                 int64_t block) {
  const auto tables = rotation_tables(x, permutation, signs, block);
  STD_TORCH_CHECK(is_vector(out, x, x.scalar_type(), x.numel()),
                  "out must be contiguous and have the type and the size of x");
  const orbitquant::cuda::DeviceGuard guard(x);
  stq::cuda::rotate(x.data_ptr(), *value_type(x), x.size(0), tables, out.mutable_data_ptr(),
                    orbitquant::cuda::current_stream());
}

void rpbh_quantize(OrbitQuantTensor &codes, OrbitQuantTensor &scales, OrbitQuantTensor const &x,
                   OrbitQuantTensor const &permutation, OrbitQuantTensor const &signs,
                   int64_t block, OrbitQuantTensor const &boundaries,
                   OrbitQuantTensor const &level_codes, double eps) {
  const auto tables = rotation_tables(x, permutation, signs, block);
  STD_TORCH_CHECK(is_vector(codes, x, ScalarType::Char, x.numel()) && is_aligned(codes, 4),
                  "codes must be contiguous, 4-byte aligned int8 of the size of x");
  STD_TORCH_CHECK(is_vector(scales, x, ScalarType::Float, x.size(0)),
                  "scales must be one contiguous float32 per row");
  const int64_t levels = level_codes.numel();
  STD_TORCH_CHECK(levels == 0 ||
                      (is_vector(level_codes, x, ScalarType::Char, levels) &&
                       is_vector(boundaries, x, ScalarType::Float, levels - 1)),
                  "a codebook has one int8 code per level and a float32 boundary between levels");
  stq::cuda::ActivationTables table{};
  if (levels > 0) {
    table = {boundaries.mutable_data_ptr<float>(), level_codes.mutable_data_ptr<int8_t>(),
             int(levels), float(eps)};
  }
  const orbitquant::cuda::DeviceGuard guard(x);
  stq::cuda::quantize_activations(x.data_ptr(), *value_type(x), x.size(0), tables,
                                  levels > 0 ? &table : nullptr, codes.mutable_data_ptr<int8_t>(),
                                  scales.mutable_data_ptr<float>(),
                                  orbitquant::cuda::current_stream());
}

// Whether the kernels above rotate rows of `dim` values in Hadamard blocks of `block` on the GPU of
// `tensor`.
bool rpbh_supports(OrbitQuantTensor const &tensor, int64_t dim, int64_t block) {
  STD_TORCH_CHECK(tensor.is_cuda(), "rpbh_supports takes a CUDA tensor");
  const orbitquant::cuda::DeviceGuard guard(tensor);
  return stq::cuda::rotation_supported(dim, block);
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
  switch (out.scalar_type()) {
    case ScalarType::Float:
      launch_decode<float>(out, words, row_scales, int(bits));
      break;
    case ScalarType::Half:
      launch_decode<c10::Half>(out, words, row_scales, int(bits));
      break;
    case ScalarType::BFloat16:
      launch_decode<c10::BFloat16>(out, words, row_scales, int(bits));
      break;
    default:
      STD_TORCH_CHECK(false, "out must be float32, float16 or bfloat16");
  }
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

// Whether this library has machine code or PTX that runs on the GPU of `tensor`.
bool has_code_for(OrbitQuantTensor const &tensor) {
  STD_TORCH_CHECK(tensor.is_cuda(), "has_code_for takes a CUDA tensor");
  const orbitquant::cuda::DeviceGuard guard(tensor);
  cudaFuncAttributes attributes;
  if (cudaFuncGetAttributes(&attributes, orbitquant_stq_decode_kernel<4, float>) == cudaSuccess) {
    // Code for GPUs before 8.0 also runs on newer ones, but its kernels for 8.0 are empty.
    return attributes.ptxVersion >= 80 ||
           orbitquant::cuda::current_device_properties()->major < 8;
  }
  cudaGetLastError();  // The failed query must not turn up in a later check.
  return false;
}
