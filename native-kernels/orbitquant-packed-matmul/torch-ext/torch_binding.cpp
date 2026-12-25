#include <torch/csrc/stable/library.h>

#include "torch_binding.h"

#if defined(CPU_KERNEL)
STABLE_TORCH_LIBRARY(orbitquant_cpu, ops) {
  ops.def(
      "matmul_packed_weight(Tensor! out, Tensor x, Tensor packed_weight_indices, "
      "Tensor row_norms, Tensor centroids, Tensor bias, bool has_bias, int bits, "
      "int out_features, int in_features, int block_m, int block_n, int block_k) -> ()");
  ops.def(
      "quantize_activations_cpu(Tensor! out, Tensor x, Tensor permutation, "
      "Tensor signs, Tensor centroids, Tensor boundaries, float eps, "
      "float inv_sqrt_block, int block_size) -> ()");
  ops.def(
      "matmul_packed_adaln_int4_cpu(Tensor! out, Tensor x, Tensor packed_weight, "
      "Tensor scales, Tensor bias, bool has_bias, int out_features, "
      "int in_features, int group_size) -> ()");
  ops.def("stq_encode_cpu(Tensor! packed, Tensor weight, int bits) -> ()");
  ops.def("stq_decode_cpu(Tensor! out, Tensor packed, Tensor row_scales, int bits) -> ()");
  ops.def(
      "matmul_stq_rows_cpu(Tensor! out, Tensor x, Tensor packed, Tensor row_scales, Tensor bias, "
      "bool has_bias, int bits) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(orbitquant_cpu, CPU, ops) {
  ops.impl("matmul_packed_weight", TORCH_BOX(&matmul_packed_weight));
  ops.impl("quantize_activations_cpu", TORCH_BOX(&quantize_activations_cpu));
  ops.impl(
      "matmul_packed_adaln_int4_cpu",
      TORCH_BOX(&matmul_packed_adaln_int4_cpu));
  ops.impl("stq_encode_cpu", TORCH_BOX(&stq_encode_cpu));
  ops.impl("stq_decode_cpu", TORCH_BOX(&stq_decode_cpu));
  ops.impl("matmul_stq_rows_cpu", TORCH_BOX(&matmul_stq_rows_cpu));
}
#elif defined(CUDA_KERNEL)
STABLE_TORCH_LIBRARY(orbitquant_cuda, ops) {
  ops.def(
      "matmul_packed_weight(Tensor! out, Tensor x, Tensor packed_weight_indices, "
      "Tensor row_norms, Tensor centroids, Tensor bias, bool has_bias, int bits, "
      "int out_features, int in_features, int block_m, int block_n, int block_k) -> ()");
  ops.def(
      "matmul_packed_w4a4_int8(Tensor! out, Tensor packed_activations, "
      "Tensor packed_weight_indices, Tensor token_norms, Tensor row_norms, "
      "Tensor activation_codes, Tensor weight_codes, Tensor bias, bool has_bias, "
      "float activation_scale, float weight_scale, int out_features, "
      "int in_features, int tile_m, int tile_n, bool async_packed, "
      "bool weight_k_major) -> ()");
  ops.def(
      "quantize_activations_packed_w4(Tensor! packed_out, Tensor! norms_out, "
      "Tensor x, Tensor permutation, Tensor signs, Tensor boundaries, float eps, "
      "float inv_sqrt_block, int threads) -> ()");
  ops.def(
      "quantize_activations_int8(Tensor! int8_out, Tensor! norms_out, Tensor x, "
      "Tensor permutation, Tensor signs, Tensor boundaries, Tensor codes, float eps, "
      "float inv_sqrt_block, int threads) -> ()");
  ops.def("quantize_rows_int8(Tensor! out, Tensor! scales, Tensor x) -> ()");
  ops.def(
      "matmul_int8_rows(Tensor! out, Tensor x, Tensor x_scales, Tensor w, Tensor w_scales, "
      "Tensor bias, bool has_bias) -> ()");
  ops.def(
      "matmul_stq(Tensor! out, Tensor x, Tensor x_scales, Tensor packed, Tensor row_scales, "
      "Tensor bias, bool has_bias, Tensor workspace, float scale, int bits) -> ()");
  ops.def("rpbh_rotate(Tensor! out, Tensor x, Tensor permutation, Tensor signs, int block) -> ()");
  ops.def(
      "rpbh_quantize(Tensor! codes, Tensor! scales, Tensor x, Tensor permutation, Tensor signs, "
      "int block, Tensor boundaries, Tensor level_codes, float eps) -> ()");
  ops.def("rpbh_supports(Tensor tensor, int dim, int block) -> bool");
  ops.def("stq_decode(Tensor! out, Tensor packed, Tensor row_scales, int bits) -> ()");
  ops.def("has_code_for(Tensor tensor) -> bool");
}

STABLE_TORCH_LIBRARY_IMPL(orbitquant_cuda, CUDA, ops) {
  ops.impl("matmul_packed_weight", TORCH_BOX(&matmul_packed_weight));
  ops.impl("matmul_packed_w4a4_int8", TORCH_BOX(&matmul_packed_w4a4_int8));
  ops.impl("quantize_activations_packed_w4", TORCH_BOX(&quantize_activations_packed_w4));
  ops.impl("quantize_activations_int8", TORCH_BOX(&quantize_activations_int8));
  ops.impl("quantize_rows_int8", TORCH_BOX(&quantize_rows_int8));
  ops.impl("matmul_int8_rows", TORCH_BOX(&matmul_int8_rows));
  ops.impl("matmul_stq", TORCH_BOX(&matmul_stq));
  ops.impl("rpbh_rotate", TORCH_BOX(&rpbh_rotate));
  ops.impl("rpbh_quantize", TORCH_BOX(&rpbh_quantize));
  ops.impl("rpbh_supports", TORCH_BOX(&rpbh_supports));
  ops.impl("stq_decode", TORCH_BOX(&stq_decode));
  ops.impl("has_code_for", TORCH_BOX(&has_code_for));
}
#endif
