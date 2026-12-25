#pragma once

#include <torch/csrc/stable/tensor.h>

using OrbitQuantTensor = torch::stable::Tensor;

void matmul_packed_weight(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &x,
    OrbitQuantTensor const &packed_weight_indices,
    OrbitQuantTensor const &row_norms,
    OrbitQuantTensor const &centroids,
    OrbitQuantTensor const &bias,
    bool has_bias,
    int64_t bits,
    int64_t out_features,
    int64_t in_features,
    int64_t block_m,
    int64_t block_n,
    int64_t block_k);

#if defined(CPU_KERNEL)
void quantize_activations_cpu(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &x,
    OrbitQuantTensor const &permutation,
    OrbitQuantTensor const &signs,
    OrbitQuantTensor const &centroids,
    OrbitQuantTensor const &boundaries,
    double eps,
    double inv_sqrt_block,
    int64_t block_size);

void matmul_packed_adaln_int4_cpu(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &x,
    OrbitQuantTensor const &packed_weight,
    OrbitQuantTensor const &scales,
    OrbitQuantTensor const &bias,
    bool has_bias,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size);

void stq_encode_cpu(OrbitQuantTensor &packed, OrbitQuantTensor const &weight, int64_t bits);

void stq_decode_cpu(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &packed,
    OrbitQuantTensor const &row_scales,
    int64_t bits);

void matmul_stq_rows_cpu(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &x,
    OrbitQuantTensor const &packed,
    OrbitQuantTensor const &row_scales,
    OrbitQuantTensor const &bias,
    bool has_bias,
    int64_t bits);
#endif

#if defined(CUDA_KERNEL)
void matmul_packed_w4a4_int8(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &packed_activations,
    OrbitQuantTensor const &packed_weight_indices,
    OrbitQuantTensor const &token_norms,
    OrbitQuantTensor const &row_norms,
    OrbitQuantTensor const &activation_codes,
    OrbitQuantTensor const &weight_codes,
    OrbitQuantTensor const &bias,
    bool has_bias,
    double activation_scale,
    double weight_scale,
    int64_t out_features,
    int64_t in_features,
    int64_t tile_m,
    int64_t tile_n,
    bool async_packed,
    bool weight_k_major);

void quantize_activations_packed_w4(
    OrbitQuantTensor &packed_out,
    OrbitQuantTensor &norms_out,
    OrbitQuantTensor const &x,
    OrbitQuantTensor const &permutation,
    OrbitQuantTensor const &signs,
    OrbitQuantTensor const &boundaries,
    double eps,
    double inv_sqrt_block,
    int64_t threads);

void quantize_activations_int8(
    OrbitQuantTensor &int8_out,
    OrbitQuantTensor &norms_out,
    OrbitQuantTensor const &x,
    OrbitQuantTensor const &permutation,
    OrbitQuantTensor const &signs,
    OrbitQuantTensor const &boundaries,
    OrbitQuantTensor const &codes,
    double eps,
    double inv_sqrt_block,
    int64_t threads);

void quantize_rows_int8(OrbitQuantTensor &out, OrbitQuantTensor &scales, OrbitQuantTensor const &x);

void matmul_int8_rows(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &x,
    OrbitQuantTensor const &x_scales,
    OrbitQuantTensor const &w,
    OrbitQuantTensor const &w_scales,
    OrbitQuantTensor const &bias,
    bool has_bias);

void matmul_stq(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &x,
    OrbitQuantTensor const &x_scales,
    OrbitQuantTensor const &packed,
    OrbitQuantTensor const &row_scales,
    OrbitQuantTensor const &bias,
    bool has_bias,
    OrbitQuantTensor const &workspace,
    double scale,
    int64_t bits);

void rpbh_rotate(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &x,
    OrbitQuantTensor const &permutation,
    OrbitQuantTensor const &signs,
    int64_t block);

void rpbh_quantize(
    OrbitQuantTensor &codes,
    OrbitQuantTensor &scales,
    OrbitQuantTensor const &x,
    OrbitQuantTensor const &permutation,
    OrbitQuantTensor const &signs,
    int64_t block,
    OrbitQuantTensor const &boundaries,
    OrbitQuantTensor const &level_codes,
    double eps);

bool rpbh_supports(OrbitQuantTensor const &tensor, int64_t dim, int64_t block);

void stq_decode(
    OrbitQuantTensor &out,
    OrbitQuantTensor const &packed,
    OrbitQuantTensor const &row_scales,
    int64_t bits);

bool has_code_for(OrbitQuantTensor const &tensor);
#endif
