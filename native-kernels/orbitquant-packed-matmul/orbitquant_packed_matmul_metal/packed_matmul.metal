#include <metal_stdlib>

// PyTorch compiles this file at run time without fast math; the MMA tiles need it for full speed.
#pragma METAL fp math_mode(fast)
#pragma METAL fp contract(fast)

using namespace metal;

struct PackedMatmulParams {
  long rows;
  long out_features;
  long in_features;
  long bits;
  long block_k;
  long has_bias;
};

struct alignas(16) PackedMMAReadVector {
  uchar values[16];
};

struct alignas(1) PackedMMARead3 {
  uchar values[3];
};

// Threadgroup memory of the largest tiles the dispatcher asks for:
// 32 x 128 activations with 128 x 32 weights, and two 32 x 40 padded MMA tiles.
constant uint packed_tiled_shared_values = 2 * 32 * 128;
constant uint packed_mma_shared_bytes = 2 * 32 * 40 * 2;

constant uint packed_gemv_simdgroups = 8;
constant uint packed_gemv_max_rows = 8;

// Skinny-batch GEMV: one simdgroup owns one output column, the 32 lanes strip
// the K dimension in 8-value segments (Bits bytes each), and the decoded
// weights are reused across every row of the batch. The packed column is read
// with one vector load per segment, which is what makes this path faster than
// a dequantized F.linear for small row counts: the weight stream is 16/Bits
// times smaller.
template <typename scalar_t, uint Bits>
inline void packed_matmul_gemv_value(
    device scalar_t *out,
    device const scalar_t *x,
    device const uchar *packed_weight_indices,
    device const float *row_norms,
    device const float *centroids,
    device const float *bias,
    constant PackedMatmulParams &params,
    threadgroup float *centroid_lut,
    uint2 group_id,
    uint thread_index,
    ushort simdgroup_id,
    ushort lane) {
  constexpr uint mask = (1u << Bits) - 1u;
  if (thread_index < (1u << Bits)) {
    centroid_lut[thread_index] = centroids[thread_index];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const long col = long(group_id.x) * packed_gemv_simdgroups + simdgroup_id;
  if (col >= params.out_features) {
    return;
  }
  const long rows = min(params.rows, long(packed_gemv_max_rows));
  device const uchar *column_bytes =
      packed_weight_indices + (col * params.in_features * Bits) / 8;

  float accumulators[packed_gemv_max_rows] = {};

  // Each lane consumes an 8-value segment (Bits bytes) per step; the 32 lanes
  // cover 256 values per iteration.
  const long segments = params.in_features / 8;
  for (long segment = long(lane); segment < segments; segment += 32) {
    const long byte_index = segment * Bits;
    uint low = 0;
    uint high = 0;
    if (Bits == 2) {
      low = uint(*reinterpret_cast<device const ushort *>(
          column_bytes + byte_index));
    } else if (Bits == 3) {
      const PackedMMARead3 bytes =
          *reinterpret_cast<device const PackedMMARead3 *>(
              column_bytes + byte_index);
      low = uint(bytes.values[0]) | (uint(bytes.values[1]) << 8) |
          (uint(bytes.values[2]) << 16);
    } else if (Bits == 4) {
      low = *reinterpret_cast<device const uint *>(column_bytes + byte_index);
    } else {
      // Six-byte segments are only 2-byte aligned; read three ushorts.
      const ushort word0 = *reinterpret_cast<device const ushort *>(
          column_bytes + byte_index);
      const ushort word1 = *reinterpret_cast<device const ushort *>(
          column_bytes + byte_index + 2);
      const ushort word2 = *reinterpret_cast<device const ushort *>(
          column_bytes + byte_index + 4);
      low = uint(word0) | (uint(word1) << 16);
      high = uint(word2);
    }

    float weights[8];
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < 8; ++idx) {
      uint raw;
      if (Bits == 6) {
        const uint bit_start = idx * 6;
        raw = bit_start < 32
            ? ((low >> bit_start) |
               (bit_start > 26 ? (high << (32 - bit_start)) : 0u))
            : (high >> (bit_start - 32));
      } else {
        raw = low >> (idx * Bits);
      }
      weights[idx] = centroid_lut[raw & mask];
    }

    const long k = segment * 8;
    for (long row = 0; row < rows; ++row) {
      device const scalar_t *x_row = x + row * params.in_features + k;
      float partial = 0.0f;
#pragma clang loop unroll(full)
      for (uint idx = 0; idx < 8; ++idx) {
        partial += weights[idx] * float(x_row[idx]);
      }
      accumulators[row] += partial;
    }
  }

  const float norm = row_norms[col];
  const float bias_value = params.has_bias != 0 ? bias[col] : 0.0f;
  for (long row = 0; row < rows; ++row) {
    const float value = simd_sum(accumulators[row]);
    if (lane == 0) {
      out[row * params.out_features + col] =
          scalar_t(value * norm + bias_value);
    }
  }
}

template <typename scalar_t>
inline void packed_matmul_tiled_value(
    device scalar_t *out,
    device const scalar_t *x,
    device const uchar *packed_weight_indices,
    device const float *row_norms,
    device const float *centroids,
    device const float *bias,
    constant PackedMatmulParams &params,
    threadgroup float *shared,
    uint2 tid,
    uint2 local_tid,
    uint2 threads_per_group) {
  const long col = tid.x;
  const long row = tid.y;
  const bool output_valid = row < params.rows && col < params.out_features;
  const long block_k = params.block_k;
  threadgroup float *x_tile = shared;
  threadgroup float *w_tile = shared + long(threads_per_group.y) * block_k;
  const long local_col = local_tid.x;
  const long local_row = local_tid.y;
  const long thread_linear = local_row * long(threads_per_group.x) + local_col;
  const long thread_count = long(threads_per_group.x) * long(threads_per_group.y);

  const uint mask = (1u << uint(params.bits)) - 1u;
  float acc = output_valid && params.has_bias != 0 ? bias[col] : 0.0f;

  for (long k_start = 0; k_start < params.in_features; k_start += block_k) {
    const long x_tile_values = long(threads_per_group.y) * block_k;
    for (long offset = thread_linear; offset < x_tile_values; offset += thread_count) {
      const long tile_row = offset / block_k;
      const long tile_k = offset - tile_row * block_k;
      const long global_row = long(tid.y) - local_row + tile_row;
      const long global_k = k_start + tile_k;
      float value = 0.0f;
      if (global_row < params.rows && global_k < params.in_features) {
        value = float(x[global_row * params.in_features + global_k]);
      }
      x_tile[offset] = value;
    }

    const long w_tile_values = block_k * long(threads_per_group.x);
    for (long offset = thread_linear; offset < w_tile_values; offset += thread_count) {
      const long tile_k = offset / long(threads_per_group.x);
      const long tile_col = offset - tile_k * long(threads_per_group.x);
      const long global_k = k_start + tile_k;
      const long global_col = long(tid.x) - local_col + tile_col;
      float value = 0.0f;
      if (global_col < params.out_features && global_k < params.in_features) {
        const long value_offset = global_col * params.in_features + global_k;
        const long bit_start = value_offset * params.bits;
        const long byte_index = bit_start >> 3;
        const long bit_offset = bit_start & 7;
        uint raw = packed_weight_indices[byte_index];
        if (bit_offset + params.bits > 8) {
          raw |= uint(packed_weight_indices[byte_index + 1]) << 8;
        }
        const uint index = (raw >> uint(bit_offset)) & mask;
        value = row_norms[global_col] * centroids[index];
      }
      w_tile[offset] = value;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (output_valid) {
      for (long tile_k = 0; tile_k < block_k && k_start + tile_k < params.in_features;
           ++tile_k) {
        acc += x_tile[local_row * block_k + tile_k] *
            w_tile[tile_k * long(threads_per_group.x) + local_col];
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (output_valid) {
    out[row * params.out_features + col] = scalar_t(acc);
  }
}

constant uint packed_mma_tile = 32;
constant uint packed_mma_padded_k = 40;

template <typename scalar_t>
inline void packed_mma_fragment(
    thread float2 &output,
    thread vec<scalar_t, 2> &lhs,
    thread vec<scalar_t, 2> &rhs,
    thread float2 &accumulator) {
  simdgroup_matrix<float, 8, 8> output_matrix;
  simdgroup_matrix<scalar_t, 8, 8> lhs_matrix;
  simdgroup_matrix<scalar_t, 8, 8> rhs_matrix;
  simdgroup_matrix<float, 8, 8> accumulator_matrix;
  reinterpret_cast<thread vec<scalar_t, 2> &>(lhs_matrix.thread_elements()) = lhs;
  reinterpret_cast<thread vec<scalar_t, 2> &>(rhs_matrix.thread_elements()) = rhs;
  reinterpret_cast<thread float2 &>(accumulator_matrix.thread_elements()) = accumulator;
  simdgroup_multiply_accumulate(
      output_matrix, lhs_matrix, rhs_matrix, accumulator_matrix);
  output = reinterpret_cast<thread float2 &>(output_matrix.thread_elements());
}

template <typename scalar_t, uint Bits>
inline void decode_packed_mma_weight_segment(
    threadgroup scalar_t *destination,
    device const uchar *packed_weight_indices,
    device const float *row_norms,
    device const float *centroids,
    long global_col,
    long global_k,
    long in_features) {
  constexpr uint values = 8;
  constexpr uint byte_count = Bits;
  constexpr uint mask = (1u << Bits) - 1u;
  const long value_offset = global_col * in_features + global_k;
  const long byte_index = (value_offset * Bits) >> 3;
  const float norm = row_norms[global_col];

  if (Bits == 2) {
    const ushort packed = *reinterpret_cast<device const ushort *>(
        packed_weight_indices + byte_index);
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < values; ++idx) {
      destination[idx] =
          scalar_t(norm * centroids[(uint(packed) >> (idx * 2)) & 3u]);
    }
    return;
  }

  if (Bits == 3) {
    const PackedMMARead3 bytes = *reinterpret_cast<device const PackedMMARead3 *>(
        packed_weight_indices + byte_index);
    const uint packed =
        uint(bytes.values[0]) | (uint(bytes.values[1]) << 8) |
        (uint(bytes.values[2]) << 16);
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < values; ++idx) {
      destination[idx] =
          scalar_t(norm * centroids[(packed >> (idx * 3)) & 7u]);
    }
    return;
  }

  if (Bits == 4) {
    const uchar4 packed = *reinterpret_cast<device const uchar4 *>(
        packed_weight_indices + byte_index);
#pragma clang loop unroll(full)
    for (uint idx = 0; idx < 4; ++idx) {
      const uchar value = packed[idx];
      destination[idx * 2] = scalar_t(norm * centroids[uint(value) & 15u]);
      destination[idx * 2 + 1] =
          scalar_t(norm * centroids[(uint(value) >> 4) & 15u]);
    }
    return;
  }

  uchar packed[byte_count];
#pragma clang loop unroll(full)
  for (uint idx = 0; idx < byte_count; ++idx) {
    packed[idx] = packed_weight_indices[byte_index + idx];
  }
#pragma clang loop unroll(full)
  for (uint idx = 0; idx < values; ++idx) {
    const uint bit_start = idx * Bits;
    const uint source_byte = bit_start >> 3;
    const uint shift = bit_start & 7u;
    uint raw = uint(packed[source_byte]);
    if (shift + Bits > 8u) {
      raw |= uint(packed[source_byte + 1]) << 8;
    }
    destination[idx] = scalar_t(norm * centroids[(raw >> shift) & mask]);
  }
}

template <typename scalar_t, uint Bits>
inline void packed_matmul_padded_mma_value(
    device scalar_t *out,
    device const scalar_t *x,
    device const uchar *packed_weight_indices,
    device const float *row_norms,
    device const float *centroids,
    device const float *bias,
    constant PackedMatmulParams &params,
    threadgroup uchar *shared,
    uint2 group_id,
    uint thread_index,
    ushort simdgroup_id,
    ushort lane) {
  threadgroup scalar_t *x_tile = reinterpret_cast<threadgroup scalar_t *>(shared);
  threadgroup scalar_t *weight_tile = x_tile + packed_mma_tile * packed_mma_padded_k;
  const long row_start = long(group_id.y) * packed_mma_tile;
  const long col_start = long(group_id.x) * packed_mma_tile;
  const ushort load_row = ushort(thread_index / 4);
  const ushort load_k = ushort(thread_index % 4) * 8;
  const ushort quad = lane / 4;
  const ushort fragment_row = (quad & 4) + ((lane / 2) % 4);
  const ushort fragment_col = (quad & 2) * 2 + (lane % 2) * 2;
  const ushort simd_row = 8 * (simdgroup_id / 2);
  const ushort simd_col = 8 * (simdgroup_id % 2);

  float2 accumulators[2][2];
#pragma clang loop unroll(full)
  for (ushort matrix_m = 0; matrix_m < 2; ++matrix_m) {
#pragma clang loop unroll(full)
    for (ushort matrix_n = 0; matrix_n < 2; ++matrix_n) {
      accumulators[matrix_m][matrix_n] = float2(0.0f);
    }
  }

  for (long k_start = 0; k_start < params.in_features; k_start += packed_mma_tile) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup scalar_t *x_destination =
        x_tile + load_row * packed_mma_padded_k + load_k;
    if (row_start + long(load_row) < params.rows) {
      *reinterpret_cast<threadgroup PackedMMAReadVector *>(x_destination) =
          *reinterpret_cast<device const PackedMMAReadVector *>(
              x + (row_start + long(load_row)) * params.in_features +
              k_start + long(load_k));
    } else {
#pragma clang loop unroll(full)
      for (ushort offset = 0; offset < 8; ++offset) {
        x_destination[offset] = scalar_t(0.0f);
      }
    }
    decode_packed_mma_weight_segment<scalar_t, Bits>(
        weight_tile + load_row * packed_mma_padded_k + load_k,
        packed_weight_indices,
        row_norms,
        centroids,
        col_start + long(load_row),
        k_start + long(load_k),
        params.in_features);
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (ushort matrix_k = 0; matrix_k < packed_mma_tile; matrix_k += 8) {
      vec<scalar_t, 2> x_fragments[2];
      vec<scalar_t, 2> weight_fragments[2];
      simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
      for (ushort matrix_m = 0; matrix_m < 2; ++matrix_m) {
        threadgroup const scalar_t *source =
            x_tile + (simd_row + fragment_row + matrix_m * 16) *
                packed_mma_padded_k +
            matrix_k + fragment_col;
        x_fragments[matrix_m] = vec<scalar_t, 2>(source[0], source[1]);
      }
      simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
      for (ushort matrix_n = 0; matrix_n < 2; ++matrix_n) {
        threadgroup const scalar_t *source =
            weight_tile + (simd_col + fragment_col + matrix_n * 16) *
                packed_mma_padded_k +
            matrix_k + fragment_row;
        weight_fragments[matrix_n] =
            vec<scalar_t, 2>(source[0], source[packed_mma_padded_k]);
      }
      simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
      for (ushort matrix_m = 0; matrix_m < 2; ++matrix_m) {
#pragma clang loop unroll(full)
        for (ushort matrix_n = 0; matrix_n < 2; ++matrix_n) {
          packed_mma_fragment(
              accumulators[matrix_m][matrix_n],
              x_fragments[matrix_m],
              weight_fragments[matrix_n],
              accumulators[matrix_m][matrix_n]);
        }
      }
    }
  }

#pragma clang loop unroll(full)
  for (ushort matrix_m = 0; matrix_m < 2; ++matrix_m) {
#pragma clang loop unroll(full)
    for (ushort matrix_n = 0; matrix_n < 2; ++matrix_n) {
      const long global_row =
          row_start + long(simd_row + fragment_row + matrix_m * 16);
      const long global_col =
          col_start + long(simd_col + fragment_col + matrix_n * 16);
      float2 values = accumulators[matrix_m][matrix_n];
      if (params.has_bias != 0) {
        values += float2(bias[global_col], bias[global_col + 1]);
      }
      if (global_row < params.rows) {
        out[global_row * params.out_features + global_col] = scalar_t(values[0]);
        out[global_row * params.out_features + global_col + 1] = scalar_t(values[1]);
      }
    }
  }
}

kernel void packed_matmul_forward_float(
    device float *out [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uchar *packed_weight_indices [[buffer(2)]],
    device const float *row_norms [[buffer(3)]],
    device const float *centroids [[buffer(4)]],
    device const float *bias [[buffer(5)]],
    constant PackedMatmulParams &params [[buffer(6)]],
    uint2 tid [[thread_position_in_grid]],
    uint2 local_tid [[thread_position_in_threadgroup]],
    uint2 threads_per_group [[threads_per_threadgroup]]) {
  threadgroup float shared[packed_tiled_shared_values];
  packed_matmul_tiled_value(
      out,
      x,
      packed_weight_indices,
      row_norms,
      centroids,
      bias,
      params,
      shared,
      tid,
      local_tid,
      threads_per_group);
}

kernel void packed_matmul_forward_half(
    device half *out [[buffer(0)]],
    device const half *x [[buffer(1)]],
    device const uchar *packed_weight_indices [[buffer(2)]],
    device const float *row_norms [[buffer(3)]],
    device const float *centroids [[buffer(4)]],
    device const float *bias [[buffer(5)]],
    constant PackedMatmulParams &params [[buffer(6)]],
    uint2 group_id [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    ushort simdgroup_id [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup uchar shared[packed_mma_shared_bytes];
#define ORBITQUANT_PACKED_MMA_HALF(BITS_VALUE)                              \
  packed_matmul_padded_mma_value<half, BITS_VALUE>(                         \
      out, x, packed_weight_indices, row_norms, centroids, bias, params,    \
      shared, group_id, thread_index, simdgroup_id, lane)
  switch (params.bits) {
    case 2:
      ORBITQUANT_PACKED_MMA_HALF(2);
      break;
    case 3:
      ORBITQUANT_PACKED_MMA_HALF(3);
      break;
    case 4:
      ORBITQUANT_PACKED_MMA_HALF(4);
      break;
    case 6:
      ORBITQUANT_PACKED_MMA_HALF(6);
      break;
  }
#undef ORBITQUANT_PACKED_MMA_HALF
}

kernel void packed_matmul_forward_bfloat16(
    device bfloat *out [[buffer(0)]],
    device const bfloat *x [[buffer(1)]],
    device const uchar *packed_weight_indices [[buffer(2)]],
    device const float *row_norms [[buffer(3)]],
    device const float *centroids [[buffer(4)]],
    device const float *bias [[buffer(5)]],
    constant PackedMatmulParams &params [[buffer(6)]],
    uint2 group_id [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    ushort simdgroup_id [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup uchar shared[packed_mma_shared_bytes];
#define ORBITQUANT_PACKED_MMA_BFLOAT16(BITS_VALUE)                          \
  packed_matmul_padded_mma_value<bfloat, BITS_VALUE>(                       \
      out, x, packed_weight_indices, row_norms, centroids, bias, params,    \
      shared, group_id, thread_index, simdgroup_id, lane)
  switch (params.bits) {
    case 2:
      ORBITQUANT_PACKED_MMA_BFLOAT16(2);
      break;
    case 3:
      ORBITQUANT_PACKED_MMA_BFLOAT16(3);
      break;
    case 4:
      ORBITQUANT_PACKED_MMA_BFLOAT16(4);
      break;
    case 6:
      ORBITQUANT_PACKED_MMA_BFLOAT16(6);
      break;
  }
#undef ORBITQUANT_PACKED_MMA_BFLOAT16
}

kernel void packed_matmul_forward_half_scalar(
    device half *out [[buffer(0)]],
    device const half *x [[buffer(1)]],
    device const uchar *packed_weight_indices [[buffer(2)]],
    device const float *row_norms [[buffer(3)]],
    device const float *centroids [[buffer(4)]],
    device const float *bias [[buffer(5)]],
    constant PackedMatmulParams &params [[buffer(6)]],
    uint2 tid [[thread_position_in_grid]],
    uint2 local_tid [[thread_position_in_threadgroup]],
    uint2 threads_per_group [[threads_per_threadgroup]]) {
  threadgroup float shared[packed_tiled_shared_values];
  packed_matmul_tiled_value(
      out,
      x,
      packed_weight_indices,
      row_norms,
      centroids,
      bias,
      params,
      shared,
      tid,
      local_tid,
      threads_per_group);
}

kernel void packed_matmul_forward_bfloat16_scalar(
    device bfloat *out [[buffer(0)]],
    device const bfloat *x [[buffer(1)]],
    device const uchar *packed_weight_indices [[buffer(2)]],
    device const float *row_norms [[buffer(3)]],
    device const float *centroids [[buffer(4)]],
    device const float *bias [[buffer(5)]],
    constant PackedMatmulParams &params [[buffer(6)]],
    uint2 tid [[thread_position_in_grid]],
    uint2 local_tid [[thread_position_in_threadgroup]],
    uint2 threads_per_group [[threads_per_threadgroup]]) {
  threadgroup float shared[packed_tiled_shared_values];
  packed_matmul_tiled_value(
      out,
      x,
      packed_weight_indices,
      row_norms,
      centroids,
      bias,
      params,
      shared,
      tid,
      local_tid,
      threads_per_group);
}

#define ORBITQUANT_PACKED_SMALL_ROWS_KERNEL(NAME, TYPE)                     \
  kernel void NAME(                                                        \
      device TYPE *out [[buffer(0)]],                                      \
      device const TYPE *x [[buffer(1)]],                                  \
      device const uchar *packed_weight_indices [[buffer(2)]],             \
      device const float *row_norms [[buffer(3)]],                          \
      device const float *centroids [[buffer(4)]],                          \
      device const float *bias [[buffer(5)]],                               \
      constant PackedMatmulParams &params [[buffer(6)]],                    \
      uint2 group_id [[threadgroup_position_in_grid]],                      \
      uint thread_index [[thread_index_in_threadgroup]],                    \
      ushort simdgroup_id [[simdgroup_index_in_threadgroup]],               \
      ushort lane [[thread_index_in_simdgroup]]) {                          \
    threadgroup float centroid_lut[64];                                     \
    switch (params.bits) {                                                  \
      case 2:                                                               \
        packed_matmul_gemv_value<TYPE, 2>(                                  \
            out, x, packed_weight_indices, row_norms, centroids, bias,      \
            params, centroid_lut, group_id, thread_index, simdgroup_id,     \
            lane);                                                          \
        break;                                                              \
      case 3:                                                               \
        packed_matmul_gemv_value<TYPE, 3>(                                  \
            out, x, packed_weight_indices, row_norms, centroids, bias,      \
            params, centroid_lut, group_id, thread_index, simdgroup_id,     \
            lane);                                                          \
        break;                                                              \
      case 4:                                                               \
        packed_matmul_gemv_value<TYPE, 4>(                                  \
            out, x, packed_weight_indices, row_norms, centroids, bias,      \
            params, centroid_lut, group_id, thread_index, simdgroup_id,     \
            lane);                                                          \
        break;                                                              \
      case 6:                                                               \
        packed_matmul_gemv_value<TYPE, 6>(                                  \
            out, x, packed_weight_indices, row_norms, centroids, bias,      \
            params, centroid_lut, group_id, thread_index, simdgroup_id,     \
            lane);                                                          \
        break;                                                              \
    }                                                                       \
  }

ORBITQUANT_PACKED_SMALL_ROWS_KERNEL(packed_matmul_forward_float_small_rows, float)
ORBITQUANT_PACKED_SMALL_ROWS_KERNEL(packed_matmul_forward_half_small_rows, half)
ORBITQUANT_PACKED_SMALL_ROWS_KERNEL(packed_matmul_forward_bfloat16_small_rows, bfloat)

#undef ORBITQUANT_PACKED_SMALL_ROWS_KERNEL
