// Device functions that decode an STQ tile in registers and multiply it by INT8 activations. A
// tile holds its weights in the order in which a tensor core reads a 16x16 operand, so a kernel
// stores no dense weight. The file defines no kernel: any number of .cu files of a program can
// include it, and NVRTC compiles it too.
#pragma once

#include "orbitquant/stq_format.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
#error "STQ tiles need compute capability 6.0: set CMAKE_CUDA_ARCHITECTURES to 60 or newer"
#endif

namespace orbitquant::stq::cuda {

// round(4096 * int8_factor * (binary16 sum of the halves of a hash)) as the low byte of the result:
// 384 + n / 4 has the integer n in the low bits of its mantissa. With these binary16 factors the
// codes are those of decode_window for every window. The FP16 units pick the halves of a register
// themselves, so this is faster than the packed instructions, which need the halves of two hashes
// rearranged first.
template <int kBits>
__device__ __forceinline__ unsigned short code_of(std::uint32_t hash) {
  constexpr unsigned short kFactor = kBits == 2 ? 0x79D1 : 0x7800;  // 47648, 32768
  constexpr unsigned short kRound = 0x5E00;                         // 384
  unsigned short low, high, value;
  asm("mov.b32 {%0, %1}, %2;" : "=h"(low), "=h"(high) : "r"(hash));
  asm("add.rn.f16 %0, %1, %2;" : "=h"(value) : "h"(low), "h"(high));
  asm("fma.rn.f16 %0, %1, %2, %3;" : "=h"(value) : "h"(value), "h"(kFactor), "h"(kRound));
  return value;
}

// The codes of two hashes, as the low bytes of the halves of the result.
template <int kBits>
__device__ __forceinline__ std::uint32_t two_codes(std::uint32_t first, std::uint32_t second) {
  std::uint32_t value;
  asm("mov.b32 %0, {%1, %2};"
      : "=r"(value)
      : "h"(code_of<kBits>(first)), "h"(code_of<kBits>(second)));
  return value;
}

// INT8 codes of four consecutive slots. Their last window ends `late` bits before `bits` does.
template <int kBits>
__device__ __forceinline__ std::uint32_t four_slot_codes(std::uint32_t bits, int late) {
  constexpr Format f = format(kBits);
  constexpr Codebook c = codebook_constants(kBits);
  std::uint32_t hashes[4];
#pragma unroll
  for (int i = 0; i < 4; i += f.values_per_window) {
    const int shift = (3 - i) / f.values_per_window * f.fresh_bits() + late;
    const std::uint32_t hash = ((bits >> shift) & ((1u << f.window_bits) - 1u)) * c.multiplier;
    hashes[i] = hash & c.masks[0];
    if constexpr (f.values_per_window == 2) {
      hashes[i + 1] = __funnelshift_l(hash, hash, 3) & c.masks[1];
    }
  }
  return __byte_perm(two_codes<kBits>(hashes[0], hashes[1]), two_codes<kBits>(hashes[2], hashes[3]),
                     0x6420);
}

// The two words of a tile that hold the lane's eight slots. They are the weights of the outputs
// lane / 4 and lane / 4 + 8 for the inputs i, i + 1, i + 8 and i + 9 with i = 2 * (lane % 4).
template <int kBits>
struct LaneWindow {
  int first, second, offset;

  __device__ __forceinline__ explicit LaneWindow(int lane) {
    constexpr int kWords = format(kBits).tile_words(), kTotal = 32 * kWords;
    // 32 bits hold the windows of four slots, at 2 bits those of all eight.
    constexpr int kSpan = kBits == 2 ? 32 : kBits == 3 ? 39 : 48;
    const int start = (lane * 8 * kBits + 8 * kBits - kSpan + kTotal) % kTotal;
    first = start / 32;
    second = first + 1 == kWords ? 0 : first + 1;
    offset = start % 32;
  }

  __device__ __forceinline__ uint2 words(const std::uint32_t* tile) const {
    return make_uint2(tile[first], tile[second]);
  }

  // The codes of outputs lane / 4 (x) and lane / 4 + 8 (y), one byte for each of the four inputs.
  __device__ __forceinline__ uint2 codes(uint2 words) const {
    if constexpr (kBits == 4) {  // the offset is 16
      return make_uint2(four_slot_codes<4>(__funnelshift_l(words.y, words.x, 16), 0),
                        four_slot_codes<4>(words.y, 0));
    } else {
      const std::uint32_t bits = __funnelshift_l(words.y, words.x, offset);
      if constexpr (kBits == 2) {
        return make_uint2(four_slot_codes<2>(bits, 8), four_slot_codes<2>(bits, 0));
      } else {
        const std::uint32_t late = __funnelshift_lc(words.y, words.x, offset + 7);
        return make_uint2(four_slot_codes<3>(bits, 5), four_slot_codes<3>(late, 0));
      }
    }
  }
  __device__ __forceinline__ uint2 codes(const std::uint32_t* tile) const {
    return codes(words(tile));
  }
};

// Adds the products of two tiles, 32 inputs, with 8 rows to the sums of a lane. `first` and
// `second` are the codes of a LaneWindow, each of the last two arguments is the lane's word of a
// tensor core operand of 8 rows and 16 inputs. One instruction takes both tiles: Blackwell needs as
// long for one of 16 inputs. Turing multiplies half a tile at a time; code for older GPUs does
// nothing.
__device__ __forceinline__ void multiply_tiles(int (&sums)[4], uint2 first, uint2 second,
                                               std::uint32_t first_inputs,
                                               std::uint32_t second_inputs) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};"
      : "+r"(sums[0]), "+r"(sums[1]), "+r"(sums[2]), "+r"(sums[3])
      : "r"(first.x), "r"(first.y), "r"(second.x), "r"(second.y), "r"(first_inputs),
        "r"(second_inputs));
#elif __CUDA_ARCH__ >= 750
  const std::uint32_t codes[2][2] = {{first.x, second.x}, {first.y, second.y}};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                 : "+r"(sums[i / 2 * 2]), "+r"(sums[i / 2 * 2 + 1])
                 : "r"(codes[i / 2][i % 2]), "r"(i % 2 == 0 ? first_inputs : second_inputs));
  }
#endif
}

// sum + a . b of four INT8 pairs. GPUs before compute capability 6.1 have no instruction for it.
__device__ __forceinline__ int dot4(int a, int b, int sum) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610
  return __dp4a(a, b, sum);
#else
  for (int shift = 0; shift < 32; shift += 8) {
    sum += int(static_cast<signed char>(a >> shift)) * int(static_cast<signed char>(b >> shift));
  }
  return sum;
#endif
}

}  // namespace orbitquant::stq::cuda
