// The codes that the lanes of stq_tile.cuh decode in registers against those of the CPU decoder.
#include "orbitquant/stq_tile.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "orbitquant/stq.h"
#include "stq_rows.h"

using namespace orbitquant::stq;

namespace {

void require(bool condition, const char* text) {
  if (condition) return;
  std::fprintf(stderr, "%s\n", text);
  std::exit(1);
}

// One warp per tile.
template <int kBits, template <int> class Window>
__global__ void decode_kernel(const std::uint32_t* tiles, uint2* codes) {
  const Window<kBits> window(threadIdx.x);
  codes[blockIdx.x * 32 + threadIdx.x] =
      window.codes(tiles + blockIdx.x * std::size_t(format(kBits).tile_words()));
}

__global__ void decode_any_kernel(cuda::AnyWidth width, const std::uint32_t* tiles, uint2* codes) {
  const cuda::AnyWindow window(threadIdx.x, width);
  codes[blockIdx.x * 32 + threadIdx.x] =
      window.codes(tiles + blockIdx.x * std::size_t(width.tile_words));
}

// Launches the decoder `launch` for random tiles and compares its codes with those of the CPU.
template <class Launch>
void test_codes(int bits, const char* name, const Launch& launch) {
  // So many random windows leave out one in 10^13 of the 2^16.
  constexpr int tiles = 16384;
  std::mt19937 rng(bits);
  std::vector<std::uint8_t> packed(packed_bytes(kTile, std::int64_t(tiles) * kTile, bits));
  for (auto& byte : packed) byte = std::uint8_t(rng());
  const Format f = format(bits);
  std::vector<std::uint32_t> words(packed.size() / 4);
  std::memcpy(words.data(), packed.data(), packed.size());

  std::uint32_t* device_packed;
  uint2* device_codes;
  std::vector<uint2> codes(std::size_t(tiles) * 32);
  require(cudaMalloc(&device_packed, packed.size()) == cudaSuccess, "no memory for the tiles");
  require(cudaMalloc(&device_codes, codes.size() * sizeof(uint2)) == cudaSuccess,
          "no memory for the codes");
  cudaMemcpy(device_packed, packed.data(), packed.size(), cudaMemcpyHostToDevice);
  // No code is -128.
  cudaMemset(device_codes, 0x80, codes.size() * sizeof(uint2));
  launch(tiles, device_packed, device_codes);
  require(cudaGetLastError() == cudaSuccess, "the kernel did not start");
  require(cudaMemcpy(codes.data(), device_codes, codes.size() * sizeof(uint2),
                     cudaMemcpyDeviceToHost) == cudaSuccess,
          "the kernel failed");
  const std::vector<float>& book = codebook(bits);
  std::size_t wrong = 0;
  for (std::size_t k = 0; k < codes.size() * 8; ++k) {
    const int slot = int(k % 256);
    const uint2 pair = codes[k / 8];
    const auto code = static_cast<signed char>((k % 8 < 4 ? pair.x : pair.y) >> 8 * (k % 4));
    const std::uint32_t window =
        read_window(&words[k / 256 * f.tile_words()], f, slot / f.values_per_window);
    const float value = book[window * f.values_per_window + slot % f.values_per_window];
    wrong += code != std::nearbyint(value * int8_factor(bits));
  }
  std::printf("%g bits, %s: %zu wrong codes of %zu\n", f.rate() / 16.0, name, wrong,
              codes.size() * 8);
  require(wrong == 0, "the lanes decode other codes");
  cudaFree(device_packed);
  cudaFree(device_codes);
}

template <int kBits>
void test_own_code() {
  test_codes(kBits, "LaneWindow", [](int tiles, const std::uint32_t* packed, uint2* codes) {
    decode_kernel<kBits, cuda::LaneWindow><<<tiles, 32>>>(packed, codes);
  });
  test_codes(kBits, "WarpWindow", [](int tiles, const std::uint32_t* packed, uint2* codes) {
    decode_kernel<kBits, cuda::WarpWindow><<<tiles, 32>>>(packed, codes);
  });
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("no CUDA device, skipped");
    return 0;
  }
  test_own_code<2>();
  test_own_code<3>();
  test_own_code<4>();
  test_own_code<5>();
  test_own_code<24>();
  test_own_code<28>();
  test_own_code<40>();
  for (const ExpectedWidth& width : kExpectedWidths) {
    const int bits = width.bits();
    test_codes(bits, "AnyWindow", [bits](int tiles, const std::uint32_t* packed, uint2* codes) {
      decode_any_kernel<<<tiles, 32>>>(cuda::AnyWidth(bits), packed, codes);
    });
  }
  std::puts("ok");
}
