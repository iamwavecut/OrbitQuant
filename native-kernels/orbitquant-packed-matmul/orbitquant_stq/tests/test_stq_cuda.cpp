// The CUDA codec against the CPU one, with timings.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "orbitquant/stq.h"
#include "orbitquant/stq_cuda.h"

using namespace orbitquant::stq;

#define REQUIRE(condition)                                                     \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);     \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace {

template <typename T>
struct Device {
  T* data = nullptr;
  std::size_t count;
  explicit Device(std::size_t n) : count(n) {
    REQUIRE(cudaMalloc(&data, n * sizeof(T)) == cudaSuccess);
  }
  explicit Device(const std::vector<T>& host) : Device(host.size()) {
    REQUIRE(cudaMemcpy(data, host.data(), count * sizeof(T), cudaMemcpyHostToDevice) ==
            cudaSuccess);
  }
  Device(const Device&) = delete;
  ~Device() { cudaFree(data); }
  std::vector<T> host() const {
    std::vector<T> out(count);
    REQUIRE(cudaMemcpy(out.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    return out;
  }
};

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

double nmse(const std::vector<float>& weight, const std::vector<float>& decoded) {
  double error = 0, energy = 0;
  for (std::size_t i = 0; i < weight.size(); ++i) {
    const double d = double(weight[i]) - decoded[i];
    error += d * d;
    energy += double(weight[i]) * weight[i];
  }
  return error / energy;
}

void test_codec(int bits, TileOrder order) {
  const int outputs = 64, inputs = 160;
  std::mt19937 rng(11);
  std::normal_distribution<float> normal;
  std::vector<float> weight(outputs * inputs), decoded(weight.size());
  for (auto& w : weight) w = normal(rng);
  std::vector<std::uint8_t> packed(packed_bytes(outputs, inputs, bits));
  encode(weight.data(), inputs, outputs, inputs, bits, order, packed.data());
  decode(packed.data(), outputs, inputs, bits, order, decoded.data(), inputs);
  const Device<float> device_weight(weight);
  const Device<std::uint8_t> device_packed(packed.size());
  const Device<std::uint8_t> workspace(cuda::encode_workspace_bytes(bits, 7));
  cuda::encode(device_weight.data, inputs, outputs, inputs, bits, order, device_packed.data,
               workspace.data, workspace.count, nullptr);
  const auto encoded = device_packed.host();
  std::vector<float> device_decoded(weight.size());
  decode(encoded.data(), outputs, inputs, bits, order, device_decoded.data(), inputs);
  const double host_error = nmse(weight, decoded), device_error = nmse(weight, device_decoded);
  std::size_t same = 0;
  for (std::size_t i = 0; i < packed.size(); ++i) same += packed[i] == encoded[i];
  std::printf("%d bits: error CPU %.6f CUDA %.6f, %.2f%% equal bytes\n", bits, host_error,
              device_error, 100.0 * double(same) / double(packed.size()));
  REQUIRE(std::fabs(host_error - device_error) < 1e-3 * host_error);

  for (auto& byte : packed) byte = std::uint8_t(rng());
  decode(packed.data(), outputs, inputs, bits, order, decoded.data(), inputs);
  const Device<std::uint8_t> random_packed(packed);
  const Device<float> values(weight.size());
  const Device<std::int8_t> codes(weight.size());
  cuda::decode(random_packed.data, outputs, inputs, bits, order, values.data, nullptr);
  cuda::decode_int8(random_packed.data, outputs, inputs, bits, order, codes.data, nullptr);
  REQUIRE(values.host() == decoded);
  const auto host_codes = codes.host();
  for (std::size_t i = 0; i < decoded.size(); ++i) {
    REQUIRE(std::fabs(host_codes[i] * int8_scale(bits) - decoded[i]) <= 0.501 * int8_scale(bits));
  }
}

void time_codec(int bits) {
  const int outputs = 1024, inputs = 4096;
  const double count = double(outputs) * inputs;
  std::mt19937 rng(5);
  std::normal_distribution<float> normal;
  std::vector<float> weight(std::size_t(outputs) * inputs);
  for (auto& w : weight) w = normal(rng);
  const Device<float> device_weight(weight);
  const Device<std::uint8_t> packed(packed_bytes(outputs, inputs, bits));
  const Device<std::uint8_t> workspace(cuda::encode_workspace_bytes(bits, 512));
  const Device<std::int8_t> codes(weight.size());
  for (int warm = 0; warm < 2; ++warm) {
    auto start = std::chrono::steady_clock::now();
    cuda::encode(device_weight.data, inputs, outputs, inputs, bits, TileOrder::kOutputMajor,
                 packed.data, workspace.data, workspace.count, nullptr);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    const double encode_time = seconds_since(start);
    start = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) {
      cuda::decode_int8(packed.data, outputs, inputs, bits, TileOrder::kOutputMajor, codes.data,
                        nullptr);
    }
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    if (warm == 1) {
      std::printf("%d bits: encode %.1f M weights/s, decode %.1f G weights/s\n", bits,
                  count / encode_time / 1e6, 100 * count / seconds_since(start) / 1e9);
    }
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("no CUDA device, skipped");
    return 0;
  }
  for (int bits = 2; bits <= 4; ++bits) {
    test_codec(bits, TileOrder::kOutputMajor);
    test_codec(bits, TileOrder::kInputMajor);
    time_codec(bits);
  }
  std::puts("ok");
}
