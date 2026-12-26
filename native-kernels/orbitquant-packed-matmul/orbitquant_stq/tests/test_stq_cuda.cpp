// The CUDA codec, product and rotation against the CPU, with timings of the codec.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <tuple>
#include <vector>

#include "orbitquant/rpbh.h"
#include "orbitquant/rpbh_cuda.h"
#include "orbitquant/stq.h"
#include "orbitquant/stq_cuda.h"
#include "orbitquant/stq_product.h"
#include "stq_rows.h"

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
  std::printf("%g bits: error CPU %.6f CUDA %.6f, %.2f%% equal bytes\n",
              format(bits).rate() / 16.0, host_error, device_error,
              100.0 * double(same) / double(packed.size()));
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

// `shift` moves the activations from a 16-byte aligned address.
void test_product(int bits, TileOrder order, int rows, int outputs = 80, int inputs = 208,
                  int shift = 0) {
  std::mt19937 rng{std::uint32_t(rows)};
  std::vector<std::uint8_t> packed(packed_bytes(outputs, inputs, bits));
  for (auto& byte : packed) byte = std::uint8_t(rng());
  std::vector<std::int8_t> x(shift + rows * inputs);
  for (auto& code : x) code = std::int8_t(int(rng() % 255) - 127);
  std::vector<float> x_scales(rows), output_scales(outputs), bias(outputs);
  for (auto& value : x_scales) value = float(rng() % 1000 + 1) / 1000;
  for (auto& value : output_scales) value = float(rng() % 1000 + 1) / 1000;
  for (auto& value : bias) value = float(rng() % 1000) / 1000;
  const float scale = 1.0f / 1024;

  const Device<std::uint8_t> device_packed(packed);
  const Device<std::int8_t> codes(outputs * inputs), device_x(x);
  const Device<std::uint8_t> workspace(cuda::product_workspace_bytes(rows, inputs) + 1);
  const Device<float> device_x_scales(x_scales), device_output_scales(output_scales),
      device_bias(bias), out(rows * outputs);
  cuda::decode_int8(device_packed.data, outputs, inputs, bits, order, codes.data, nullptr);
  cuda::Product product{};
  product.x = device_x.data + shift;
  product.x_scales = device_x_scales.data;
  product.packed = device_packed.data;
  product.bits = bits;
  product.order = order;
  product.output_scales = device_output_scales.data;
  product.scale = scale;
  product.bias = device_bias.data;
  product.out = out.data;
  product.rows = rows;
  product.outputs = outputs;
  product.inputs = inputs;
  cuda::multiply(product, workspace.data, nullptr);
  const auto weight = codes.host();
  const auto actual = out.host();
  for (int r = 0; r < rows; ++r) {
    for (int o = 0; o < outputs; ++o) {
      int sum = 0;
      for (int i = 0; i < inputs; ++i) {
        sum += x[shift + r * inputs + i] * weight[o * inputs + i];
      }
      const float scaled = float(sum) * x_scales[r] * output_scales[o];
      REQUIRE(actual[r * outputs + o] == std::fma(scaled, scale, bias[o]));
    }
  }
}

void test_rotation(std::int64_t dim, std::int64_t block) {
  if (!cuda::rotation_supported(dim, block)) return;
  const std::int64_t rows = 5;
  const Rpbh rotation = make_rpbh(dim, 3, block);
  std::mt19937 rng(9);
  std::normal_distribution<float> normal;
  std::vector<float> x(rows * dim), expected(x.size());
  for (auto& value : x) value = normal(rng);
  rotate(x.data(), rows, rotation, expected.data());
  const Device<float> device_x(x), out(x.size()), scales(rows);
  const Device<std::int8_t> codes(x.size()), signs(rotation.signs);
  const Device<std::int32_t> permutation(rotation.permutation);
  const cuda::RotationTables tables{permutation.data, signs.data, dim, rotation.block};
  cuda::rotate(device_x.data, ValueType::kFloat32, rows, tables, out.data, nullptr);
  REQUIRE(out.host() == expected);

  cuda::quantize_activations(device_x.data, ValueType::kFloat32, rows, tables, nullptr, codes.data,
                             scales.data, nullptr);
  const auto host_codes = codes.host();
  const auto host_scales = scales.host();
  for (std::int64_t r = 0; r < rows; ++r) {
    float peak = 0.0f;
    for (std::int64_t i = 0; i < dim; ++i) peak = std::fmax(peak, std::fabs(expected[r * dim + i]));
    REQUIRE(host_scales[r] == peak / 127.0f);
    for (std::int64_t i = 0; i < dim; ++i) {
      REQUIRE(host_codes[r * dim + i] == std::nearbyint(expected[r * dim + i] / host_scales[r]));
    }
  }
}

// Rows at aligned addresses stay in registers, and at others in shared memory. Both kinds of
// kernels must write the same bits.
void test_rotation_kernels(std::int64_t dim, std::int64_t block, std::int64_t rows) {
  if (!cuda::rotation_supported(dim, block)) return;
  const std::size_t count = std::size_t(rows * dim);
  const Rpbh rotation = make_rpbh(dim, 5, block);
  std::mt19937 rng(7);
  std::normal_distribution<float> normal;
  std::vector<float> x(count), boundaries(15);
  for (std::size_t i = 0; i < count; ++i) {
    // Rows of zeros, of tiny values and of integers, whose sums cancel, are among them.
    const std::size_t kind = i / std::size_t(dim) % 4;
    const float value = normal(rng);
    x[i] = kind == 0 ? value : kind == 1 ? 0.0f : kind == 2 ? value * 1e-13f : std::rint(value);
  }
  for (int i = 0; i < 15; ++i) boundaries[i] = float(i - 7) * 0.3f / std::sqrt(float(dim));
  std::vector<std::int8_t> levels(16);
  for (int i = 0; i < 16; ++i) levels[i] = std::int8_t(i * 16 - 120);
  const Device<std::int8_t> signs(rotation.signs), level_codes(levels);
  const Device<std::int32_t> permutation(rotation.permutation);
  const Device<float> level_boundaries(boundaries);
  const cuda::RotationTables tables{permutation.data, signs.data, dim, rotation.block};
  const cuda::ActivationTables codebook{level_boundaries.data, level_codes.data, 16, 1e-10f};
  const auto run = [&](const float* rows_of_x, std::size_t shift) {
    const Device<float> out(count + shift), scales(rows), norms(rows);
    const Device<std::int8_t> codes(count), book_codes(count);
    const auto type = ValueType::kFloat32;
    cuda::rotate(rows_of_x, type, rows, tables, out.data + shift, nullptr);
    cuda::quantize_activations(rows_of_x, type, rows, tables, nullptr, codes.data, scales.data,
                               nullptr);
    cuda::quantize_activations(rows_of_x, type, rows, tables, &codebook, book_codes.data,
                               norms.data, nullptr);
    auto rotated = out.host();
    rotated.erase(rotated.begin(), rotated.begin() + std::ptrdiff_t(shift));
    return std::make_tuple(rotated, scales.host(), norms.host(), codes.host(), book_codes.host());
  };
  std::vector<float> shifted(1);
  shifted.insert(shifted.end(), x.begin(), x.end());
  const Device<float> device_x(x), device_shifted(shifted);
  const auto expected = run(device_shifted.data + 1, 0);
  REQUIRE(run(device_x.data, 0) == expected);
  REQUIRE(run(device_x.data, 1) == expected);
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
      std::printf("%g bits: encode %.1f M weights/s, decode %.1f G weights/s\n",
                  format(bits).rate() / 16.0, count / encode_time / 1e6,
                  100 * count / seconds_since(start) / 1e9);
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
  for (const ExpectedWidth& width : kExpectedWidths) {
    test_codec(width.bits(), TileOrder::kOutputMajor);
    test_codec(width.bits(), TileOrder::kInputMajor);
  }
  for (const int bits : {1, 18, 2, 24, 26, 3, 4, 5, 6, 8}) time_codec(bits);
  // The library picks the shape of the blocks from the rows, the outputs and the GPU.
  for (const int rows : {1, 3, 7, 8, 9, 30, 64, 100, 200, 330, 600}) {
    for (int bits = 2; bits <= 5; ++bits) {
      for (const int outputs : {80, 1536, 8192}) {
        test_product(bits, TileOrder::kOutputMajor, rows, outputs);
        test_product(bits, TileOrder::kInputMajor, rows, outputs);
      }
      if (rows < 8) test_product(bits, TileOrder::kOutputMajor, rows, 80, 208, 4);
    }
  }
  // With these the cases take every kernel with every shape and size of its blocks that the library
  // picks on V100, RTX 2080 Ti, 3090, 4060 Ti, 4090, 5090 and PRO 6000.
  const int more[][2] = {
      {1, 1920}, {1, 3840}, {1, 4736}, {1, 6784}, {1, 14208}, {1, 16512}, {1, 25600}, {1, 28672},
      {8, 1920}, {8, 3840}, {8, 4736}, {8, 6784}, {8, 14208}, {8, 16512}, {8, 25600}, {8, 28672},
      {16, 1920}, {16, 2304}, {16, 5504}, {16, 13184}, {16, 20736}, {16, 21248}, {16, 27648},
      {16, 30720}, {16, 31744}, {32, 2304}, {32, 3584}, {32, 4736}, {32, 13184}, {32, 16384},
      {32, 18816}, {100, 656}, {100, 16384}, {100, 25600}, {160, 816}, {160, 21120}, {200, 304},
      {200, 848}, {512, 336}};
  for (const auto& [rows, outputs] : more) {
    for (const int bits : {2, 3, 4, 5, 22, 46, 7}) {
      test_product(bits, TileOrder::kOutputMajor, rows, outputs);
    }
  }
  // Every width takes the kernels for one row, a few and many.
  for (const ExpectedWidth& width : kExpectedWidths) {
    for (const int rows : {1, 5, 16, 40, 130}) {
      test_product(width.bits(), TileOrder::kInputMajor, rows, 336, 1040);
    }
  }
  // The kernels for the FP16 tensor cores of Volta pass their sums on after every 4096 inputs.
  // These rows and outputs take both of them on V100.
  test_product(4, TileOrder::kOutputMajor, 40, 2640, 4048);
  test_product(4, TileOrder::kOutputMajor, 40, 2640, 8208);
  test_product(4, TileOrder::kOutputMajor, 100, 2640, 8208);
  // Enough random tiles for all windows of the format.
  for (const ExpectedWidth& width : kExpectedWidths) {
    test_product(width.bits(), TileOrder::kOutputMajor, 1, 4096, 1040);
    test_product(width.bits(), TileOrder::kOutputMajor, 8, 4096, 1040);
  }
  REQUIRE(cuda::rotation_supported(48) && cuda::rotation_supported(48, 16));
  REQUIRE(!cuda::rotation_supported(48, 32) && !cuda::rotation_supported(48, 12));
  test_rotation(48, 1);
  test_rotation(48, 0);
  test_rotation(3360, 0);
  test_rotation(4096, 0);
  test_rotation(24576, 0);
  // Wider than the shared memory of consumer GPUs: in parts.
  test_rotation(50240, 0);
  test_rotation(49152, 0);
  test_rotation(40000, 1);
  for (const int rows : {4, 70}) {
    test_rotation_kernels(48, 16, rows);
    test_rotation_kernels(1536, 512, rows);
    test_rotation_kernels(5120, 1024, rows);
    test_rotation_kernels(8192, 8192, rows);
    test_rotation_kernels(17408, 1024, rows);
  }
  // So many rows take other cells, or other stores, than a few.
  test_rotation_kernels(1536, 512, 570);
  test_rotation_kernels(2560, 512, 570);
  test_rotation_kernels(24576, 8192, 260);
  std::puts("ok");
}
