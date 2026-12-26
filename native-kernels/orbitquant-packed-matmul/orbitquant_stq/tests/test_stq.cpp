// The codec against an independent decoder that follows the format description bit by bit.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "orbitquant/rpbh.h"
#include "orbitquant/stq.h"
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

double half_to_double(unsigned h) {
  const int exponent = int((h >> 10) & 31), mantissa = int(h & 1023);
  const double magnitude = exponent == 0 ? std::ldexp(mantissa, -24)
                                         : std::ldexp(mantissa + 1024, exponent - 25);
  return (h & 0x8000) != 0 ? -magnitude : magnitude;
}

// Nearest binary16 value, ties to even.
double round_to_half(double value) {
  if (value == 0.0) return 0.0;
  const int exponent = std::max(std::ilogb(value), -14);
  return std::ldexp(std::nearbyint(std::ldexp(value, 10 - exponent)), exponent - 10);
}

double half_pair(std::uint32_t p) {
  return round_to_half(half_to_double(p & 0xFFFF) + half_to_double(p >> 16)) * 4096.0;
}

// The weight of a window in codebook units.
double reference_weight(const ExpectedWidth& width, std::uint32_t window, int index) {
  if (width.values == 1) return half_pair((window & 0x7FFF) * width.multiplier & width.first);
  const std::uint32_t p = window * width.multiplier;
  return index == 0 ? half_pair(p & width.first)
                    : half_pair((p << width.turn | p >> (32 - width.turn)) & width.second);
}

// Codebook-unit weights [output][input] of one tile.
void reference_tile(const std::uint8_t* bytes, const ExpectedWidth& width, double (&tile)[16][16]) {
  const int total = 16 * width.rate;
  std::vector<int> stream(total);
  for (int at = 0; at < total; ++at) {
    const int bit = 31 - at % 32;
    stream[at] = (bytes[4 * (at / 32) + bit / 8] >> (bit % 8)) & 1;
  }
  for (int lane = 0; lane < 32; ++lane) {
    for (int j = 0; j < 8; ++j) {
      const int slot = 8 * lane + j;
      const int end = ((width.values == 2 ? slot | 1 : slot) + 1) * width.rate / 16;
      std::uint32_t window = 0;
      for (int b = 0; b < 16; ++b) {
        window = window << 1 | std::uint32_t(stream[(end - 16 + b + total) % total]);
      }
      const int inputs[4] = {0, 1, 8, 9};
      tile[lane / 4 + 8 * (j / 4)][2 * (lane % 4) + inputs[j % 4]] =
          reference_weight(width, window, width.values == 2 ? slot % 2 : 0);
    }
  }
}

void test_codebook_vectors() {
  // Every window: FP32 sums must equal the binary16 ones the format defines.
  for (const ExpectedWidth& width : kExpectedWidths) {
    const Format f = format(width.bits());
    const Codebook c = codebook_constants(width.bits());
    REQUIRE(f.values_per_window == width.values);
    for (std::uint32_t w = 0; w < 1u << f.window_bits; ++w) {
      for (int index = 0; index < width.values; ++index) {
        const float value = decode_window(c, w, index);
        REQUIRE(value == reference_weight(width, w, index));
        REQUIRE(std::fabs(std::round(value * int8_factor(width.bits()))) <= 127.0f);
      }
    }
    // The factor of a code is a binary16 number in the CUDA code.
    REQUIRE(int8_factor(width.bits()) == 46.545f ||
            std::fmod(int8_factor(width.bits()) * 32.0f, 1.0f) == 0.0f);
  }
}

void test_slots() {
  for (int slot = 0; slot < kTileValues; ++slot) {
    REQUIRE(weight_slot(slot_output(slot), slot_input(slot)) == slot);
  }
}

void test_decode(const ExpectedWidth& width) {
  const int bits = width.bits();
  const int outputs = 48, inputs = 80;
  std::mt19937 rng(7);
  std::vector<std::uint8_t> packed(packed_bytes(outputs, inputs, bits)), other(packed.size());
  for (auto& byte : packed) byte = std::uint8_t(rng());
  std::vector<float> major(outputs * inputs), minor(outputs * inputs);
  decode(packed.data(), outputs, inputs, bits, TileOrder::kOutputMajor, major.data(), inputs);
  reorder(packed.data(), outputs, inputs, bits, TileOrder::kOutputMajor, other.data());
  decode(other.data(), outputs, inputs, bits, TileOrder::kInputMajor, minor.data(), inputs);
  REQUIRE(major == minor);
  std::vector<std::uint8_t> back(packed.size());
  reorder(other.data(), outputs, inputs, bits, TileOrder::kInputMajor, back.data());
  REQUIRE(back == packed);
  for (int o = 0; o < outputs / 16; ++o) {
    for (int i = 0; i < inputs / 16; ++i) {
      double tile[16][16];
      const std::size_t bytes = packed.size() / std::size_t(outputs / 16 * (inputs / 16));
      reference_tile(packed.data() + std::size_t(o * (inputs / 16) + i) * bytes, width, tile);
      for (int r = 0; r < 256; ++r) {
        const float expected = float(tile[r / 16][r % 16]) * float(unit_scale(bits));
        REQUIRE(major[(16 * o + r / 16) * inputs + 16 * i + r % 16] == expected);
      }
    }
  }
}

void test_encode(int bits, double max_nmse) {
  const int outputs = 32, inputs = 64, stride = inputs + 5;
  std::mt19937 rng(3);
  std::normal_distribution<float> normal;
  std::vector<float> weight(outputs * stride), decoded(outputs * inputs);
  for (auto& w : weight) w = normal(rng);
  std::vector<std::uint8_t> major(packed_bytes(outputs, inputs, bits)), minor(major.size()),
      serial(major.size()), reordered(major.size());
  encode(weight.data(), stride, outputs, inputs, bits, TileOrder::kOutputMajor, major.data());
  encode(weight.data(), stride, outputs, inputs, bits, TileOrder::kInputMajor, minor.data());
  encode(weight.data(), stride, outputs, inputs, bits, TileOrder::kOutputMajor, serial.data(),
         [](std::int64_t count, const std::function<void(std::int64_t)>& body) {
           for (std::int64_t i = 0; i < count; ++i) body(i);
         });
  REQUIRE(major == serial);
  reorder(major.data(), outputs, inputs, bits, TileOrder::kOutputMajor, reordered.data());
  REQUIRE(reordered == minor);
  decode(major.data(), outputs, inputs, bits, TileOrder::kOutputMajor, decoded.data(), inputs);
  double error = 0, energy = 0;
  for (int o = 0; o < outputs; ++o) {
    for (int i = 0; i < inputs; ++i) {
      const double w = weight[o * stride + i], d = w - decoded[o * inputs + i];
      error += d * d;
      energy += w * w;
    }
  }
  std::printf("%g bits: error %.5f of the weight energy\n", format(bits).rate() / 16.0,
              error / energy);
  REQUIRE(error / energy < max_nmse);
}

// decode_tile() has its own arithmetic: tiles whose windows cover the codebook must agree with
// decode_window().
void test_decode_tile(int bits) {
  const Format f = format(bits);
  const Codebook c = codebook_constants(bits);
  std::mt19937 rng(11);
  std::vector<bool> seen(std::size_t(1) << f.window_bits);
  for (int tile = 0; tile < 8000; ++tile) {
    std::uint32_t words[64];
    for (auto& word : words) word = rng();
    std::uint8_t bytes[256];
    for (int i = 0; i < 256; ++i) bytes[i] = std::uint8_t(words[i / 4] >> (8 * (i % 4)));
    std::int16_t values[16 * 20];
    decode_tile(bytes, bits, values, 20);
    for (int slot = 0; slot < kTileValues; ++slot) {
      const std::uint32_t window = read_window(words, f, slot / f.values_per_window);
      seen[window] = true;
      REQUIRE(float(values[slot_output(slot) * 20 + slot_input(slot)]) ==
              4096.0f * decode_window(c, window, slot % f.values_per_window));
    }
  }
  REQUIRE(std::count(seen.begin(), seen.end(), false) == 0);
}

void test_encode_survives_nan() {
  std::vector<float> weight(256, 0.5f);
  weight[7] = std::nanf("");
  std::vector<std::uint8_t> packed(256);
  for (const ExpectedWidth& width : kExpectedWidths) {
    encode(weight.data(), 16, 16, 16, width.bits(), TileOrder::kOutputMajor, packed.data());
  }
}

void test_validation() {
  for (const auto& [outputs, inputs, bits] : {std::tuple{16, 24, 2}, {8, 16, 2}, {16, 16, 9},
                                              {0, 16, 4}, {16, 16, 0}, {16, 16, 14},
                                              {16, 16, 25}, {16, 16, 130}}) {
    bool thrown = false;
    try {
      packed_bytes(outputs, inputs, bits);
    } catch (const std::invalid_argument&) {
      thrown = true;
    }
    REQUIRE(thrown);
  }
  for (const int bits : {-1, 0, 9, 14, 25, 130}) {
    const std::uint8_t tile[512] = {};
    std::int16_t values[kTileValues];
    bool thrown = false;
    try {
      decode_tile(tile, bits, values, kTile);
    } catch (const std::invalid_argument&) {
      thrown = true;
    }
    REQUIRE(thrown);
  }
  for (const ExpectedWidth& width : kExpectedWidths) {
    REQUIRE(width_of_rate(width.rate) == width.bits());
    REQUIRE(format(width.bits()).bits == width.bits() && format(width.rate).bits == width.bits());
    REQUIRE(packed_bytes(16, 16, width.rate) == std::size_t(2 * width.rate));
    REQUIRE(unit_scale(width.rate) == unit_scale(width.bits()));
  }
  REQUIRE(packed_bytes(16, 32, 28) == 112);
}

std::uint64_t hash(const Rpbh& rotation) {
  std::uint64_t value = 0xcbf29ce484222325;
  const auto add = [&](std::uint32_t byte) { value = (value ^ byte) * 0x100000001b3; };
  for (const std::int32_t at : rotation.permutation) {
    for (int shift = 0; shift < 32; shift += 8) add(std::uint32_t(at) >> shift & 255);
  }
  for (const std::int8_t sign : rotation.signs) add(std::uint8_t(sign));
  return value;
}

void test_rotation_tables() {
  // FNV-1a of the INT32 permutation and the INT8 signs that orbitquant.rotations makes.
  const struct {
    std::int64_t dim;
    std::uint64_t seed;
    std::int64_t block;
    std::uint64_t hash;
  } cases[] = {
      {1, 0, 1, 0xe4bb64d9252a59fe},
      {16, 0, 16, 0x92a42888974a1561},
      {4096, 0, 4096, 0x509afec8cf12c9a1},
      {3360, kPreRotationSeedOffset, 32, 0x6feaa5daabfd146d},
      {12288, (std::uint64_t(1) << 32) + 5, 4096, 0x770d4d5580f44d73},
  };
  for (const auto& c : cases) {
    const Rpbh rotation = make_rpbh(c.dim, c.seed);
    REQUIRE(rotation.block == c.block);
    REQUIRE(hash(rotation) == c.hash);
  }
  REQUIRE(make_rpbh(48, 1, 4).block == 4);
  for (const std::int64_t block : {3, 32, -16}) {
    bool refused = false;
    try {
      make_rpbh(48, 1, block);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    REQUIRE(refused);
  }
}

void test_rotation() {
  const Rpbh rotation = make_rpbh(48, 7);
  const int dim = 48, rows = 3, block = int(rotation.block);
  std::mt19937 rng(1);
  std::normal_distribution<float> normal;
  std::vector<float> x(rows * dim), out(x.size());
  for (auto& value : x) value = normal(rng);
  rotate(x.data(), rows, rotation, out.data());
  for (int row = 0; row < rows; ++row) {
    for (int i = 0; i < dim; ++i) {
      double expected = 0.0;
      for (int j = 0; j < block; ++j) {
        int ones = 0;
        for (int both = i % block & j; both != 0; both >>= 1) ones += both & 1;
        const int at = i / block * block + j;
        const double value = double(rotation.signs[at]) * x[row * dim + rotation.permutation[at]];
        expected += ones % 2 == 0 ? value : -value;
      }
      REQUIRE(std::fabs(out[row * dim + i] - expected / std::sqrt(block)) < 1e-5);
    }
  }
  rotate(x.data(), rows, rotation, x.data());
  REQUIRE(x == out);
}

}  // namespace

int main() {
  test_codebook_vectors();
  test_slots();
  test_validation();
  test_encode_survives_nan();
  test_rotation_tables();
  test_rotation();
  for (const ExpectedWidth& width : kExpectedWidths) {
    test_decode(width);
    test_decode_tile(width.bits());
    test_encode(width.bits(), 1.12 * width.error);
  }
  std::puts("ok");
}
