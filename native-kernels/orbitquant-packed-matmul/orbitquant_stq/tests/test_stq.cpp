// The codec against an independent decoder that follows the format description bit by bit.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "orbitquant/stq.h"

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

// Codebook-unit weights [output][input] of one tile.
void reference_tile(const std::uint8_t* bytes, int bits, double (&tile)[16][16]) {
  const int total = 256 * bits;
  std::vector<int> stream(total);
  for (int at = 0; at < total; ++at) {
    const int bit = 31 - at % 32;
    stream[at] = (bytes[4 * (at / 32) + bit / 8] >> (bit % 8)) & 1;
  }
  for (int lane = 0; lane < 32; ++lane) {
    for (int j = 0; j < 8; ++j) {
      const int slot = 8 * lane + j;
      const int read = bits == 2 ? slot | 1 : slot;
      std::uint32_t window = 0;
      for (int b = 0; b < 16; ++b) {
        window = window << 1 | std::uint32_t(stream[((read + 1) * bits - 16 + b + total) % total]);
      }
      double value;
      if (bits == 2) {
        const std::uint32_t p = window * 0x3B22BE15u;
        value = slot % 2 == 0 ? half_pair(p & 0x8ED78C13u)
                              : half_pair((p << 3 | p >> 29) & 0x8ECE8C03u);
      } else if (bits == 3) {
        value = half_pair((window & 0x7FFF) * 0x84181FB5u & 0x8FE08F80u);
      } else {
        value = half_pair((window & 0x7FFF) * 0x3FED4CEFu & 0x8FF08FF0u);
      }
      const int inputs[4] = {0, 1, 8, 9};
      tile[lane / 4 + 8 * (j / 4)][2 * (lane % 4) + inputs[j % 4]] = value;
    }
  }
}

void test_codebook_vectors() {
  // Every window: FP32 sums must equal the binary16 ones the format defines.
  for (std::uint32_t w = 0; w < 65536; ++w) {
    const std::uint32_t p = w * 0x3B22BE15u;
    REQUIRE(decode_window(format(2), w, 0) == half_pair(p & 0x8ED78C13u));
    REQUIRE(decode_window(format(2), w, 1) == half_pair((p << 3 | p >> 29) & 0x8ECE8C03u));
    if (w < 32768) {
      REQUIRE(decode_window(format(3), w, 0) == half_pair(w * 0x84181FB5u & 0x8FE08F80u));
      REQUIRE(decode_window(format(4), w, 0) == half_pair(w * 0x3FED4CEFu & 0x8FF08FF0u));
    }
  }
}

void test_slots() {
  for (int slot = 0; slot < kTileValues; ++slot) {
    REQUIRE(weight_slot(slot_output(slot), slot_input(slot)) == slot);
  }
}

void test_decode(int bits) {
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
      reference_tile(packed.data() + std::size_t(o * (inputs / 16) + i) * 32 * bits, bits, tile);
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
  std::printf("%d bits: error %.5f of the weight energy\n", bits, error / energy);
  REQUIRE(error / energy < max_nmse);
}

// decode_tile() has its own arithmetic: tiles whose windows cover the codebook must agree with
// decode_window().
void test_decode_tile(int bits) {
  const Format f = format(bits);
  std::mt19937 rng(11);
  std::vector<bool> seen(std::size_t(1) << f.window_bits);
  for (int tile = 0; tile < 8000; ++tile) {
    std::uint32_t words[32];
    for (auto& word : words) word = rng();
    std::uint8_t bytes[128];
    for (int i = 0; i < 128; ++i) bytes[i] = std::uint8_t(words[i / 4] >> (8 * (i % 4)));
    std::int16_t values[16 * 20];
    decode_tile(bytes, bits, values, 20);
    for (int slot = 0; slot < kTileValues; ++slot) {
      const std::uint32_t window = read_window(words, f, slot / f.values_per_window);
      seen[window] = true;
      REQUIRE(float(values[slot_output(slot) * 20 + slot_input(slot)]) ==
              4096.0f * decode_window(f, window, slot % f.values_per_window));
    }
  }
  REQUIRE(std::count(seen.begin(), seen.end(), false) == 0);
}

void test_encode_survives_nan() {
  std::vector<float> weight(256, 0.5f);
  weight[7] = std::nanf("");
  std::vector<std::uint8_t> packed(128);
  for (int bits = 2; bits <= 4; ++bits) {
    encode(weight.data(), 16, 16, 16, bits, TileOrder::kOutputMajor, packed.data());
  }
}

void test_validation() {
  for (const auto& [outputs, inputs, bits] : {std::tuple{16, 24, 2}, {8, 16, 2}, {16, 16, 5},
                                              {0, 16, 4}, {16, 16, 1}}) {
    bool thrown = false;
    try {
      packed_bytes(outputs, inputs, bits);
    } catch (const std::invalid_argument&) {
      thrown = true;
    }
    REQUIRE(thrown);
  }
}

}  // namespace

int main() {
  test_codebook_vectors();
  test_slots();
  test_validation();
  test_encode_survives_nan();
  const double limits[] = {0.075, 0.020, 0.0053};
  for (int bits = 2; bits <= 4; ++bits) {
    test_decode(bits);
    test_decode_tile(bits);
    test_encode(bits, limits[bits - 2]);
  }
  std::puts("ok");
}
