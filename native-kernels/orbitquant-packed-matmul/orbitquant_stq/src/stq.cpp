#include "orbitquant/stq.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>

#if defined(_MSC_VER)
#define ORBITQUANT_STQ_RESTRICT __restrict
#else
#define ORBITQUANT_STQ_RESTRICT __restrict__
#endif

namespace orbitquant::stq {
namespace {

// Weights on each side of the closing point that pick the window a tile starts and ends with.
constexpr int kClosingValues = 64;

void check(std::int64_t outputs, std::int64_t inputs, int bits) {
  if (!supported(bits)) {
    throw std::invalid_argument("STQ supports 2, 3 and 4 bits per weight");
  }
  if (outputs <= 0 || inputs <= 0 || outputs % kTile != 0 || inputs % kTile != 0) {
    throw std::invalid_argument("STQ dimensions must be positive multiples of 16");
  }
}

void run(const ParallelFor& parallel, std::int64_t count,
         const std::function<void(std::int64_t)>& body) {
  if (parallel) {
    parallel(count, body);
    return;
  }
  const auto threads =
      std::min<std::int64_t>(count, std::max(1u, std::thread::hardware_concurrency()));
  std::atomic<std::int64_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto work = [&] {
    try {
      for (std::int64_t i; (i = next.fetch_add(1)) < count;) body(i);
    } catch (...) {
      const std::lock_guard<std::mutex> lock(error_mutex);
      error = std::current_exception();
      next = count;
    }
  };
  std::vector<std::thread> pool;
  pool.reserve(std::size_t(threads));
  try {
    for (std::int64_t i = 1; i < threads; ++i) pool.emplace_back(work);
  } catch (const std::system_error&) {
    // The system allows no more threads: the ones that run share the work.
  }
  work();
  for (auto& thread : pool) thread.join();
  if (error) std::rethrow_exception(error);
}

std::int64_t tile_index(std::int64_t output, std::int64_t input, std::int64_t outputs,
                        std::int64_t inputs, TileOrder order) {
  return order == TileOrder::kOutputMajor ? output * (inputs / kTile) + input
                                          : input * (outputs / kTile) + output;
}

// The codebook in unit-variance values, one plane per value of a window, and its energies.
struct SearchTable {
  std::vector<float> planes, energy;
};

const SearchTable& search_table(int bits) {
  static const auto build = [](int width) {
    const Format f = format(width);
    const std::size_t states = std::size_t(1) << f.window_bits;
    const auto& values = codebook(width);
    const float scale = float(unit_scale(width));
    SearchTable table{std::vector<float>(states * f.values_per_window),
                      std::vector<float>(states, 0.0f)};
    for (std::size_t w = 0; w < states; ++w) {
      for (int v = 0; v < f.values_per_window; ++v) {
        const float value = values[w * f.values_per_window + v] * scale;
        table.planes[v * states + w] = -2.0f * value;
        table.energy[w] += value * value;
      }
    }
    return table;
  };
  static const SearchTable tables[] = {build(2), build(3), build(4)};
  return tables[bits - 2];
}

struct Workspace {
  std::vector<float> cost, next;
  std::vector<std::uint8_t> choices;
};

// Costs of kBlock consecutive windows: the cost of the prefix each one continues plus its distance.
template <int kValues, int kBranches, int kBlock>
inline void step_cost(const float* ORBITQUANT_STQ_RESTRICT carried,
                      const float* ORBITQUANT_STQ_RESTRICT energy,
                      const float* ORBITQUANT_STQ_RESTRICT v0,
                      const float* ORBITQUANT_STQ_RESTRICT v1, float x0, float x1,
                      float* ORBITQUANT_STQ_RESTRICT out) {
  for (int group = 0; group < kBlock / kBranches; ++group) {
    const float base = carried[group];
    for (int i = group * kBranches; i < (group + 1) * kBranches; ++i) out[i] = base + energy[i];
  }
  if (kValues == 1) {
    for (int i = 0; i < kBlock; ++i) out[i] += x0 * v0[i];
  } else {
    for (int i = 0; i < kBlock; ++i) out[i] += x0 * v0[i] + x1 * v1[i];
  }
}

// Keeps the cheaper of `best` and `candidate` and the branch it came from.
template <int kBlock>
inline void keep_best(const float* ORBITQUANT_STQ_RESTRICT candidate, std::int32_t b,
                      float* ORBITQUANT_STQ_RESTRICT best,
                      std::int32_t* ORBITQUANT_STQ_RESTRICT branch) {
  for (int i = 0; i < kBlock; ++i) {
    const bool better = candidate[i] < best[i];
    branch[i] = better ? b : branch[i];
    best[i] = better ? candidate[i] : best[i];
  }
}

// Viterbi search over `count` windows. `closing` >= 0 pins the window right before the first step
// and at the last one. Windows that share all but their oldest kFresh bits run into the same
// prefix, so each step keeps one cost per prefix.
template <int kValues, int kFresh, int kWindowBits>
void viterbi(const float* targets, const int* order, int count, const SearchTable& table,
             std::int64_t closing, Workspace& ws, std::uint32_t* path) {
  // Static, because MSVC takes no captured constant as a template argument.
  static constexpr int kStates = 1 << kWindowBits, kPrefixes = kStates >> kFresh;
  static constexpr int kBranches = 1 << kFresh, kBlock = 512;
  static_assert(kPrefixes % kBlock == 0 && kBlock % kBranches == 0);
  float* cost = ws.cost.data();
  float* next = ws.next.data();
  if (closing < 0) {
    std::fill_n(cost, kPrefixes, 0.0f);
  } else {
    std::fill_n(cost, kPrefixes, 1e9f);
    cost[closing & (kPrefixes - 1)] = 0.0f;
  }
  const float* planes = table.planes.data();
  // Costs of NaN never win below, so the open end needs a window of its own to stay in range.
  std::uint32_t window = closing < 0 ? 0u : std::uint32_t(closing);
  for (int k = 0; k < count; ++k) {
    const float* x = targets + order[k] * kValues;
    const float x0 = x[0], x1 = kValues > 1 ? x[1] : 0.0f;
    const float* const carried = cost;
    const auto block_cost = [&](int base, float* out) {
      step_cost<kValues, kBranches, kBlock>(carried + (base >> kFresh), table.energy.data() + base,
                                            planes + base, planes + (kValues - 1) * kStates + base,
                                            x0, x1, out);
    };
    alignas(64) float candidate[kBlock], best[kBlock];
    if (k + 1 == count) {
      if (closing < 0) {
        float lowest = std::numeric_limits<float>::max();
        for (int base = 0; base < kStates; base += kBlock) {
          block_cost(base, candidate);
          const float* found = std::min_element(candidate, candidate + kBlock);
          if (*found < lowest) {
            lowest = *found;
            window = std::uint32_t(base + (found - candidate));
          }
        }
      }
      break;
    }
    std::uint8_t* choices = ws.choices.data() + std::size_t(k) * kPrefixes;
    float lowest = std::numeric_limits<float>::max();
    for (int block = 0; block < kPrefixes; block += kBlock) {
      alignas(64) std::int32_t branch[kBlock] = {};
      block_cost(block, best);
      for (int b = 1; b < kBranches; ++b) {
        block_cost(b * kPrefixes + block, candidate);
        keep_best<kBlock>(candidate, b, best, branch);
      }
      for (int i = 0; i < kBlock; ++i) {
        lowest = std::min(lowest, best[i]);
        next[block + i] = best[i];
        choices[block + i] = std::uint8_t(branch[i]);
      }
    }
    for (int i = 0; i < kPrefixes; ++i) next[i] -= lowest;
    std::swap(cost, next);
  }
  path[count - 1] = window;
  for (int k = count - 2; k >= 0; --k) {
    const std::uint32_t prefix = window >> kFresh;
    const std::uint32_t oldest = ws.choices[std::size_t(k) * kPrefixes + prefix];
    window = (oldest << (kWindowBits - kFresh)) | prefix;
    path[k] = window;
  }
}

template <int kBits>
void encode_tile(const float* targets, std::uint8_t* packed) {
  constexpr Format f = format(kBits);
  constexpr int kSteps = f.steps(), kMargin = kClosingValues / f.values_per_window;
  constexpr int kPrefixes = 1 << (f.window_bits - f.fresh_bits());
  thread_local Workspace ws;
  ws.cost.resize(kPrefixes);
  ws.next.resize(kPrefixes);
  ws.choices.resize(std::size_t(kSteps) * kPrefixes);
  const SearchTable& table = search_table(kBits);
  int order[kSteps];
  std::uint32_t path[kSteps];
  for (int i = 0; i < 2 * kMargin; ++i) order[i] = (kSteps - kMargin + i) % kSteps;
  viterbi<f.values_per_window, f.fresh_bits(), f.window_bits>(targets, order, 2 * kMargin, table,
                                                             -1, ws, path);
  const std::int64_t closing = path[kMargin - 1];
  for (int i = 0; i < kSteps; ++i) order[i] = i;
  viterbi<f.values_per_window, f.fresh_bits(), f.window_bits>(targets, order, kSteps, table,
                                                             closing, ws, path);
  std::uint32_t words[f.tile_words()] = {};
  for (int t = 0; t < kSteps; ++t) {
    for (int b = 0; b < f.fresh_bits(); ++b) {
      const int at = t * f.fresh_bits() + b;
      const std::uint32_t bit = (path[t] >> (f.fresh_bits() - 1 - b)) & 1u;
      words[at / 32] |= bit << (31 - at % 32);
    }
  }
  for (int i = 0; i < f.tile_words(); ++i) {
    for (int b = 0; b < 4; ++b) packed[4 * i + b] = std::uint8_t(words[i] >> (8 * b));
  }
}

// decode_window() of a whole tile in 16-bit integers, which compilers turn into vector code.

// half_units() for the exponents the codebook masks leave, 0 to 3.
inline std::int16_t half_units16(std::uint16_t half) {
  const std::int16_t units = std::int16_t(half & 0x0FFF);
  const std::int16_t twice = units > 2048 ? std::int16_t(units - 2048) : std::int16_t(0);
  const std::int16_t fourfold = units > 3072 ? std::int16_t(units - 3072) : std::int16_t(0);
  const std::int16_t magnitude = std::int16_t(units + twice + fourfold + fourfold);
  return (half & 0x8000) != 0 ? std::int16_t(-magnitude) : magnitude;
}

// Rounds a sum of two half_units16() to the 11 significant bits of binary16, ties to even.
inline std::int16_t round_units16(std::int16_t sum) {
  const std::int16_t m = sum < 0 ? std::int16_t(-sum) : sum;
  const std::int16_t by2 = std::int16_t((m + ((m >> 1) & 1)) & ~1);
  const std::int16_t by4 = std::int16_t((m + 1 + ((m >> 2) & 1)) & ~3);
  const std::int16_t by8 = std::int16_t((m + 3 + ((m >> 3) & 1)) & ~7);
  const std::int16_t small = m < 2048 ? m : by2, large = m < 8192 ? by4 : by8;
  const std::int16_t rounded = m < 4096 ? small : large;
  return sum < 0 ? std::int16_t(-rounded) : rounded;
}

template <int kBits>
void decode_tile_units(const std::uint8_t* packed, std::int16_t* out, std::int64_t stride) {
  constexpr Format f = format(kBits);
  constexpr Codebook c = codebook_constants(kBits);
  constexpr int kValues = f.values_per_window, kFresh = f.fresh_bits();
  constexpr int kLane = 8 / kValues;  // windows in eight slots of the stream
  std::uint32_t words[f.tile_words() + 1];
  for (int i = 0; i < f.tile_words(); ++i) {
    words[i + 1] = std::uint32_t(packed[4 * i]) | std::uint32_t(packed[4 * i + 1]) << 8 |
                   std::uint32_t(packed[4 * i + 2]) << 16 |
                   std::uint32_t(packed[4 * i + 3]) << 24;
  }
  words[0] = words[f.tile_words()];  // the stream is circular

  // Windows in the order of the weights they decode to.
  alignas(64) std::uint16_t windows[f.steps()];
  for (int lane = 0; lane < kTileValues / 8; ++lane) {
    // The last bit of the lane is bit `end` of word `last`, counted from the most significant one.
    const int last = ((lane + 1) * 8 * kBits - 1) / 32, end = ((lane + 1) * 8 * kBits - 1) % 32;
    const std::uint64_t bits =
        ((std::uint64_t(words[last]) << 32) | words[last + 1]) >> (31 - end);
    std::uint16_t* row = windows + (lane / 4) * (kTile / kValues) + (lane % 4) * 2 / kValues;
    for (int i = 0; i < kLane; ++i) {
      const int slot = i * kValues;
      row[(slot / 4) * 8 * (kTile / kValues) + ((slot >> 1) & 1) * 8 / kValues + (slot & 1)] =
          std::uint16_t((bits >> (kFresh * (kLane - 1 - i))) & ((1u << f.window_bits) - 1u));
    }
  }

  alignas(64) std::int16_t units[kTileValues];
  constexpr std::uint16_t kMultiplierLow = c.multiplier & 0xFFFF;
  constexpr std::uint16_t kMultiplierHigh = c.multiplier >> 16;
  for (int i = 0; i < f.steps(); ++i) {
    const std::uint32_t product = std::uint32_t(windows[i]) * kMultiplierLow;
    const std::uint16_t low = std::uint16_t(product);
    const std::uint16_t high =
        std::uint16_t((product >> 16) + std::uint32_t(windows[i]) * kMultiplierHigh);
    const std::int16_t first =
        std::int16_t(half_units16(low & std::uint16_t(c.masks[0])) +
                     half_units16(high & std::uint16_t(c.masks[0] >> 16)));
    if constexpr (kValues == 1) {
      units[i] = first;  // The masks leave multiples of 16, which binary16 holds exactly.
    } else {
      const std::uint16_t rotated_low = std::uint16_t(low << 3 | high >> 13);
      const std::uint16_t rotated_high = std::uint16_t(high << 3 | low >> 13);
      units[2 * i] = round_units16(first);
      units[2 * i + 1] = round_units16(
          std::int16_t(half_units16(rotated_low & std::uint16_t(c.masks[1])) +
                       half_units16(rotated_high & std::uint16_t(c.masks[1] >> 16))));
    }
  }
  for (int row = 0; row < kTile; ++row) {
    std::memcpy(out + row * stride, units + row * kTile, kTile * sizeof(std::int16_t));
  }
}

}  // namespace

std::size_t packed_bytes(std::int64_t outputs, std::int64_t inputs, int bits) {
  check(outputs, inputs, bits);
  return std::size_t(outputs) * std::size_t(inputs) * std::size_t(bits) / 8;
}

double unit_scale(int bits) {
  check(kTile, kTile, bits);
  constexpr double kScales[] = {1.0325839, 0.867, 0.8897471};
  return kScales[bits - 2];
}

float int8_factor(int bits) {
  check(kTile, kTile, bits);
  return bits == 2 ? 46.545f : 32.0f;
}

double int8_scale(int bits) { return unit_scale(bits) / double(int8_factor(bits)); }

const std::vector<float>& codebook(int bits) {
  check(kTile, kTile, bits);
  static const auto build = [](int width) {
    const Format f = format(width);
    std::vector<float> values((std::size_t(1) << f.window_bits) * f.values_per_window);
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = decode_window(f, std::uint32_t(i / f.values_per_window),
                                int(i % f.values_per_window));
    }
    return values;
  };
  static const std::vector<float> books[] = {build(2), build(3), build(4)};
  return books[bits - 2];
}

void encode(const float* weight, std::int64_t stride, std::int64_t outputs, std::int64_t inputs,
            int bits, TileOrder order, std::uint8_t* packed, const ParallelFor& parallel) {
  check(outputs, inputs, bits);
  const std::int64_t columns = inputs / kTile;
  run(parallel, outputs / kTile * columns, [&](std::int64_t tile) {
    const std::int64_t output = tile / columns, input = tile % columns;
    float targets[kTileValues];
    for (int slot = 0; slot < kTileValues; ++slot) {
      targets[slot] = weight[(output * kTile + slot_output(slot)) * stride + input * kTile +
                             slot_input(slot)];
    }
    std::uint8_t* target = packed + tile_index(output, input, outputs, inputs, order) *
                                        format(bits).tile_bytes();
    if (bits == 2) encode_tile<2>(targets, target);
    if (bits == 3) encode_tile<3>(targets, target);
    if (bits == 4) encode_tile<4>(targets, target);
  });
}

void decode_tile(const std::uint8_t* tile, int bits, std::int16_t* values, std::int64_t stride) {
  if (bits == 2) decode_tile_units<2>(tile, values, stride);
  if (bits == 3) decode_tile_units<3>(tile, values, stride);
  if (bits == 4) decode_tile_units<4>(tile, values, stride);
}

void decode(const std::uint8_t* packed, std::int64_t outputs, std::int64_t inputs, int bits,
            TileOrder order, float* weight, std::int64_t stride, const ParallelFor& parallel) {
  check(outputs, inputs, bits);
  const float scale = float(unit_scale(bits));
  const std::int64_t tile_bytes = format(bits).tile_bytes();
  run(parallel, outputs / kTile, [&](std::int64_t output) {
    // A block of columns goes through a local buffer: with 4096 columns the 16 rows of a tile
    // compete for the same cache lines.
    constexpr int kBlock = 256;
    alignas(64) std::int16_t values[kTile * kBlock];
    for (std::int64_t first = 0; first < inputs; first += kBlock) {
      const std::int64_t width = std::min<std::int64_t>(kBlock, inputs - first);
      for (std::int64_t i = 0; i < width; i += kTile) {
        decode_tile(packed + tile_index(output, (first + i) / kTile, outputs, inputs, order) *
                                 tile_bytes,
                    bits, values + i, kBlock);
      }
      for (int row = 0; row < kTile; ++row) {
        const std::int16_t* ORBITQUANT_STQ_RESTRICT from = values + row * kBlock;
        float* ORBITQUANT_STQ_RESTRICT to = weight + (output * kTile + row) * stride + first;
        for (std::int64_t i = 0; i < width; ++i) to[i] = float(from[i]) * (1.0f / 4096.0f) * scale;
      }
    }
  });
}

void reorder(const std::uint8_t* source, std::int64_t outputs, std::int64_t inputs, int bits,
             TileOrder source_order, std::uint8_t* target) {
  check(outputs, inputs, bits);
  const TileOrder target_order = source_order == TileOrder::kOutputMajor
                                     ? TileOrder::kInputMajor
                                     : TileOrder::kOutputMajor;
  const std::size_t bytes = std::size_t(format(bits).tile_bytes());
  for (std::int64_t output = 0; output < outputs / kTile; ++output) {
    for (std::int64_t input = 0; input < inputs / kTile; ++input) {
      std::memcpy(target + tile_index(output, input, outputs, inputs, target_order) * bytes,
                  source + tile_index(output, input, outputs, inputs, source_order) * bytes, bytes);
    }
  }
}

}  // namespace orbitquant::stq
