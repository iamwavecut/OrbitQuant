#include "orbitquant/stq_product.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "orbitquant/stq.h"
#include "orbitquant/stq_product.cuh"

namespace orbitquant::stq::cuda {
namespace {

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("STQ CUDA product: ") + cudaGetErrorString(status));
  }
}

unsigned blocks(std::int64_t items, std::int64_t per_block) {
  return unsigned((items + per_block - 1) / per_block);
}

int device_attribute(cudaDeviceAttr attribute) {
  int device = 0, value = 0;
  check(cudaGetDevice(&device));
  check(cudaDeviceGetAttribute(&value, attribute, device));
  return value;
}

// The compute capability of the code that runs on the current device, times 10. A newer GPU also
// runs code for an older one, which has empty bodies in place of newer instructions.
int code_version() {
  cudaFuncAttributes attributes;
  check(cudaFuncGetAttributes(&attributes, tiles_kernel<4, 1, FewRows>));
  return attributes.ptxVersion;
}

// The shape of a block: rows / 8 and bands of 16 outputs, of staged_product_kernel or tiles_kernel.
struct Shape {
  int octets, bands;
  bool staged = false;
};

// What a block takes time for. tiles_kernel decodes the tiles of each band, multiplies them by each
// octet and loads each octet. A block of staged_product_kernel with 128 or 256 rows costs less when
// its multiprocessor has several at a time: the costs are those of one round, of two rounds (only
// for 128 rows), and of each of more.
struct Costs {
  int decode, multiply, load, staged_128[3], staged_256[2];
};
// Fitted to the times of RTX 3090, 4060 Ti and 4090, and to those of RTX 5090 and PRO 6000.
constexpr Costs kCosts = {10, 3, 4, {432, 621, 270}, {559, 430}};
constexpr Costs kBlackwellCosts = {12, 2, 12, {436, 610, 340}, {612, 594}};

// How long the busiest multiprocessor works if each one takes a block at a time.
std::int64_t cost(Shape shape, std::int64_t blocks, std::int64_t processors, const Costs& c) {
  const std::int64_t rounds = (blocks + processors - 1) / processors;
  if (!shape.staged) {
    return rounds * (shape.bands * (c.decode + c.multiply * shape.octets) + c.load * shape.octets);
  }
  if (shape.octets == 32) return rounds == 1 ? c.staged_256[0] : rounds * c.staged_256[1];
  return rounds <= 2 ? c.staged_128[rounds - 1] : rounds * c.staged_128[2];
}

template <int kBits>
struct Launcher {
  const void* x;
  Tiles tiles;
  Epilogue epilogue;
  cudaStream_t stream;
  int version = code_version();
  std::int64_t processors = device_attribute(cudaDevAttrMultiProcessorCount);
  // The GPU itself: it may run code for an older one.
  bool blackwell = device_attribute(cudaDevAttrComputeCapabilityMajor) >= 10;

  std::int64_t grid(Shape shape, std::int64_t rows) const {
    return std::int64_t(blocks(rows, shape.octets * kOctet)) * blocks(tiles.bands, shape.bands);
  }

  Shape cheapest(const Shape* shapes, int count, std::int64_t rows) const {
    const Costs& costs = blackwell ? kBlackwellCosts : kCosts;
    return *std::min_element(shapes, shapes + count, [&](Shape a, Shape b) {
      return cost(a, grid(a, rows), processors, costs) < cost(b, grid(b, rows), processors, costs);
    });
  }

  template <class Inputs, int kBands = 1>
  void run(std::int64_t first, std::int64_t rows, int band_warps, int warps) const {
    constexpr std::int64_t kMostRows = 65535 * Inputs::kRows;  // the limit of a grid in y
    for (const std::int64_t end = first + rows; first < end; first += kMostRows) {
      const dim3 blocks_of(blocks(tiles.bands, band_warps * kBands),
                           blocks(std::min(end - first, kMostRows), Inputs::kRows));
      tiles_kernel<kBits, kBands, Inputs><<<blocks_of, unsigned(warps * 32), 0, stream>>>(
          x, tiles, int(first), band_warps, epilogue);
    }
  }

  // One row, or up to 8 rows on tensor cores, straight from the codes.
  template <class Inputs>
  void run_few(std::int64_t rows, int max_bands) const {
    static constexpr Shape kShapes[] = {{1, 1}, {1, 2}};
    const Shape shape = cheapest(kShapes, max_bands, rows);
    // Many small blocks fill the multiprocessors evenly, few ones only with more warps.
    const int warps = grid(shape, rows) <= processors * (shape.bands == 1 ? 3 : 5) ? 16 : 8;
    if (shape.bands == 1) {
      run<Inputs, 1>(0, rows, 1, warps);
    } else {
      run<Inputs, 2>(0, rows, 1, warps);
    }
  }

  template <int kRowWarps>
  void run_staged(int first, std::int64_t rows) const {
    const dim3 blocks_of(blocks(rows, kRowWarps * 64), blocks(tiles.bands, 4));
    staged_product_kernel<kBits, kRowWarps><<<blocks_of, kRowWarps * 64u, 0, stream>>>(
        static_cast<const uint4*>(x), tiles, first, epilogue);
  }

  // Rows of the blocks of interleave_kernel, on tensor cores.
  void run_octets(int first, std::int64_t rows) const {
    static constexpr Shape kShapes[] = {
        {2, 1}, {2, 2}, {4, 1}, {4, 2}, {8, 2}, {8, 4}, {16, 4},
        {16, 4, true}, {32, 4, true}};  // these two need compute capability 8.0
    const Shape shape = cheapest(kShapes, version >= 80 ? 9 : 7, rows);
    if (shape.staged) {
      return shape.octets == 16 ? run_staged<2>(first, rows) : run_staged<4>(first, rows);
    }
    const int warps = shape.bands == 1 && grid(shape, rows) > processors ? 8 : 16;
    if (shape.octets == 2) {
      run<Octets<2>>(first, rows, shape.bands, warps);
    } else if (shape.octets == 4) {
      run<Octets<4>>(first, rows, shape.bands, warps);
    } else if (shape.octets == 8) {
      run<Octets<8>>(first, rows, shape.bands, 16);
    } else {
      run<Octets<16>>(first, rows, shape.bands, 8);
    }
  }

  // The same without tensor cores.
  void run_dots(std::int64_t rows) const {
    const bool few = rows <= kOctet;
    const int warps = grid(Shape{few ? 1 : 4, 1}, rows) <= 2 * processors ? 8 : 4;
    if (few) {
      run<DotOctets<1>>(0, rows, 1, warps);
    } else {
      run<DotOctets<4>>(0, rows, 1, warps);
    }
  }
};

template <int kBits>
void launch(const Product& p, void* workspace, cudaStream_t stream) {
  constexpr std::int64_t kWords = format(kBits).tile_words();
  const std::int64_t bands = p.outputs / kTile, columns = p.inputs / kTile;
  const bool major = p.order == TileOrder::kOutputMajor;
  const Tiles tiles{reinterpret_cast<const std::uint32_t*>(p.packed),
                    major ? columns * kWords : kWords, major ? kWords : bands * kWords, int(bands),
                    int(columns)};
  const Epilogue epilogue{p.out,   p.x_scales,  p.output_scales, p.bias, p.type, p.output_scales_type,
                          p.scale, int(p.rows), int(p.outputs)};
  Launcher<kBits> launcher{p.x, tiles, epilogue, stream};
  if (p.rows == 1) return launcher.template run_few<OneRow>(1, 2);
  if (launcher.version >= 75 && p.rows <= kOctet) {
    // Two bands are slower on Blackwell.
    return launcher.template run_few<FewRows>(p.rows, launcher.blackwell ? 1 : 2);
  }

  const int groups = int(blocks(columns, kGroupTiles));
  interleave_kernel<<<blocks(p.rows, kOctet) * unsigned(groups), 128, 0, stream>>>(
      reinterpret_cast<const std::uint8_t*>(p.x), static_cast<std::uint32_t*>(workspace),
      int(p.rows), int(p.inputs), groups);
  launcher.x = workspace;
  if (launcher.version < 75) return launcher.run_dots(p.rows);
  // Whole blocks of the largest shape first, then the rest.
  const std::int64_t whole = p.rows / 256 * 256;
  if (whole > 0) launcher.run_octets(0, whole);
  if (whole < p.rows) launcher.run_octets(int(whole), p.rows - whole);
}

}  // namespace

std::size_t product_workspace_bytes(std::int64_t rows, std::int64_t inputs) {
  if (rows <= kRowsWithoutWorkspace) return 0;
  return std::size_t(blocks(rows, kOctet)) * blocks(inputs, kGroupTiles * kTile) *
         (kOctet * kGroupTiles * kTile);
}

void multiply(const Product& p, void* workspace, cudaStream_t stream) {
  packed_bytes(p.outputs, p.inputs, p.bits);  // validates
  if (p.rows <= 0) return;
  // Not every GPU uses it for a few rows: a missing one must not depend on the GPU.
  if (p.rows > kRowsWithoutWorkspace && workspace == nullptr) {
    throw std::invalid_argument("more than one row needs a workspace");
  }
  if (p.bits == 2) {
    launch<2>(p, workspace, stream);
  } else if (p.bits == 3) {
    launch<3>(p, workspace, stream);
  } else {
    launch<4>(p, workspace, stream);
  }
  check(cudaGetLastError());
}

}  // namespace orbitquant::stq::cuda
