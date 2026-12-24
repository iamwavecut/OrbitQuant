# orbitquant_stq

C++17 codec of STQ (Sushi Trellis Quant) weight tiles at 2, 3 and 4 bits. OrbitQuant uses it in
its native CPU package. Other engines can link it to read OrbitQuant weights or to write STQ
tiles of their own. The library has no dependency on PyTorch.

| Header | Contents |
| --- | --- |
| `orbitquant/stq_format.h` | Format constants and the decoder of one trellis window, for host and CUDA code |
| `orbitquant/stq.h` | CPU encoder, decoder and tile reordering (`orbitquant::stq`) |
| `orbitquant/stq_cuda.h` | CUDA encoder and decoders to INT8 and FP32 (`orbitquant::stq_cuda`) |
| `orbitquant/stq_kernels.cuh` | The CUDA kernels, self-contained for run-time compilation with NVRTC |

## Add to a CMake project

Copy this directory into your source tree:

```cmake
add_subdirectory(third_party/orbitquant_stq EXCLUDE_FROM_ALL)
target_link_libraries(app PRIVATE orbitquant::stq)
```

Or fetch it from the OrbitQuant repository at a pinned commit:

```cmake
include(FetchContent)
set(ORBITQUANT_STQ_CUDA ON)  # adds orbitquant::stq_cuda
FetchContent_Declare(orbitquant_stq
  GIT_REPOSITORY https://github.com/iamwavecut/OrbitQuant.git
  GIT_TAG <commit>
  SOURCE_SUBDIR native-kernels/orbitquant-packed-matmul/orbitquant_stq)
FetchContent_MakeAvailable(orbitquant_stq)
```

Or install it and use `find_package(orbitquant_stq 1.0 REQUIRED)`:

```bash
cmake -S . -B build -DORBITQUANT_STQ_CUDA=ON
cmake --build build
ctest --test-dir build
cmake --install build --prefix /usr/local
```

## Format

A 16x16 tile is a circular stream of `256 * bits` bits in little-endian 32-bit words, each read
from its most significant bit. Step `t` reads the 16-bit window that ends after bit
`(t + 1) * fresh_bits`. At 2 bits a window decodes to two weights (codebook PAIR1). At 3 and 4 bits
it decodes to one (codebook SPEC1, 15 bits of the window). The codebooks and the order of the
weights in a tile are those of [sushi](https://github.com/beamivalice/sushi).

`TileOrder` is the order of the tiles of a matrix:

- `kOutputMajor`, `[out / 16][in / 16]`: OrbitQuant packages.
- `kInputMajor`, `[in / 16][out / 16]`: sushi and NInfer.

`reorder` converts one into the other without decoding.

`encode` takes weights of unit variance and `decode` returns them. The caller applies its own
rotation and scales:

- OrbitQuant: `weight[o][i] = row_norms[o] / sqrt(in) * decode(...)[o][i]` in the basis of the
  package's RPBH rotation.
- sushi and NInfer: divide by `unit_scale(bits)` for codebook units. Their input and output sign
  vectors and 128-point Hadamard transforms are outside this library.
