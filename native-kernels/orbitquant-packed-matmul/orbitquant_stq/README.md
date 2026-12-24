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

License: Apache-2.0, see `LICENSE`. `NOTICE` has the license of the format constants.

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

The codebooks, the bit order and the order of the weights in a tile are those of
[sushi](https://github.com/beamivalice/sushi).

| Weight width | 2 bits | 3 bits | 4 bits |
| --- | --- | --- | --- |
| Row of sushi's codebook tables | `pair1-w16-v1`, n = 32 | `spec1-w15`, n = 48 | `spec1-w15`, n = 64 |
| Weights per window | 2 | 1 | 1 |
| Fresh bits per window | 4 | 3 | 4 |
| Window bits in the hash | 16 | 15 | 15 |
| Multiplier | `0x3B22BE15` | `0x84181FB5` | `0x3FED4CEF` |
| Masks | `0x8ED78C13`, `0x8ECE8C03` | `0x8FE08F80` | `0x8FF08FF0` |
| `unit_scale` | 1.0325839 | 0.867 | 0.8897471 |
| `int8_factor` | 46.545 | 32 | 32 |

1. A 16x16 tile is a circular stream of `256 * bits` bits in little-endian 32-bit words. Each word
   is read from its most significant bit.
2. Step `t` reads the 16 bits that end after bit `(t + 1) * fresh_bits` and keeps the low
   `window bits`.
3. `hash = window * multiplier`, modulo 2^32.
4. The weight is `4096 * (a + b)`. `a` and `b` are the binary16 numbers in the two halves of
   `hash & mask`. The sum is rounded to binary16, to nearest and ties to even.
5. At 2 bits, step `t` decodes slots `2 * t` and `2 * t + 1` of the tile. The second one takes the
   hash rotated left by three bits and the second mask. At 3 and 4 bits, step `t` decodes slot `t`.
6. Slot `s` is the weight of output `s / 32 + 8 * (s % 8 / 4)` and input
   `2 * (s / 8 % 4) + s % 2 + 8 * (s / 2 % 2)`, in integer arithmetic.

The tile whose byte `k` is `(37 * k + 11) % 256` decodes to:

| Weight width | Output 0, inputs 0 to 3 | Output 15, inputs 12 to 15 |
| --- | --- | --- |
| 2 bits | 0.5947265625, 1.7578125, 0.452880859375, 0.623046875 | -0.8720703125, 0.849609375, -1.0009765625, 1.0390625 |
| 3 bits | -0.53125, 0.0, -1.109375, -0.78125 | 1.28125, 0.578125, -0.015625, -0.0625 |
| 4 bits | -0.37890625, -0.54296875, -0.46484375, 0.6796875 | 1.84375, 0.7421875, 0.44921875, 1.49609375 |

`decode_tile` returns these values times 4096, as integers. `decode` multiplies them by `unit_scale`,
which gives weights of unit variance.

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
