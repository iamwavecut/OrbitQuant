# orbitquant_stq

C++17 library for STQ (Sushi Trellis Quant) weight tiles at 1.5 to 5 bits: the codec, the CUDA
product of INT8 activations and tiles, and the RPBH rotation of OrbitQuant. OrbitQuant uses it in its
native libraries. Other engines can link it to run OrbitQuant weights or to write STQ tiles of their
own. The library has no dependency on PyTorch.

| Header | Contents |
| --- | --- |
| `orbitquant/stq_format.h` | Format constants and the decoder of one trellis window, for host and CUDA code |
| `orbitquant/stq.h` | CPU encoder, decoder and tile reordering (`orbitquant::stq`) |
| `orbitquant/rpbh.h` | RPBH rotations from the seed of a package, and a CPU implementation (`orbitquant::stq`) |
| `orbitquant/stq_cuda.h` | CUDA encoder and decoders to INT8 and FP32 (`orbitquant::stq_cuda`) |
| `orbitquant/stq_product.h` | CUDA product of INT8 activations and tiles, without a dense weight (`orbitquant::stq_cuda`) |
| `orbitquant/rpbh_cuda.h` | CUDA rotation, and activations quantized in the rotated basis (`orbitquant::stq_cuda`) |
| `orbitquant/stq_kernels.cuh`, `stq_product.cuh`, `rpbh.cuh` | The CUDA kernels, without system headers for run-time compilation with NVRTC |
| `orbitquant/stq_tile.cuh` | Device functions that decode a tile in the registers of your own kernels and multiply it. It defines no kernel, so several `.cu` files can include it |
| `orbitquant/rpbh_cells.cuh` | Device functions that run a Hadamard transform on a row in the registers of one CUDA block. It defines no kernel either |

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

Or install it and use `find_package(orbitquant_stq 2.4 REQUIRED)`:

```bash
cmake -S . -B build -DORBITQUANT_STQ_CUDA=ON
cmake --build build
ctest --test-dir build
cmake --install build --prefix /usr/local
```

## Format

The codebooks, the bit order and the order of the weights in a tile are those of
[sushi](https://github.com/beamivalice/sushi).

| Weight width | 2 bits | 3 bits | 4 bits | 5 bits |
| --- | --- | --- | --- | --- |
| Row of sushi's codebook tables | `pair1-w16-v1`, n = 32 | `spec1-w15`, n = 48 | `spec1-w15`, n = 64 | `spec1-w15`, n = 80 |
| Weights per window | 2 | 1 | 1 | 1 |
| Fresh bits per window | 4 | 3 | 4 | 5 |
| Window bits in the hash | 16 | 15 | 15 | 15 |
| Multiplier | `0x3B22BE15` | `0x84181FB5` | `0x3FED4CEF` | `0x8000387B` |
| Masks | `0x8ED78C13`, `0x8ECE8C03` | `0x8FE08F80` | `0x8FF08FF0` | `0x8FE08FF7` |
| `unit_scale` | 1.0325839 | 0.867 | 0.8897471 | 1.02 |
| `int8_factor` | 46.545 | 32 | 32 | 32 |

The functions name a width by its bits per weight, or by its bits per 16 weights if that is not a
whole number:

| Weight width | 1.5 bits | 1.75 bits | 2.5 bits |
| --- | --- | --- | --- |
| `bits` in the functions | 24 | 28 | 40 |
| Row of sushi's codebook tables | `pair1-w16-v1`, n = 24 | `pair1-w16-v1`, n = 28 | `pair1-w16-v1`, n = 40 |
| Weights per window | 2 | 2 | 2 |
| Fresh bits per window | 3 | 3 and 4 in turn | 5 |
| Window bits in the hash | 16 | 16 | 16 |
| Multiplier | `0x58F41BF3` | `0x7AA2BE15` | `0x46C63E17` |
| Masks | `0x8ED78C13`, `0x8EEE8C03` | `0x8ED78C13`, `0x8ECE8C03` | `0x8F9A8E6E`, `0x8E258FFE` |
| `unit_scale` | 0.985 | 1 | 0.925 |
| `int8_factor` | 46.545 | 46.545 | 32 |

These widths have the encoders, the decoders and the device functions of `stq_tile.cuh`.
`cuda::multiply` takes 2, 3, 4 and 5 bits. If you do not need 5, set the CMake variable
`ORBITQUANT_STQ_PRODUCT_BITS` to 4: the machine code of the products is then a quarter smaller.

1. A 16x16 tile is a circular stream of 256 times the width bits in little-endian 32-bit words. Each
   word is read from its most significant bit.
2. Step `t` reads the 16 bits that end after the fresh bits of steps 0 to `t` and keeps the low
   `window bits`.
3. `hash = window * multiplier`, modulo 2^32.
4. The weight is `4096 * (a + b)`. `a` and `b` are the binary16 numbers in the two halves of
   `hash & mask`. The sum is rounded to binary16, to nearest and ties to even.
5. Up to 2.5 bits, step `t` decodes slots `2 * t` and `2 * t + 1` of the tile. The second one takes
   the hash rotated left and the second mask. The rotation is by three bits, and by 19 at 2.5 bits.
   At 3 to 5 bits, step `t` decodes slot `t`.
6. Slot `s` is the weight of output `s / 32 + 8 * (s % 8 / 4)` and input
   `2 * (s / 8 % 4) + s % 2 + 8 * (s / 2 % 2)`, in integer arithmetic.

The tile whose byte `k` is `(37 * k + 11) % 256` decodes to:

| Weight width | Output 0, inputs 0 to 3 | Output 15, inputs 12 to 15 |
| --- | --- | --- |
| 1.5 bits | 0.121337890625, 0.568359375, -1.05078125, -0.525390625 | 2.640625, 0.71875, 0.5625, 1.25 |
| 1.75 bits | 0.69970703125, 1.630859375, -0.00390625, -0.40625 | 1.025390625, 0.06201171875, -1.6357421875, -0.73583984375 |
| 2 bits | 0.5947265625, 1.7578125, 0.452880859375, 0.623046875 | -0.8720703125, 0.849609375, -1.0009765625, 1.0390625 |
| 2.5 bits | 0.53173828125, -0.8115234375, 0.361328125, 1.39453125 | -0.22021484375, 1.1025390625, -0.25341796875, 0.2958984375 |
| 3 bits | -0.53125, 0.0, -1.109375, -0.78125 | 1.28125, 0.578125, -0.015625, -0.0625 |
| 4 bits | -0.37890625, -0.54296875, -0.46484375, 0.6796875 | 1.84375, 0.7421875, 0.44921875, 1.49609375 |
| 5 bits | -0.205810546875, 0.145263671875, 0.9443359375, -1.2060546875 | -0.278076171875, -0.07421875, -0.94140625, -1.0302734375 |

`decode_tile` returns these values times 4096, as integers. `decode` multiplies them by `unit_scale`,
which gives weights of unit variance.

`TileOrder` is the order of the tiles of a matrix:

- `kOutputMajor`, `[out / 16][in / 16]`: OrbitQuant packages.
- `kInputMajor`, `[in / 16][out / 16]`: sushi and NInfer.

`reorder` converts one into the other without decoding.

## Run an OrbitQuant layer

A package stores the tiles in `packed_weight_indices` and one BF16 scale per output in `row_norms`.
The output of the row `x` is

```text
y[o] = row_norms[o] / sqrt(in) * sum_i decode(...)[o][i] * (x R)[i] + bias[o]
```

`R` is `make_rpbh(in, rotation_seed, block)`, where `block` is the `block_size` of the package, or 0
if that is `"paper"`. With two rounds, `x` is first rotated by
`make_rpbh(in, rotation_seed + kPreRotationSeedOffset, block)`; `rotation_rounds="auto"` in the
settings of a package means two rounds where the block is smaller than both 512 and `in`, and a
package without the setting has one round.

On CUDA:

1. Copy the tables of the rotation to the device.
2. `cuda::quantize_activations` rotates the rows of `x` and quantizes them to INT8, with one scale per
   row. Without a codebook it makes 8-bit activations. The codebook of narrower activations comes from
   `orbitquant.codebooks`: the boundaries of `get_codebook(in, bits)`, and the INT8 codes and their
   scale from `fit_int8_centroid_surrogate`.
3. `cuda::multiply` with `output_scales = row_norms` and
   `scale = int8_scale(bits) / sqrt(in) * activation_scale`. `activation_scale` is the scale of the
   codebook, or 1 without one.

Layers that the package lists under `outlier_channels` keep these input channels outside the tiles:
add the product with their BF16 columns.

The kernels run from compute capability 6.0 on. `cuda::multiply` picks a kernel and the shape of its
blocks from the rows, the outputs, the bits and the GPU. More than one row takes tensor cores from
7.5 (Turing) on. More than 32 rows take the FP16 tensor cores of 7.0 (Volta) if that is faster, and
many rows take another kernel from 8.0 (Ampere) on. GPUs of 6.1 (GeForce GTX 10, Tesla P40) decode
without FP16 instructions, which are slow there. All this needs code for these generations in the
library. nvcc 13 takes 7.5 by default: put 80 or newer into `CMAKE_CUDA_ARCHITECTURES` of your
project, and 120 for Blackwell.

More than one row needs a workspace of `cuda::product_workspace_bytes(rows, inputs)` bytes, aligned
to 16 bytes. 2 to 8 rows are multiplied faster from activations aligned to 16 bytes than to 4.

`cuda::rotation_supported` tells whether the Hadamard block of a rotation fits into the shared memory
of the GPU. The rotation does not depend on the tiles: `cuda::rotate` applies it alone.

## Scales

`encode` takes weights of unit variance and `decode` returns them. The caller applies its own
rotation and scales:

- OrbitQuant: `weight[o][i] = row_norms[o] / sqrt(in) * decode(...)[o][i]` in the basis of the
  package's RPBH rotation.
- sushi and NInfer: divide by `unit_scale(bits)` for codebook units. Their input and output sign
  vectors and 128-point Hadamard transforms are outside this library.
