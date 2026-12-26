# orbitquant_stq

C++17 library for STQ (Sushi Trellis Quant) weight tiles from 1 to 8 bits: the codec, the CUDA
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

Or install it and use `find_package(orbitquant_stq 2.5 REQUIRED)`:

```bash
cmake -S . -B build -DORBITQUANT_STQ_CUDA=ON
cmake --build build
ctest --test-dir build
cmake --install build --prefix /usr/local
```

## Format

The codebooks, the bit order and the order of the weights in a tile are those of
[sushi](https://github.com/beamivalice/sushi).

The width of a weight is a multiple of 1/8 bit from 1 to 8 bits. The functions take its number of bits,
1 to 8, or its number of bits per 16 weights `n`, an even number from 16 to 128. 40 is 2.5 bits; 3 and
48 are both 3 bits. Each width has one codebook, a row of sushi's tables: `pair1-w16-v1` (PAIR1) from
1.5 to less than 3 bits, `spec1-w15` (SPEC1) for the others. The rows are at the end of this file.

| | PAIR1 | SPEC1 |
| --- | --- | --- |
| Weights per window | 2 | 1 |
| Fresh bits up to the end of step `t` | `floor((t + 1) * n / 8)` | `floor((t + 1) * n / 16)` |
| Window bits in the hash | 16 | 15 |

All functions take every width. 2, 3, 4 and 5 bits have CUDA products of their own, and 1.5, 1.75 and 2.5
bits a decoder of their own. The other widths share kernels that get the width at their launch, which
take more time. If you do not need fast products at 5 bits, set the CMake variable
`ORBITQUANT_STQ_PRODUCT_BITS` to 4: the machine code of the products is then a fifth smaller. The
device functions of `stq_tile.cuh` are `LaneWindow` and `WarpWindow` for the seven widths with code of
their own, and `AnyWindow` for all.

The rounding of the codes to INT8 adds an error of about 0.0001 of the weights' energy. From 7 bits on
it is the larger part, and at 8 bits plain INT8 weights with one scale per row are more accurate.

1. A 16x16 tile is a circular stream of 256 times the width bits in little-endian 32-bit words. Each
   word is read from its most significant bit.
2. Step `t` reads the 16 bits that end after the fresh bits of steps 0 to `t` and keeps the low
   `window bits`.
3. `hash = window * multiplier`, modulo 2^32.
4. The weight is `4096 * (a + b)`. `a` and `b` are the binary16 numbers in the two halves of
   `hash & mask`. The sum is rounded to binary16, to nearest and ties to even.
5. In PAIR1, step `t` decodes slots `2 * t` and `2 * t + 1` of the tile. The second one takes the hash
   rotated left by `turn` bits and the second mask. In SPEC1, step `t` decodes slot `t`.
6. Slot `s` is the weight of output `s / 32 + 8 * (s % 8 / 4)` and input
   `2 * (s / 8 % 4) + s % 2 + 8 * (s / 2 % 2)`, in integer arithmetic.

The tile whose byte `k` is `(37 * k + 11) % 256` decodes to:

| Weight width | Output 0, inputs 0 to 3 | Output 15, inputs 12 to 15 |
| --- | --- | --- |
| 1 bit | 0.42822265625, 0.8916015625, 1.408203125, 0.40576171875 | 0.02197265625, -0.673828125, 0.37353515625, 0.841796875 |
| 1.5 bits | 0.121337890625, 0.568359375, -1.05078125, -0.525390625 | 2.640625, 0.71875, 0.5625, 1.25 |
| 1.75 bits | 0.69970703125, 1.630859375, -0.00390625, -0.40625 | 1.025390625, 0.06201171875, -1.6357421875, -0.73583984375 |
| 2 bits | 0.5947265625, 1.7578125, 0.452880859375, 0.623046875 | -0.8720703125, 0.849609375, -1.0009765625, 1.0390625 |
| 2.25 bits | -0.8291015625, 1.39453125, 0.2705078125, -1.037109375 | 0.08984375, 0.78759765625, -1.755859375, -1.3154296875 |
| 2.5 bits | 0.53173828125, -0.8115234375, 0.361328125, 1.39453125 | -0.22021484375, 1.1025390625, -0.25341796875, 0.2958984375 |
| 2.875 bits | -0.2841796875, 0.04052734375, -0.85107421875, 0.7236328125 | -1.1025390625, 1.08203125, 0.244140625, 0.00732421875 |
| 3 bits | -0.53125, 0.0, -1.109375, -0.78125 | 1.28125, 0.578125, -0.015625, -0.0625 |
| 3.5 bits | -1.765625, 1, 0.75, -1.703125 | 1.1640625, 1.90625, 0.390625, -1.328125 |
| 4 bits | -0.37890625, -0.54296875, -0.46484375, 0.6796875 | 1.84375, 0.7421875, 0.44921875, 1.49609375 |
| 4.5 bits | -0.7578125, -0.2265625, 0.009765625, -0.421875 | -1.5029296875, -0.4453125, -0.4375, -1.64453125 |
| 5 bits | -0.205810546875, 0.145263671875, 0.9443359375, -1.2060546875 | -0.278076171875, -0.07421875, -0.94140625, -1.0302734375 |
| 6 bits | 0.513671875, 2.28125, -1.453125, 0.249755859375 | -1.205078125, -0.7529296875, -0.482421875, -1.8447265625 |
| 7 bits | -1.0517578125, -1.96484375, -0.720703125, -0.189453125 | 0.59716796875, -1.2333984375, -1.71484375, -0.8017578125 |
| 8 bits | -1.00390625, -1.3251953125, -0.2861328125, -0.615234375 | 0.3916015625, -0.6064453125, 2.509765625, -1.375 |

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
many rows take another kernel from 8.0 (Ampere) on; both kernels exist for 2, 3, 4 and 5 bits. GPUs
of 6.1 (GeForce GTX 10, Tesla P40) decode without FP16 instructions, which are slow there. All this
needs code for these generations in the library. nvcc 13 takes 7.5 by default: put 80 or newer into
`CMAKE_CUDA_ARCHITECTURES` of your project, and 120 for Blackwell.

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

## Codebooks

| `n` | Bits | Table | Multiplier | Masks | `turn` | `unit_scale` | `int8_factor` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 1 | SPEC1 | `0x84D1CF89` | `0x8FE08947` |  | 0.895 | 48.53125 |
| 18 | 1.125 | SPEC1 | `0x84C1CF49` | `0x8FE48A47` |  | 0.905 | 46.21875 |
| 20 | 1.25 | SPEC1 | `0x84D1CFE9` | `0x8FE08A47` |  | 0.93 | 46.28125 |
| 22 | 1.375 | SPEC1 | `0x84D1CFC9` | `0x8FF08B67` |  | 0.93 | 43.78125 |
| 24 | 1.5 | PAIR1 | `0x58F41BF3` | `0x8ED78C13`, `0x8EEE8C03` | 3 | 0.985 | 46.545 |
| 26 | 1.625 | PAIR1 | `0x58F41BF3` | `0x8ED78C13`, `0x8EEE8C03` | 3 | 0.985 | 46.59375 |
| 28 | 1.75 | PAIR1 | `0x7AA2BE15` | `0x8ED78C13`, `0x8ECE8C03` | 3 | 1 | 46.545 |
| 30 | 1.875 | PAIR1 | `0x7B229E11` | `0x8ED78C13`, `0x8ECE8C03` | 3 | 1.01 | 46.71875 |
| 32 | 2 | PAIR1 | `0x3B22BE15` | `0x8ED78C13`, `0x8ECE8C03` | 3 | 1.0325839 | 46.545 |
| 34 | 2.125 | PAIR1 | `0x46C63E17` | `0x8F9A8E6E`, `0x8E258FFE` | 19 | 0.895 | 36.0625 |
| 36 | 2.25 | PAIR1 | `0x46C63E17` | `0x8F9A8E6E`, `0x8E258FFE` | 19 | 0.89 | 36.0625 |
| 38 | 2.375 | PAIR1 | `0x46C63E17` | `0x8E6E8F9A`, `0x8E258FFE` | 19 | 0.89 | 36.0625 |
| 40 | 2.5 | PAIR1 | `0x46C63E17` | `0x8F9A8E6E`, `0x8E258FFE` | 19 | 0.925 | 32 |
| 42 | 2.625 | PAIR1 | `0xF75D60FF` | `0x8E6E8F9A`, `0x8E258FFE` | 19 | 0.91 | 36.0625 |
| 44 | 2.75 | PAIR1 | `0xF75D60FF` | `0x8E6E8F9A`, `0x8E258FFE` | 19 | 0.915 | 36.0625 |
| 46 | 2.875 | PAIR1 | `0xF75D60FF` | `0x8E6E8F9A`, `0x8E258FFE` | 19 | 0.925 | 36.0625 |
| 48 | 3 | SPEC1 | `0x84181FB5` | `0x8FE08F80` |  | 0.867 | 32 |
| 50 | 3.125 | SPEC1 | `0x84081F75` | `0x8FFA8F72` |  | 0.875 | 33.0625 |
| 52 | 3.25 | SPEC1 | `0x84081F75` | `0x8FD68FD0` |  | 0.865 | 32.5625 |
| 54 | 3.375 | SPEC1 | `0x84241F27` | `0x8FFC8FC0` |  | 0.87 | 32.40625 |
| 56 | 3.5 | SPEC1 | `0x84081F73` | `0x8FE08F80` |  | 0.885 | 33.15625 |
| 58 | 3.625 | SPEC1 | `0x84081F75` | `0x8FBE8FF0` |  | 0.89 | 32.5 |
| 60 | 3.75 | SPEC1 | `0x3FED4CEF` | `0x8FE08FE0` |  | 0.89 | 32.375 |
| 62 | 3.875 | SPEC1 | `0x3FED4CEF` | `0x8FC18FF2` |  | 0.885 | 32.5 |
| 64 | 4 | SPEC1 | `0x3FED4CEF` | `0x8FF08FF0` |  | 0.8897471 | 32 |
| 66 | 4.125 | SPEC1 | `0x3FED4CEF` | `0x8FE28FF0` |  | 0.895 | 32.25 |
| 68 | 4.25 | SPEC1 | `0x3FED4CEF` | `0x8FE08FE0` |  | 0.915 | 32.375 |
| 70 | 4.375 | SPEC1 | `0x80081B7B` | `0x8FF08FC8` |  | 0.91 | 32.4375 |
| 72 | 4.5 | SPEC1 | `0x80081B7B` | `0x8FF48FC0` |  | 0.935 | 32.46875 |
| 74 | 4.625 | SPEC1 | `0x400036CB` | `0x8F448FFF` |  | 0.995 | 33.46875 |
| 76 | 4.75 | SPEC1 | `0x400036CB` | `0x8FE48FFF` |  | 1 | 32.28125 |
| 78 | 4.875 | SPEC1 | `0x400036CB` | `0x8F448FF9` |  | 1.025 | 33.46875 |
| 80 | 5 | SPEC1 | `0x8000387B` | `0x8FE08FF7` |  | 1.02 | 32 |
| 82 | 5.125 | SPEC1 | `0x8000387B` | `0x8FC08FEE` |  | 0.98 | 32.5 |
| 84 | 5.25 | SPEC1 | `0x80003779` | `0x8FE88FFE` |  | 0.985 | 32.09375 |
| 86 | 5.375 | SPEC1 | `0x80003779` | `0x8FC88FFC` |  | 0.995 | 32.375 |
| 88 | 5.5 | SPEC1 | `0x80003779` | `0x8FCA8FFC` |  | 1.03 | 32.375 |
| 90 | 5.625 | SPEC1 | `0x80003779` | `0x8FCC8FFE` |  | 1 | 32.375 |
| 92 | 5.75 | SPEC1 | `0x80003879` | `0x8FFC8FEF` |  | 1.005 | 32.28125 |
| 94 | 5.875 | SPEC1 | `0x50003851` | `0x8FF98FFF` |  | 1.005 | 32.125 |
| 96 | 6 | SPEC1 | `0xD0003751` | `0x8FF98FFF` |  | 1.005 | 32 |
| 98 | 6.125 | SPEC1 | `0x50003851` | `0x8FF98FF6` |  | 1.045 | 32.125 |
| 100 | 6.25 | SPEC1 | `0xD0003931` | `0x8FF98FFF` |  | 1.025 | 32.25 |
| 102 | 6.375 | SPEC1 | `0xD0003931` | `0x8FF98FFA` |  | 1.045 | 32.28125 |
| 104 | 6.5 | SPEC1 | `0xD0003931` | `0x8FF48FFA` |  | 1.025 | 32.34375 |
| 106 | 6.625 | SPEC1 | `0x300031B1` | `0x8FFB8FFC` |  | 1.045 | 32.0625 |
| 108 | 6.75 | SPEC1 | `0x300031B1` | `0x8FFA8FFE` |  | 1.045 | 32.09375 |
| 110 | 6.875 | SPEC1 | `0x300031B1` | `0x8FFB8FFC` |  | 1.105 | 32.0625 |
| 112 | 7 | SPEC1 | `0xC00031F1` | `0x8FFE8FFA` |  | 1.045 | 31.96875 |
| 114 | 7.125 | SPEC1 | `0x400031F1` | `0x8FFE8FFE` |  | 1.045 | 31.9375 |
| 116 | 7.25 | SPEC1 | `0x400031F1` | `0x8FFE8FFE` |  | 1.065 | 31.9375 |
| 118 | 7.375 | SPEC1 | `0x40003931` | `0x8FFC8FFC` |  | 1.085 | 32.28125 |
| 120 | 7.5 | SPEC1 | `0x40003931` | `0x8FFC8FFC` |  | 1.045 | 32.28125 |
| 122 | 7.625 | SPEC1 | `0x40003931` | `0x8FF88FFE` |  | 1.085 | 32.25 |
| 124 | 7.75 | SPEC1 | `0x40003931` | `0x8FF88FFC` |  | 1.065 | 32.28125 |
| 126 | 7.875 | SPEC1 | `0x80003811` | `0x8FFC8FFC` |  | 1.105 | 32.1875 |
| 128 | 8 | SPEC1 | `0x80003811` | `0x8FFC8FFC` |  | 1.085 | 32.1875 |
