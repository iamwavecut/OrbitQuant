from __future__ import annotations

import pytest
import torch

from orbitquant.codebooks.stq import decode_stq
from orbitquant.kernels.native_ops import (
    matmul_stq,
    rpbh_quantize,
    rpbh_rotate,
    rpbh_supports,
    stq_decode,
    supports_device,
)
from orbitquant.rotations import RPBHRotation

SHAPES = [(16, 16), (48, 112), (2048, 1024), (12288, 4096)]


@pytest.fixture(autouse=True)
def cuda_library():
    if not torch.cuda.is_available() or not supports_device("cuda"):
        pytest.skip("CUDA kernel required")
    torch.manual_seed(3)


def _tiles(outputs, inputs, bits):
    return torch.randint(
        0, 256, (outputs * inputs * bits // 8,), dtype=torch.uint8, device="cuda"
    )


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_decode_matches_the_reference(shape, bits, dtype):
    packed = _tiles(*shape, bits)
    scales = torch.rand(shape[0], device="cuda")
    weight = decode_stq(packed, bits=bits, out_features=shape[0], in_features=shape[1])
    expected = (weight * scales[:, None]).to(dtype)
    actual = stq_decode(packed, scales, *shape, bits, dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _expected(x, x_scales, packed, row_scales, bits, scale, bias, dtype):
    codes = decode_stq(
        packed, bits=bits, out_features=len(row_scales), in_features=x.shape[1], int8=True
    )
    # Doubles hold the integer sums, and the product inside the fused multiply-add, exactly.
    sums = (x.double() @ codes.double().T).float()
    scaled = (sums * x_scales[:, None] * row_scales.float()).double()
    scaled *= torch.tensor(scale, dtype=torch.float32).double()
    return (scaled if bias is None else scaled + bias.double()).float().to(dtype)


# One row, up to 8 rows, and more. The library picks the shape of the blocks from the rows, the
# outputs and the GPU: narrow and wide weights take different shapes for the same rows.
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("shape", [(16, 16), (48, 112), (1552, 1040), (2048, 1024), (14336, 528)])
@pytest.mark.parametrize("rows", [1, 2, 5, 8, 9, 16, 31, 50, 100, 129, 256, 300, 520, 700])
@pytest.mark.parametrize(
    ("dtype", "scale_dtype", "bias_enabled"),
    [
        (torch.bfloat16, torch.float32, True),
        (torch.bfloat16, torch.bfloat16, False),
        (torch.float16, torch.float16, True),
        (torch.float32, torch.bfloat16, True),
    ],
)
def test_product_matches_the_decoded_weight(shape, bits, rows, scale_dtype, dtype, bias_enabled):
    outputs, inputs = shape
    packed = _tiles(outputs, inputs, bits)
    x = torch.randint(-127, 128, (rows, inputs), dtype=torch.int8, device="cuda")
    x_scales = torch.rand(rows, device="cuda") + 0.1
    row_scales = (torch.rand(outputs, device="cuda") + 0.1).to(scale_dtype)
    bias = torch.randn(outputs, device="cuda").to(dtype) if bias_enabled else None
    scale = 2.0**-8 / inputs**0.5
    actual = matmul_stq(
        x, x_scales, packed, row_scales, bits=bits, scale=scale, bias=bias, output_dtype=dtype
    )
    expected = _expected(x, x_scales, packed, row_scales, bits, scale, bias, dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [3, 40, 200])
def test_tiles_at_an_odd_address(rows):
    outputs, inputs, bits = 64, 256, 4
    packed = _tiles(outputs, inputs, bits)
    shifted = torch.cat([packed[:1], packed])[1:]
    assert shifted.data_ptr() % 4
    x = torch.randint(-127, 128, (rows, inputs), dtype=torch.int8, device="cuda")
    ones = torch.ones(max(rows, outputs), device="cuda")
    scales = (ones[:rows], ones[:outputs])
    product = matmul_stq(x, scales[0], shifted, scales[1], bits=bits, scale=1e-3)
    expected = matmul_stq(x, scales[0], packed, scales[1], bits=bits, scale=1e-3)
    assert torch.equal(product, expected)
    assert torch.equal(
        stq_decode(shifted, scales[1], outputs, inputs, bits),
        stq_decode(packed, scales[1], outputs, inputs, bits),
    )


# A few rows are read as they are, in words of 16 bytes where the address allows it.
@pytest.mark.parametrize("rows", [1, 6])
def test_activations_at_a_multiple_of_four_bytes(rows):
    outputs, inputs, bits = 64, 336, 4
    packed = _tiles(outputs, inputs, bits)
    x = torch.randint(-127, 128, (rows, inputs), dtype=torch.int8, device="cuda")
    shifted = torch.empty(x.numel() + 4, dtype=torch.int8, device="cuda")[4:].view_as(x).copy_(x)
    assert x.data_ptr() % 16 == 0 and shifted.data_ptr() % 16 == 4
    ones = torch.ones(outputs, device="cuda")
    assert torch.equal(
        matmul_stq(shifted, ones[:rows], packed, ones, bits=bits, scale=1e-3),
        matmul_stq(x, ones[:rows], packed, ones, bits=bits, scale=1e-3),
    )


def test_wrong_sizes_are_refused():
    packed = _tiles(64, 256, 4)
    ones = torch.ones(64, device="cuda")
    x = torch.ones((4, 256), dtype=torch.int8, device="cuda")
    with pytest.raises(RuntimeError, match="wrong size"):
        stq_decode(packed[:-4], ones, 64, 256, 4)
    with pytest.raises(RuntimeError, match="wrong size"):
        matmul_stq(x, ones[:4], packed[:-16], ones, bits=4, scale=1.0)
    with pytest.raises(RuntimeError, match="one contiguous float32 per row"):
        matmul_stq(x, ones[:3], packed, ones, bits=4, scale=1.0)
    rotation = RPBHRotation(256)
    tables = _tables(rotation)
    # The type depends on the PyTorch version: 2.16 raises a RuntimeError.
    with pytest.raises((ValueError, RuntimeError), match="power of two that divides"):
        rpbh_rotate(x.float(), *tables[:2], 48)
    with pytest.raises(RuntimeError, match="one contiguous int32 per input"):
        rpbh_rotate(x.float(), tables[0][:-1], *tables[1:])


def _tables(rotation):
    return (
        rotation.permutation.to("cuda", torch.int32),
        rotation.signs.cuda(),
        rotation.block_size,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("dim", "block"),
    [(16, 1), (48, 2), (48, 16), (1040, 8), (3360, 32), (1536, 512), (4096, 4096), (12288, 4096)],
)
def test_rotation_and_activations_match_pytorch(dim, block, dtype):
    rotation = RPBHRotation(dim, seed=dim, block_size=block)
    # A view that starts at an odd multiple of the element size takes the shared memory kernels.
    storage = torch.randn(37 * dim + 1, device="cuda").to(dtype)
    for x in (storage[:-1].view(37, dim), storage[1:].view(37, dim)):
        rotated = rotation.apply_to_activations(x.float())
        actual = rpbh_rotate(x, *_tables(rotation))
        assert actual.dtype == dtype
        torch.testing.assert_close(actual, rotated.to(dtype), rtol=1e-3, atol=2e-3)

        codes, scales = rpbh_quantize(x, *_tables(rotation))
        peaks = rotated.abs().amax(dim=1)
        torch.testing.assert_close(scales, peaks / 127, rtol=1e-5, atol=0)
        assert (codes - rotated / scales[:, None]).abs().max() <= 0.501

        for levels in (4, 16, 64):
            boundaries = torch.linspace(-1.5, 1.5, levels - 1, device="cuda") / dim**0.5
            table = torch.arange(levels, dtype=torch.int8, device="cuda") - 7
            codes, norms = rpbh_quantize(
                x, *_tables(rotation), boundaries=boundaries, codes=table, eps=1e-12
            )
            torch.testing.assert_close(norms, x.float().norm(dim=1), rtol=1e-5, atol=0)
            expected = table[torch.bucketize(rotated / norms[:, None], boundaries)]
            # A value next to a boundary may fall on its other side.
            assert (codes != expected).float().mean() < 1e-3


# Rows at an aligned address stay in registers, a few of them with other cells than many. At other
# addresses they stay in shared memory. All kernels must write the same bits.
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows", [8, 72])
@pytest.mark.parametrize(
    ("dim", "block"),
    [(8, 1), (48, 16), (1040, 8), (1536, 512), (2560, 512), (5120, 1024), (12288, 4096)]
    + [(16384, 16384), (17408, 1024), (32768, 16384)],
)
def test_rotation_kernels_agree_to_the_bit(dim, block, rows, dtype):
    if not rpbh_supports(dim, block, torch.device("cuda")):
        pytest.skip("the GPU has too little shared memory")
    tables = _tables(RPBHRotation(dim, seed=dim, block_size=block))
    x = torch.randn(rows, dim, device="cuda")
    x[1] = 0
    x[2] *= 1e-4
    x[3] = x[3].round()  # sums that cancel
    x[4, dim // 2] = torch.inf
    x[5, dim // 2] = torch.nan
    x = x.to(dtype)
    shifted = torch.empty(x.numel() + 1, device="cuda", dtype=dtype)[1:].view_as(x).copy_(x)
    assert x.data_ptr() % 16 == 0 and shifted.data_ptr() % 16
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    assert torch.equal(
        rpbh_rotate(x, *tables).view(bits), rpbh_rotate(shifted, *tables).view(bits)
    )
    options = [{}]
    for levels in (4, 16, 64):
        boundaries = torch.linspace(-1.5, 1.5, levels - 1, device="cuda") / dim**0.5
        codes = torch.arange(levels, dtype=torch.int8, device="cuda") - 7
        options.append({"boundaries": boundaries, "codes": codes, "eps": 1e-12})
    for codebook in options:
        codes, scales = rpbh_quantize(x, *tables, **codebook)
        expected_codes, expected_scales = rpbh_quantize(shifted, *tables, **codebook)
        assert torch.equal(codes, expected_codes)
        assert torch.equal(scales.view(torch.int32), expected_scales.view(torch.int32))


# 24576 values fit into the shared memory of consumer GPUs. The others are rotated in parts: many
# small blocks with a short last part, blocks of the largest size, and blocks of one value.
@pytest.mark.parametrize(
    ("dim", "block"), [(24576, 8192), (50240, 64), (49152, 16384), (34816, 2048), (40000, 1)]
)
def test_rows_as_wide_as_shared_memory_and_wider(dim, block):
    if not rpbh_supports(dim, block, torch.device("cuda")):
        pytest.skip("the GPU has too little shared memory")
    rotation = RPBHRotation(dim, block_size=block)
    tables = _tables(rotation)
    x = torch.randn(3, dim, device="cuda", dtype=torch.bfloat16) * torch.tensor(
        [[1.0], [1e-3], [0.0]], device="cuda", dtype=torch.bfloat16
    )
    rotated = rotation.apply_to_activations(x.float())
    torch.testing.assert_close(
        rpbh_rotate(x, *tables), rotated.to(x.dtype), rtol=1e-2, atol=1e-2
    )

    codes, scales = rpbh_quantize(x, *tables, eps=1e-10)
    torch.testing.assert_close(
        scales, rotated.abs().amax(1).clamp_min(1e-12) / 127, rtol=1e-5, atol=0
    )
    assert (codes - rotated / scales[:, None]).abs().max() <= 0.501

    boundaries = torch.linspace(-1.5, 1.5, 15, device="cuda") / dim**0.5
    table = torch.arange(16, dtype=torch.int8, device="cuda") - 7
    codes, norms = rpbh_quantize(x, *tables, boundaries=boundaries, codes=table, eps=1e-10)
    torch.testing.assert_close(norms, x.float().norm(dim=1), rtol=1e-5, atol=0)
    expected = table[torch.bucketize(rotated / (norms[:, None] + 1e-10), boundaries)]
    assert (codes != expected).float().mean() < 1e-3


def test_a_block_wider_than_shared_memory_is_refused():
    device = torch.device("cuda")
    assert rpbh_supports(8192, 8192, device) and not rpbh_supports(1 << 20, 1 << 20, device)
    with pytest.raises(RuntimeError, match="shared memory"):
        wide = RPBHRotation(1 << 20)
        rpbh_rotate(torch.zeros(1, 1 << 20, device="cuda"), *_tables(wide))
