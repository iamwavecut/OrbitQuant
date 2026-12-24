from __future__ import annotations

import pytest
import torch

from orbitquant.codebooks.stq import decode_stq
from orbitquant.kernels.native_ops import matmul_stq_rows, stq_decode, supports_device

pytestmark = pytest.mark.kernels_ci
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


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rows", [1, 2, 4, 7, 8])
@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias_enabled", [False, True])
def test_rows_match_the_decoded_weight(shape, bits, rows, scale_dtype, dtype, bias_enabled):
    outputs, inputs = shape
    packed = _tiles(outputs, inputs, bits)
    x = torch.randint(-127, 128, (rows, inputs), dtype=torch.int8, device="cuda")
    x_scales = torch.rand(rows, device="cuda") + 0.1
    row_scales = (torch.rand(outputs, device="cuda") + 0.1).to(scale_dtype)
    bias = torch.randn(outputs, device="cuda").to(dtype) if bias_enabled else None
    scale = 2.0**-8 / inputs**0.5
    codes = decode_stq(packed, bits=bits, out_features=outputs, in_features=inputs, int8=True)
    # Doubles hold the integer sums, and the product inside the fused multiply-add, exactly.
    sums = (x.double() @ codes.double().T).float()
    scaled = (sums * x_scales[:, None] * row_scales.float()).double()
    scaled *= torch.tensor(scale, dtype=torch.float32).double()
    expected = (scaled if bias is None else scaled + bias.double()).float().to(dtype)
    actual = matmul_stq_rows(
        x, x_scales, packed, row_scales, bits=bits, scale=scale, bias=bias, output_dtype=dtype
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_tiles_at_an_odd_address_and_more_rows_than_supported():
    outputs, inputs, bits = 64, 256, 4
    packed = _tiles(outputs, inputs, bits)
    shifted = torch.cat([packed[:1], packed])[1:]
    assert shifted.data_ptr() % 4
    x = torch.randint(-127, 128, (9, inputs), dtype=torch.int8, device="cuda")
    ones = torch.ones(outputs, device="cuda")
    arguments = dict(bits=bits, scale=1e-3)
    few = matmul_stq_rows(x[:3], ones[:3], shifted, ones, **arguments)
    assert torch.equal(few, matmul_stq_rows(x[:3], ones[:3], packed, ones, **arguments))
    assert torch.equal(
        stq_decode(shifted, ones, outputs, inputs, bits),
        stq_decode(packed, ones, outputs, inputs, bits),
    )
    with pytest.raises(RuntimeError, match="1 to 8 rows"):
        matmul_stq_rows(x, ones[:9], packed, ones, **arguments)
    with pytest.raises(RuntimeError, match="wrong size"):
        stq_decode(packed[:-4], ones, outputs, inputs, bits)
