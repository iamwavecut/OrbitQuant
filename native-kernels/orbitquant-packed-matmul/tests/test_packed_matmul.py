from __future__ import annotations

import platform

import pytest
import torch

from orbitquant.kernels.native_ops import (
    matmul_packed_adaln_int4_cpu,
    matmul_packed_w4a4_int8,
    matmul_packed_weight,
    quantize_activations_cpu,
    quantize_activations_int8,
    quantize_activations_packed_w4,
    supports_cpu_activation,
    supports_cpu_adaln,
    supports_device,
)


def _pack(values: torch.Tensor, bits: int) -> torch.Tensor:
    flat = values.detach().to(device="cpu", dtype=torch.uint8).flatten()
    packed = torch.zeros((flat.numel() * bits + 7) // 8, dtype=torch.uint8)
    for value_index, value in enumerate(flat.tolist()):
        bit_start = value_index * bits
        byte_index = bit_start // 8
        shift = bit_start % 8
        packed[byte_index] |= (value << shift) & 0xFF
        if shift + bits > 8:
            packed[byte_index + 1] |= value >> (8 - shift)
    return packed


def _bf16_weight_reference(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """The FP32 product with a BF16 weight. PyTorch's own BF16 product is not used: the one of
    PyTorch 2.16 stops with an illegal instruction on some CPUs under Windows."""
    weight = weight.to(torch.bfloat16).float()
    product = torch.nn.functional.linear(x.float(), weight, None if bias is None else bias.float())
    return product.to(torch.bfloat16)


def _device() -> str:
    if supports_device("cuda") and torch.cuda.is_available():
        return "cuda"
    if supports_device("mps") and torch.backends.mps.is_available():
        return "mps"
    if supports_device("cpu"):
        return "cpu"
    pytest.skip("the built variant has no runnable backend")


def _mps_device() -> str:
    if not supports_device("mps") or not torch.backends.mps.is_available():
        pytest.skip("MPS is required")
    return "mps"


def _mps_bfloat16_device() -> str:
    device = _mps_device()
    try:
        torch.zeros(1, device=device, dtype=torch.bfloat16)
    except Exception as exc:
        pytest.skip(f"MPS bfloat16 tensors are not supported by this PyTorch runtime: {exc}")
    return device


def _cuda_device() -> str:
    if not supports_device("cuda") or not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    return "cuda"


def _skip_too_wide_a_row(dim: int) -> None:
    # Turing has 64 KB of shared memory for a block, Volta and Ampere have more.
    if dim == 16384 and torch.cuda.get_device_capability() == (7, 5):
        pytest.skip("a row does not fit into the shared memory of this GPU")


def _runnable_cpu_isas() -> list[str]:
    machine = platform.machine().lower()
    capability = torch.backends.cpu.get_cpu_capability().upper()
    isas = ["scalar"]
    if machine in {"x86_64", "amd64"} and capability in {"AVX2", "AVX512"}:
        isas.append("avx2")
    if machine in {"x86_64", "amd64"} and capability == "AVX512" and platform.system() != "Windows":
        # The MSVC wheel currently ships the separately compiled AVX2 TU; the
        # AVX-512 implementation uses GCC/Clang per-function target attributes.
        isas.append("avx512")
    if machine in {"aarch64", "arm64"}:
        isas.append("neon")
    return isas


def _bfloat16_linear_reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # On CPUs with AVX-512 BFloat16 support, PyTorch sends CPU BFloat16 GEMMs above 16**3
    # multiply-adds to oneDNN. That call died with an illegal instruction (0xc000001d) on some
    # Windows runners with a Xeon Platinum 8573C. The BFloat16 operands are exact in FP32, so the
    # FP32 product rounded to BFloat16 is the same reference up to summation order.
    return torch.nn.functional.linear(x.float(), weight.float()).to(torch.bfloat16)


def _row_norms(device: str, out_features: int) -> torch.Tensor:
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return torch.linspace(0.5, 1.5, out_features, device=device, dtype=dtype)


def _fwht_reference(values: torch.Tensor) -> torch.Tensor:
    output = values.clone()
    half = 1
    while half < output.shape[-1]:
        blocks = output.reshape(*output.shape[:-1], -1, 2 * half)
        left = blocks[..., :half].clone()
        right = blocks[..., half:].clone()
        blocks[..., :half] = left + right
        blocks[..., half:] = left - right
        half *= 2
    return output


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_quantize_activations_cpu_matches_independent_reference(dtype: torch.dtype) -> None:
    if not supports_cpu_activation():
        pytest.skip("the built variant has no native CPU activation pipeline")
    torch.manual_seed(41)
    dim = 24
    block_size = 8
    x = torch.randn(2, 3, dim, dtype=dtype)
    x[0, 0].zero_()
    permutation = torch.randperm(dim)
    signs = torch.randint(0, 2, (dim,), dtype=torch.int8).mul(2).sub(1)
    centroids = torch.tanh(torch.linspace(-1.7, 1.7, 16))
    boundaries = (centroids[:-1] + centroids[1:]) / 2
    eps = 1e-10

    work = x.float()
    norms = work.norm(dim=-1, keepdim=True)
    unit = work / (norms + eps)
    gathered = unit.index_select(-1, permutation) * signs.float()
    rotated = _fwht_reference(gathered.reshape(2, 3, 3, block_size)) / block_size**0.5
    rotated = rotated.reshape_as(work)
    indices = (rotated.unsqueeze(-1) - centroids).abs().argmin(dim=-1)
    expected = (centroids[indices] * norms).to(dtype)

    actual = quantize_activations_cpu(
        x,
        permutation,
        signs,
        centroids,
        boundaries,
        eps=eps,
        inv_sqrt_block=block_size**-0.5,
        block_size=block_size,
    )

    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
    assert torch.equal(actual[0, 0], torch.zeros(dim, dtype=dtype))


def test_cpu_runtime_isa_dispatch_matches_scalar_reference(monkeypatch) -> None:
    if not supports_device("cpu") or not supports_cpu_activation():
        pytest.skip("the built variant has no complete native CPU pipeline")
    torch.manual_seed(43)
    rows = 8
    in_features = 64
    out_features = 11
    x = torch.randn(rows, in_features)
    indices = torch.randint(0, 16, (out_features, in_features), dtype=torch.uint8)
    packed = _pack(indices, 4)
    row_norms = torch.linspace(0.5, 1.5, out_features)
    centroids = torch.tanh(torch.linspace(-1.7, 1.7, 16))
    boundaries = (centroids[:-1] + centroids[1:]) / 2
    bias = torch.randn(out_features)
    permutation = torch.randperm(in_features)
    signs = torch.randint(0, 2, (in_features,), dtype=torch.int8).mul(2).sub(1)

    outputs = {}
    activations = {}
    for isa in _runnable_cpu_isas():
        monkeypatch.setenv("ORBITQUANT_CPU_ISA", isa)
        activations[isa] = quantize_activations_cpu(
            x,
            permutation,
            signs,
            centroids,
            boundaries,
            eps=1e-10,
            inv_sqrt_block=in_features**-0.5,
            block_size=in_features,
        )
        outputs[isa] = matmul_packed_weight(
            activations[isa],
            packed,
            row_norms,
            centroids,
            bits=4,
            out_features=out_features,
            in_features=in_features,
            bias=bias,
        )

    for isa in _runnable_cpu_isas()[1:]:
        torch.testing.assert_close(activations[isa], activations["scalar"], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(outputs[isa], outputs["scalar"], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("bits", [2, 3, 6])
@pytest.mark.parametrize("in_features", [64, 84])
def test_cpu_isa_matmul_matches_scalar_for_low_bit_widths(
    monkeypatch, bits: int, in_features: int
) -> None:
    if not supports_device("cpu"):
        pytest.skip("the built variant has no native CPU backend")
    torch.manual_seed(47 + bits + in_features)
    rows = 9
    out_features = 11
    levels = 2**bits
    x = torch.randn(rows, in_features)
    indices = torch.randint(0, levels, (out_features, in_features), dtype=torch.uint8)
    packed = _pack(indices, bits)
    row_norms = torch.linspace(0.5, 1.5, out_features)
    centroids = torch.tanh(torch.linspace(-1.7, 1.7, levels))
    bias = torch.randn(out_features)

    outputs = {}
    for isa in _runnable_cpu_isas():
        monkeypatch.setenv("ORBITQUANT_CPU_ISA", isa)
        outputs[isa] = matmul_packed_weight(
            x,
            packed,
            row_norms,
            centroids,
            bits=bits,
            out_features=out_features,
            in_features=in_features,
            bias=bias,
        )

    for isa in _runnable_cpu_isas()[1:]:
        torch.testing.assert_close(outputs[isa], outputs["scalar"], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("rows", [16, 24, 32, 33])
def test_cpu_avx2_bf16_realistic_row_tiles_match_reference(monkeypatch, rows: int) -> None:
    if "avx2" not in _runnable_cpu_isas() or not supports_device("cpu"):
        pytest.skip("the built variant has no runnable AVX2 CPU path")
    monkeypatch.setenv("ORBITQUANT_CPU_ISA", "avx2")
    torch.manual_seed(59 + rows)
    in_features = 1536
    out_features = 17
    x = torch.randn(rows, in_features, dtype=torch.bfloat16)
    indices = torch.randint(0, 16, (out_features, in_features), dtype=torch.uint8)
    packed = _pack(indices, 4)
    row_norms = torch.linspace(0.5, 1.5, out_features)
    centroids = torch.tanh(torch.linspace(-1.7, 1.7, 16))

    expected_weight = (row_norms[:, None] * centroids[indices.long()]).to(torch.bfloat16)
    expected = _bfloat16_linear_reference(x, expected_weight)
    actual = matmul_packed_weight(
        x,
        packed,
        row_norms,
        centroids,
        bits=4,
        out_features=out_features,
        in_features=in_features,
    )

    torch.testing.assert_close(actual, expected, atol=0.25, rtol=3e-2)


def test_cpu_avx512_bf16_realistic_row_tile_matches_reference(monkeypatch) -> None:
    if "avx512" not in _runnable_cpu_isas() or not supports_device("cpu"):
        pytest.skip("the built variant has no runnable AVX-512 CPU path")
    monkeypatch.setenv("ORBITQUANT_CPU_ISA", "avx512")
    torch.manual_seed(59)
    rows = 32
    in_features = 1536
    out_features = 17
    x = torch.randn(rows, in_features, dtype=torch.bfloat16)
    indices = torch.randint(0, 16, (out_features, in_features), dtype=torch.uint8)
    packed = _pack(indices, 4)
    row_norms = torch.linspace(0.5, 1.5, out_features)
    centroids = torch.tanh(torch.linspace(-1.7, 1.7, 16))

    expected_weight = (row_norms[:, None] * centroids[indices.long()]).to(torch.bfloat16)
    expected = _bfloat16_linear_reference(x, expected_weight)
    actual = matmul_packed_weight(
        x,
        packed,
        row_norms,
        centroids,
        bits=4,
        out_features=out_features,
        in_features=in_features,
    )

    torch.testing.assert_close(actual, expected, atol=0.125, rtol=3e-2)


@pytest.mark.parametrize("group_size", [8, 64])
@pytest.mark.parametrize("with_bias", [False, True])
def test_matmul_packed_adaln_cpu_matches_independent_bf16_reference(
    group_size: int,
    with_bias: bool,
) -> None:
    if not supports_cpu_adaln():
        pytest.skip("the built variant has no native CPU AdaLN kernel")
    torch.manual_seed(47)
    in_features = 65
    out_features = 9
    num_groups = (in_features + group_size - 1) // group_size
    padded_in_features = num_groups * group_size
    indices = torch.randint(
        0,
        16,
        (out_features, num_groups, group_size),
        dtype=torch.uint8,
    )
    indices.reshape(out_features, padded_in_features)[:, in_features:] = 8
    packed = _pack(indices, 4)
    scales = torch.rand(out_features, num_groups, dtype=torch.bfloat16).mul(0.1)
    x = torch.randn(2, 3, in_features, dtype=torch.bfloat16)
    bias = torch.randn(out_features, dtype=torch.bfloat16) if with_bias else None

    signed = indices.to(torch.int16).sub(8).float()
    weight = (signed * scales.float()[..., None]).reshape(out_features, padded_in_features)[
        :, :in_features
    ]
    expected = _bf16_weight_reference(x, weight, bias)
    actual = matmul_packed_adaln_int4_cpu(
        x,
        packed,
        scales,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        bias=bias,
    )

    assert actual.dtype == torch.bfloat16
    assert actual.shape == (2, 3, out_features)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


def test_cpu_adaln_runtime_isa_dispatch_matches_scalar_reference(monkeypatch) -> None:
    if not supports_cpu_adaln():
        pytest.skip("the built variant has no native CPU AdaLN kernel")
    torch.manual_seed(53)
    rows = 8
    in_features = 64
    out_features = 11
    group_size = 64
    indices = torch.randint(
        0,
        16,
        (out_features, 1, group_size),
        dtype=torch.uint8,
    )
    packed = _pack(indices, 4)
    scales = torch.rand(out_features, 1, dtype=torch.bfloat16).mul(0.1)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16)
    bias = torch.randn(out_features, dtype=torch.bfloat16)

    outputs = {}
    for isa in _runnable_cpu_isas():
        monkeypatch.setenv("ORBITQUANT_CPU_ISA", isa)
        outputs[isa] = matmul_packed_adaln_int4_cpu(
            x,
            packed,
            scales,
            out_features=out_features,
            in_features=in_features,
            group_size=group_size,
            bias=bias,
        )

    for isa in _runnable_cpu_isas()[1:]:
        torch.testing.assert_close(outputs[isa], outputs["scalar"], atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("bits", [2, 3, 4, 6])
@pytest.mark.parametrize("in_features", [16, 19])
@pytest.mark.parametrize("with_bias", [False, True])
def test_matmul_packed_weight_matches_dequantized_reference(
    bits: int, in_features: int, with_bias: bool
) -> None:
    device = _device()
    torch.manual_seed(61 + bits + in_features)
    dtype = torch.float16 if device == "mps" else torch.bfloat16
    rows = 9
    out_features = 7
    x = torch.randn(rows, in_features, device=device, dtype=dtype)
    indices = torch.arange(out_features * in_features, dtype=torch.uint8).reshape(
        out_features, in_features
    ) % (2**bits)
    packed = _pack(indices, bits).to(device)
    row_norms = _row_norms(device, out_features)
    centroids = torch.linspace(-1.0, 1.0, 2**bits, device=device)
    bias = torch.randn(out_features, device=device, dtype=dtype) if with_bias else None

    expected_weight = row_norms.cpu()[:, None] * centroids.cpu()[indices.long()]
    expected_bias = None if bias is None else bias.float().cpu()
    expected = torch.nn.functional.linear(x.float().cpu(), expected_weight, expected_bias)
    actual = matmul_packed_weight(
        x,
        packed,
        row_norms,
        centroids,
        bits=bits,
        out_features=out_features,
        in_features=in_features,
        bias=bias,
        block_m=16,
        block_n=16,
        block_k=32,
    )

    assert actual.device.type == device
    assert actual.dtype == x.dtype
    assert actual.shape == (rows, out_features)
    assert torch.allclose(actual.float().cpu(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("bits", [2, 3, 4, 6])
@pytest.mark.parametrize("rows", [1, 2, 3, 8, 9, 15])
@pytest.mark.parametrize(
    ("in_features", "out_features"),
    [(32, 32), (37, 29)],
)
def test_matmul_packed_weight_short_sequence_matches_reference(
    bits: int,
    rows: int,
    in_features: int,
    out_features: int,
) -> None:
    torch.manual_seed(1000 + bits * 100 + rows * 10 + in_features + out_features)
    device = _device()
    dtype = torch.float16 if device == "mps" else torch.bfloat16
    x = torch.randn(rows, in_features, device=device, dtype=dtype)
    indices = torch.randint(0, 2**bits, (out_features, in_features), dtype=torch.uint8)
    packed = _pack(indices, bits).to(device)
    row_norms = _row_norms(device, out_features)
    centroids = torch.linspace(-1.0, 1.0, 2**bits, device=device)
    bias = torch.randn(out_features, device=device, dtype=dtype)

    expected_weight = row_norms.cpu()[:, None] * centroids.cpu()[indices.long()]
    if device == "cpu":
        expected = _bf16_weight_reference(x, expected_weight, bias).float()
    else:
        expected = torch.nn.functional.linear(x.float().cpu(), expected_weight, bias.float().cpu())
    actual = matmul_packed_weight(
        x,
        packed,
        row_norms,
        centroids,
        bits=bits,
        out_features=out_features,
        in_features=in_features,
        bias=bias,
    )

    assert actual.shape == (rows, out_features)
    assert torch.allclose(actual.float().cpu(), expected, atol=3e-2, rtol=3e-2)


def test_matmul_packed_weight_explicit_mps_path_matches_dequantized_reference() -> None:
    device = _mps_device()
    bits = 4
    rows = 5
    in_features = 19
    out_features = 7
    x = torch.randn(rows, in_features, device=device, dtype=torch.float16)
    indices = torch.arange(out_features * in_features, dtype=torch.uint8).reshape(
        out_features, in_features
    ) % (2**bits)
    packed = _pack(indices, bits).to(device)
    row_norms = _row_norms(device, out_features)
    centroids = torch.linspace(-1.0, 1.0, 2**bits, device=device)
    bias = torch.randn(out_features, device=device, dtype=torch.float16)

    expected_weight = row_norms.cpu()[:, None] * centroids.cpu()[indices.long()]
    expected = torch.nn.functional.linear(x.float().cpu(), expected_weight, bias.float().cpu())
    actual = matmul_packed_weight(
        x,
        packed,
        row_norms,
        centroids,
        bits=bits,
        out_features=out_features,
        in_features=in_features,
        bias=bias,
        block_m=16,
        block_n=16,
        block_k=32,
    )

    assert actual.device.type == "mps"
    assert actual.dtype == torch.float16
    assert actual.shape == (rows, out_features)
    assert torch.allclose(actual.float().cpu(), expected, atol=2e-2, rtol=2e-2)


def test_matmul_packed_weight_explicit_mps_bfloat16_path_matches_dequantized_reference() -> None:
    device = _mps_bfloat16_device()
    bits = 4
    rows = 5
    in_features = 19
    out_features = 7
    x = torch.randn(rows, in_features, device=device, dtype=torch.bfloat16)
    indices = torch.arange(out_features * in_features, dtype=torch.uint8).reshape(
        out_features, in_features
    ) % (2**bits)
    packed = _pack(indices, bits).to(device)
    row_norms = _row_norms(device, out_features)
    centroids = torch.linspace(-1.0, 1.0, 2**bits, device=device)
    bias = torch.randn(out_features, device=device, dtype=torch.bfloat16)

    expected_weight = row_norms.cpu()[:, None] * centroids.cpu()[indices.long()]
    expected = torch.nn.functional.linear(x.float().cpu(), expected_weight, bias.float().cpu())
    actual = matmul_packed_weight(
        x,
        packed,
        row_norms,
        centroids,
        bits=bits,
        out_features=out_features,
        in_features=in_features,
        bias=bias,
        block_m=16,
        block_n=16,
        block_k=32,
    )

    assert actual.device.type == "mps"
    assert actual.dtype == torch.bfloat16
    assert actual.shape == (rows, out_features)
    assert torch.allclose(actual.float().cpu(), expected, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("bits", [2, 3, 4, 6])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_matmul_packed_weight_mps_aligned_mma_path_matches_dequantized_reference(
    bits: int,
    dtype: torch.dtype,
) -> None:
    device = _mps_bfloat16_device() if dtype == torch.bfloat16 else _mps_device()
    rows = in_features = out_features = 32
    x = torch.randn(rows, in_features, device=device, dtype=dtype)
    indices = torch.arange(out_features * in_features, dtype=torch.uint8).reshape(
        out_features, in_features
    ) % (2**bits)
    packed = _pack(indices, bits).to(device)
    row_norms = _row_norms(device, out_features)
    centroids = torch.linspace(-1.0, 1.0, 2**bits, device=device)
    bias = torch.randn(out_features, device=device, dtype=dtype)

    expected_weight = row_norms.cpu()[:, None] * centroids.cpu()[indices.long()]
    expected = torch.nn.functional.linear(x.float().cpu(), expected_weight, bias.float().cpu())
    actual = matmul_packed_weight(
        x,
        packed,
        row_norms,
        centroids,
        bits=bits,
        out_features=out_features,
        in_features=in_features,
        bias=bias,
    )

    tolerance = 3e-2 if dtype == torch.bfloat16 else 2e-2
    assert actual.dtype == dtype
    assert torch.allclose(actual.float().cpu(), expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("bits", [2, 3, 4, 6])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_matmul_packed_weight_cuda_mma64_path_matches_dequantized_reference(
    bits: int,
    dtype: torch.dtype,
) -> None:
    device = _cuda_device()
    rows = 65
    in_features = 64
    out_features = 70
    x = torch.randn(rows, in_features, device=device, dtype=dtype)
    indices = torch.arange(out_features * in_features, dtype=torch.uint8).reshape(
        out_features, in_features
    ) % (2**bits)
    packed = _pack(indices, bits).to(device)
    row_norms = _row_norms(device, out_features)
    centroids = torch.linspace(-1.0, 1.0, 2**bits, device=device)
    bias = torch.randn(out_features, device=device, dtype=dtype)

    expected_weight = (row_norms[:, None] * centroids[indices.long().to(device)]).to(dtype)
    expected = torch.nn.functional.linear(x, expected_weight, bias)
    actual = matmul_packed_weight(
        x,
        packed,
        row_norms,
        centroids,
        bits=bits,
        out_features=out_features,
        in_features=in_features,
        bias=bias,
    )

    tolerance = 3e-2 if dtype == torch.bfloat16 else 2e-2
    assert actual.dtype == dtype
    assert torch.allclose(actual.float(), expected.float(), atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize(
    ("rows", "out_features", "tile_m", "tile_n"),
    [
        (128, 128, 128, 128),
        (256, 128, 256, 128),
        (128, 256, 128, 256),
        (130, 258, 128, 128),
    ],
)
@pytest.mark.parametrize("weight_k_major", [False, True])
def test_matmul_packed_w4a4_async_matches_sync_and_float_reference(
    rows: int,
    out_features: int,
    tile_m: int,
    tile_n: int,
    weight_k_major: bool,
) -> None:
    device = _cuda_device()
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("more than 8 rows need compute capability 8.0")
    in_features = 256
    torch.manual_seed(0)
    activation_indices = torch.randint(0, 16, (rows, in_features), device=device, dtype=torch.uint8)
    weight_indices = torch.randint(
        0, 16, (out_features, in_features), device=device, dtype=torch.uint8
    )
    packed_activations = (
        activation_indices[:, 0::2] | (activation_indices[:, 1::2] << 4)
    ).contiguous()
    row_major_weights = (weight_indices[:, 0::2] | (weight_indices[:, 1::2] << 4)).contiguous()
    packed_weights = row_major_weights.T.contiguous() if weight_k_major else row_major_weights
    codes = torch.tensor(
        [-104, -79, -62, -48, -36, -25, -15, -5, 5, 15, 25, 36, 48, 62, 79, 104],
        device=device,
        dtype=torch.int8,
    )
    token_norms = torch.linspace(0.5, 1.0, rows, device=device)
    row_norms = torch.linspace(0.5, 1.5, out_features, device=device, dtype=torch.bfloat16)
    activation_scale = 0.005
    weight_scale = 0.005

    kwargs = {
        "activation_scale": activation_scale,
        "weight_scale": weight_scale,
        "out_features": out_features,
        "in_features": in_features,
        "tile_m": tile_m,
        "tile_n": tile_n,
    }
    sync = matmul_packed_w4a4_int8(
        packed_activations,
        packed_weights,
        token_norms,
        row_norms,
        codes,
        codes,
        async_packed=False,
        weight_k_major=weight_k_major,
        **kwargs,
    )
    asynchronous = matmul_packed_w4a4_int8(
        packed_activations,
        packed_weights,
        token_norms,
        row_norms,
        codes,
        codes,
        async_packed=True,
        weight_k_major=weight_k_major,
        **kwargs,
    )

    assert torch.equal(asynchronous, sync)

    activation_values = codes[activation_indices.long()].float()
    weight_values = codes[weight_indices.long()].float()
    reference = activation_values @ weight_values.T
    reference *= token_norms[:, None]
    reference *= row_norms.float()[None, :]
    reference *= activation_scale * weight_scale

    assert torch.allclose(asynchronous.float(), reference, atol=0.25, rtol=1e-2)


@pytest.mark.parametrize(("dim", "threads"), [(512, 128), (4096, 256), (16384, 512)])
def test_quantize_activations_packed_w4_matches_torch_reference(
    dim: int,
    threads: int,
) -> None:
    device = _cuda_device()
    _skip_too_wide_a_row(dim)
    rows = 2
    x = torch.zeros((rows, dim), device=device, dtype=torch.bfloat16)
    x[0, 3] = 1
    x[1, dim - 7] = -1
    permutation = torch.randperm(dim, device=device)
    signs = torch.where(
        torch.arange(dim, device=device) % 2 == 0,
        torch.ones(dim, device=device, dtype=torch.int8),
        -torch.ones(dim, device=device, dtype=torch.int8),
    )
    boundaries = torch.linspace(-0.2, 0.2, 15, device=device)
    eps = 1e-12
    inv_sqrt_block = dim**-0.5

    packed, norms = quantize_activations_packed_w4(
        x,
        permutation,
        signs,
        boundaries,
        eps=eps,
        inv_sqrt_block=inv_sqrt_block,
        threads=threads,
    )

    work = x.float()[:, permutation] * signs.float()
    expected_norms = work.norm(dim=-1)
    work /= expected_norms[:, None] + eps
    width = 1
    while width < dim:
        blocks = work.reshape(rows, -1, width * 2)
        left = blocks[..., :width]
        right = blocks[..., width:]
        work = torch.cat((left + right, left - right), dim=-1).reshape(rows, dim)
        width *= 2
    indices = torch.bucketize(work * inv_sqrt_block, boundaries).to(torch.uint8)
    expected_packed = (indices[:, 0::2] | (indices[:, 1::2] << 4)).contiguous()

    assert torch.equal(packed, expected_packed)
    assert torch.allclose(norms, expected_norms, atol=1e-6, rtol=1e-6)


def test_quantize_activations_packed_w4_accepts_int32_permutation() -> None:
    device = _cuda_device()
    dim = 512
    torch.manual_seed(0)
    x = torch.randn((3, dim), device=device, dtype=torch.bfloat16)
    permutation = torch.randperm(dim, device=device)
    signs = torch.where(
        torch.arange(dim, device=device) % 2 == 0,
        torch.ones(dim, device=device, dtype=torch.int8),
        -torch.ones(dim, device=device, dtype=torch.int8),
    )
    boundaries = torch.linspace(-0.2, 0.2, 15, device=device)

    packed_int64, norms_int64 = quantize_activations_packed_w4(
        x,
        permutation,
        signs,
        boundaries,
        eps=1e-12,
        inv_sqrt_block=dim**-0.5,
        threads=256,
    )
    packed_int32, norms_int32 = quantize_activations_packed_w4(
        x,
        permutation.to(torch.int32),
        signs,
        boundaries,
        eps=1e-12,
        inv_sqrt_block=dim**-0.5,
        threads=256,
    )

    assert torch.equal(packed_int32, packed_int64)
    assert torch.equal(norms_int32, norms_int64)


@pytest.mark.parametrize(("dim", "threads"), [(512, 128), (4096, 256), (16384, 512)])
def test_quantize_activations_int8_matches_packed_codes(
    dim: int,
    threads: int,
) -> None:
    device = _cuda_device()
    _skip_too_wide_a_row(dim)
    x = torch.randn((2, dim), device=device, dtype=torch.bfloat16)
    permutation = torch.randperm(dim, device=device)
    signs = torch.where(
        torch.arange(dim, device=device) % 2 == 0,
        torch.ones(dim, device=device, dtype=torch.int8),
        -torch.ones(dim, device=device, dtype=torch.int8),
    )
    boundaries = torch.linspace(-0.2, 0.2, 15, device=device)
    codes = torch.tensor(
        [-120, -92, -68, -49, -34, -22, -12, -4, 4, 12, 22, 34, 49, 68, 92, 120],
        device=device,
        dtype=torch.int8,
    )
    kwargs = {
        "eps": 1e-12,
        "inv_sqrt_block": dim**-0.5,
        "threads": threads,
    }

    packed, packed_norms = quantize_activations_packed_w4(
        x,
        permutation,
        signs,
        boundaries,
        **kwargs,
    )
    quantized, int8_norms = quantize_activations_int8(
        x,
        permutation,
        signs,
        boundaries,
        codes,
        **kwargs,
    )

    indices = torch.empty((2, dim), device=device, dtype=torch.long)
    indices[:, 0::2] = packed & 15
    indices[:, 1::2] = packed >> 4
    expected = codes[indices]

    assert torch.equal(quantized, expected)
    assert torch.equal(int8_norms, packed_norms)


def test_quantize_activations_int8_matches_blocked_rpbh_reference() -> None:
    device = _cuda_device()
    rows = 2
    dim = 12288
    block_size = 4096
    x = torch.randn((rows, dim), device=device, dtype=torch.bfloat16)
    permutation = torch.randperm(dim, device=device)
    signs = torch.where(
        torch.arange(dim, device=device) % 2 == 0,
        torch.ones(dim, device=device, dtype=torch.int8),
        -torch.ones(dim, device=device, dtype=torch.int8),
    )
    boundaries = torch.linspace(-0.2, 0.2, 15, device=device)
    codes = torch.tensor(
        [-120, -92, -68, -49, -34, -22, -12, -4, 4, 12, 22, 34, 49, 68, 92, 120],
        device=device,
        dtype=torch.int8,
    )

    quantized, norms = quantize_activations_int8(
        x,
        permutation,
        signs,
        boundaries,
        codes,
        eps=1e-12,
        inv_sqrt_block=block_size**-0.5,
        threads=512,
    )

    work = x.float()[:, permutation] * signs.float()
    expected_norms = work.norm(dim=-1)
    work = (work / expected_norms[:, None]).reshape(rows, -1, block_size)
    width = 1
    while width < block_size:
        blocks = work.reshape(rows, -1, width * 2)
        left = blocks[..., :width]
        right = blocks[..., width:]
        work = torch.cat((left + right, left - right), dim=-1).reshape(rows, -1, block_size)
        width *= 2
    indices = torch.bucketize(work.reshape(rows, dim) * (block_size**-0.5), boundaries)
    expected = codes[indices]

    assert torch.equal(quantized, expected)
    assert torch.allclose(norms, expected_norms, atol=1e-5, rtol=1e-6)


def _reference_w4_rotation(x, permutation, signs, *, block, sums, eps):
    """The rotated rows and norms of the kernels, to the bit: the order of the additions counts."""
    work = x.float()[:, permutation] * signs.float()
    # The squares of BF16 and FP16 values are exact in FP32, as in a fused multiply-add.
    squares = (work * work).reshape(len(x), -1, sums)
    total = torch.zeros_like(squares[:, 0])
    for part in squares.unbind(1):
        total = total + part
    while total.shape[1] > 1:
        left, right = total.chunk(2, dim=1)
        total = left + right
    norms = total[:, 0].sqrt()
    work = work * (1.0 / (norms + eps))[:, None]
    width = 1
    while width < block:
        left, right = work.reshape(len(x), -1, 2, width).unbind(2)
        work = torch.stack((left + right, left - right), dim=2)
        width *= 2
    normalization = torch.tensor(block**-0.5, device=x.device, dtype=torch.float32)
    return work.reshape(x.shape) * normalization, norms


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("threads", [128, 256, 512])
@pytest.mark.parametrize("dim", [512, 1024, 2048, 4096, 8192, 12288, 16384])
def test_w4_activation_kernels_match_the_reference_to_the_bit(dim, threads, dtype) -> None:
    device = _cuda_device()
    capability = torch.cuda.get_device_capability(device)
    if (dim == 16384 and capability < (8, 0)) or (dim == 12288 and capability < (7, 0)):
        pytest.skip("a row does not fit into the shared memory of this GPU")
    block = 4096 if dim == 12288 else dim
    generator = torch.Generator(device).manual_seed(dim + threads)
    # The number of rows selects the layout of the kernel.
    x = torch.randn((100, dim), device=device, generator=generator)
    x[1] *= 1e-3
    x[2] = 0
    x = x.to(dtype)
    permutation = torch.randperm(dim, device=device, generator=generator)
    signs = torch.randint(0, 2, (dim,), device=device, generator=generator).to(torch.int8) * 2 - 1
    rotated, norms = _reference_w4_rotation(
        x, permutation, signs, block=block, sums=threads, eps=1e-10
    )
    # Boundaries at rotated values, every other one a step lower: a value that is off in its last
    # bit gets another code.
    boundaries = rotated[0].sort().values[torch.arange(1, 16, device=device) * dim // 16]
    boundaries[::2] = torch.nextafter(boundaries[::2], torch.tensor(-1.0, device=device))
    indices = torch.bucketize(rotated, boundaries)
    codes = torch.arange(-120, 136, 16, device=device, dtype=torch.int8)
    options = {"eps": 1e-10, "inv_sqrt_block": block**-0.5, "threads": threads}

    def shifted(values):
        """The same values one element after an address with the usual alignment."""
        moved = torch.empty(values.numel() + 1, device=device, dtype=values.dtype)
        moved[1:] = values.flatten()
        return moved[1:].reshape(values.shape)

    narrow = permutation.to(torch.int32)
    for rows, inputs in (
        (100, (x, narrow, signs)),
        (100, (x, permutation, signs)),
        (3, (x[:3], narrow, signs)),
        (100, (shifted(x), shifted(narrow), shifted(signs))),
    ):
        quantized, quantized_norms = quantize_activations_int8(
            *inputs, boundaries, codes, **options
        )
        assert torch.equal(quantized, codes[indices[:rows]])
        assert torch.equal(quantized_norms, norms[:rows])
        if block == dim:
            packed, packed_norms = quantize_activations_packed_w4(*inputs, boundaries, **options)
            assert torch.equal(packed & 15, indices[:rows, 0::2])
            assert torch.equal(packed >> 4, indices[:rows, 1::2])
            assert torch.equal(packed_norms, norms[:rows])


def test_large_block_k_does_not_change_the_result() -> None:
    device = _device()
    torch.manual_seed(67)
    x = torch.randn(9, 512, device=device, dtype=torch.float32 if device == "mps" else None)
    if device == "cuda":
        x = x.bfloat16()
    packed = _pack(torch.randint(0, 16, (7, 512), dtype=torch.uint8), 4).to(device)
    centroids = torch.linspace(-1.0, 1.0, 16, device=device)
    args = (x, packed, _row_norms(device, 7), centroids)
    sizes = {"bits": 4, "out_features": 7, "in_features": 512}
    expected = matmul_packed_weight(*args, **sizes, block_k=128)
    actual = matmul_packed_weight(*args, **sizes, block_k=512)
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
