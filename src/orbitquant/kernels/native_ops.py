"""Python calls of the native kernels: the CPU and CUDA libraries and the Metal shader.

The libraries bind through the LibTorch stable ABI, so the ones in the installed wheel work with
every PyTorch release from ``provision.TORCH_MINIMUM`` on. The Metal shader is compiled by PyTorch
on first use.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import torch

from orbitquant.codebooks.stq import STQ_BITS, packed_bytes
from orbitquant.kernels import provision

_DEVICE_TYPES = ("cpu", "cuda", "mps")


@cache
def _library_ops(backend: str) -> Any | None:
    """Operators of the ``cpu`` or ``cuda`` library, or None when it is not there."""
    if backend == "cuda" and torch.version.cuda is None:
        return None
    return getattr(torch.ops, f"orbitquant_{backend}") if provision.load_library(backend) else None


def _ops(backend: str) -> Any:
    ops = _library_ops(backend)
    if ops is None:
        raise RuntimeError(
            f"the native {backend.upper()} library of OrbitQuant is not available: "
            f"{provision.library_detail(backend)}"
        )
    return ops


@cache
def _metal_library() -> Any:
    source = provision.kernel_source_root()
    if source is None:
        raise RuntimeError("the Metal kernel source is missing; reinstall orbitquant")
    path = source / "orbitquant_packed_matmul_metal" / "packed_matmul.metal"
    return torch.mps.compile_shader(path.read_text(encoding="utf-8"))


@cache
def supports_device(device_type: str) -> bool:
    """Whether this process can run the packed matmul on the device type."""
    if device_type not in _DEVICE_TYPES:
        raise ValueError(f"unknown device type {device_type!r}")
    if device_type == "mps":
        return torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")
    if device_type == "cuda" and torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()
        if capability < provision.CUDA_MINIMUM_CAPABILITY or _library_ops("cuda") is None:
            return False
        if not _ops("cuda").has_code_for(torch.empty(0, device="cuda")):
            provision.reject_library("cuda", "has no code for compute capability {}.{}; compile it "
                                     "with `orbitquant kernels-install`".format(*capability))
            return False
    return _library_ops(device_type) is not None


def supports_cpu_activation() -> bool:
    return supports_device("cpu")


def supports_cpu_adaln() -> bool:
    return supports_device("cpu")


def supports_cpu_stq() -> bool:
    return supports_device("cpu")


def stq_width(bits: int | float) -> int:
    """The name of an STQ width in the native kernels: its bits, or those of 16 weights if a weight
    has a fraction of a bit."""
    return int(bits) if bits == int(bits) else int(16 * bits)


def stq_encode_cpu(weight: torch.Tensor, bits: int | float) -> torch.Tensor:
    """Unit-variance float32 ``[out, in]`` weights -> packed STQ tiles."""
    if bits not in STQ_BITS or weight.ndim != 2 or any(size % 16 for size in weight.shape):
        raise ValueError(f"no STQ tiles of {bits} bits and {tuple(weight.shape)} weights")
    packed = torch.empty(packed_bytes(weight.numel(), bits), dtype=torch.uint8, device="cpu")
    _ops("cpu").stq_encode_cpu(packed, weight.contiguous(), stq_width(bits))
    return packed


def stq_decode_cpu(
    packed: torch.Tensor,
    row_scales: torch.Tensor,
    out_features: int,
    in_features: int,
    bits: int | float,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Packed STQ tiles -> ``[out, in]`` weights, each row times its scale."""
    out = torch.empty((out_features, in_features), dtype=dtype, device="cpu")
    tiles = packed.reshape(-1).contiguous()
    _ops("cpu").stq_decode_cpu(out, tiles, row_scales.contiguous(), stq_width(bits))
    return out


def matmul_stq_rows_cpu(
    x: torch.Tensor,
    packed: torch.Tensor,
    row_scales: torch.Tensor,
    out_features: int,
    bits: int | float,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x [rows, in]`` times :func:`stq_decode_cpu` weights, without storing them: for few rows."""
    x = x.contiguous()
    out = torch.empty((len(x), out_features), dtype=x.dtype, device="cpu")
    offsets = row_scales if bias is None else bias.to(torch.float32).contiguous()
    tiles = packed.reshape(-1).contiguous()
    _ops("cpu").matmul_stq_rows_cpu(
        out, x, tiles, row_scales.contiguous(), offsets, bias is not None, stq_width(bits)
    )
    return out


def _flat(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` as one contiguous row. The checks are faster than a ``reshape`` without effect."""
    if tensor.dim() == 1 and tensor.is_contiguous():
        return tensor
    return tensor.contiguous().reshape(-1)


def _aligned_tiles(packed: torch.Tensor, alignment: int) -> torch.Tensor:
    """Tiles at an address where the CUDA kernels can read ``alignment`` bytes at once."""
    flat = _flat(packed)
    return flat.clone() if flat.data_ptr() % alignment else flat


def stq_decode(
    packed: torch.Tensor,
    row_scales: torch.Tensor,
    out_features: int,
    in_features: int,
    bits: int | float,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """:func:`stq_decode_cpu` on a CUDA device."""
    out = torch.empty((out_features, in_features), dtype=dtype, device=packed.device)
    scales = row_scales.to(torch.float32).contiguous()
    _ops("cuda").stq_decode(out, _aligned_tiles(packed, 4), scales, stq_width(bits))
    return out


def quantize_activations_cpu(
    x: torch.Tensor,
    permutation: torch.Tensor,
    signs: torch.Tensor,
    centroids: torch.Tensor,
    boundaries: torch.Tensor,
    *,
    eps: float,
    inv_sqrt_block: float,
    block_size: int,
) -> torch.Tensor:
    if x.device.type != "cpu":
        raise RuntimeError("native CPU activation quantization requires CPU tensors")
    if x.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
        raise ValueError("x must be float32, float16, or bfloat16")
    if block_size <= 0 or block_size & (block_size - 1):
        raise ValueError("block_size must be a positive power of two")
    dim = x.shape[-1]
    if dim % block_size != 0:
        raise ValueError("block_size must divide the input dimension")

    original_shape = x.shape
    values = x.contiguous().reshape(-1, dim)
    out = torch.empty_like(values)
    permutation_dtype = torch.int32 if permutation.dtype == torch.int32 else torch.int64
    permutation_values = permutation.to(device="cpu", dtype=permutation_dtype).contiguous()
    sign_values = signs.to(device="cpu", dtype=torch.int8).contiguous()
    centroid_values = centroids.to(device="cpu", dtype=torch.float32).contiguous()
    boundary_values = boundaries.to(device="cpu", dtype=torch.float32).contiguous()
    _ops("cpu").quantize_activations_cpu(
        out,
        values,
        permutation_values,
        sign_values,
        centroid_values,
        boundary_values,
        eps,
        inv_sqrt_block,
        block_size,
    )
    return out.reshape(original_shape)


def _matmul_packed_weight_metal(
    out: torch.Tensor,
    x: torch.Tensor,
    packed: torch.Tensor,
    row_norms: torch.Tensor,
    centroids: torch.Tensor,
    bias: torch.Tensor,
    has_bias: bool,
    bits: int,
    out_features: int,
    in_features: int,
    block_m: int,
    block_n: int,
    block_k: int,
) -> None:
    try:
        name = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat16"}[x.dtype]
    except KeyError as exc:
        raise ValueError(
            "Metal packed matmul supports float32, float16, and bfloat16 inputs"
        ) from exc
    # The shader reads these buffers without bounds checks.
    if packed.numel() < (out_features * in_features * bits + 7) // 8:
        raise ValueError("packed weights are too short")
    if row_norms.numel() != out_features or centroids.numel() < 1 << bits:
        raise ValueError("row_norms or centroids do not match the packed weights")
    if has_bias and bias.numel() != out_features:
        raise ValueError("bias must match out_features")
    rows = x.shape[0]
    if rows == 0 or out_features == 0:
        return

    # Skinny batches take the GEMV path even when the MMA tiles would fit: below 5 rows the
    # 32-row MMA tile wastes most of its work, while the GEMV path reuses each decoded weight
    # segment across the whole batch. From 5 rows up the measured crossover favors the MMA tiles.
    specialized = bits in (2, 3, 4, 6)
    if rows <= 4 and specialized and in_features % 8 == 0:
        name += "_small_rows"
        group = (8 * 32, 1)
        threads = (-(-out_features // 8) * group[0], 1)
    elif (
        x.dtype != torch.float32
        and rows > 1
        and specialized
        and out_features % 32 == 0
        and in_features % 32 == 0
    ):
        group = (128, 1)
        threads = (-(-out_features // 32) * group[0], -(-rows // 32))
    else:
        if x.dtype != torch.float32:
            name += "_scalar"
        group = (min(block_n, 32), min(rows, block_m, 32))
        threads = (out_features, rows)
    getattr(_metal_library(), f"packed_matmul_forward_{name}")(
        out,
        x,
        packed,
        row_norms,
        centroids,
        bias,
        [rows, out_features, in_features, bits, min(block_k, 128), int(has_bias)],
        threads=threads,
        group_size=group,
    )


def matmul_packed_weight(
    x: torch.Tensor,
    packed_weight_indices: torch.Tensor,
    row_norms: torch.Tensor,
    centroids: torch.Tensor,
    *,
    bits: int,
    out_features: int,
    in_features: int,
    bias: torch.Tensor | None = None,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 128,
) -> torch.Tensor:
    if bits <= 0 or bits > 8:
        raise ValueError("bits must be in [1, 8]")
    if x.shape[-1] != in_features:
        raise ValueError(f"expected input last dimension {in_features}, got {x.shape[-1]}")
    if block_m <= 0 or block_n <= 0 or block_k <= 0:
        raise ValueError("packed matmul tile sizes must be positive")

    original_shape = x.shape
    x_2d = x.contiguous().reshape(-1, in_features)
    out = torch.empty((x_2d.shape[0], out_features), device=x.device, dtype=x.dtype)
    packed = packed_weight_indices.to(device=x.device, dtype=torch.uint8).contiguous()
    auxiliary_dtype = torch.bfloat16 if x.device.type == "cuda" else torch.float32
    norms = row_norms.to(device=x.device, dtype=auxiliary_dtype).contiguous()
    centroid_values = centroids.to(device=x.device, dtype=torch.float32).contiguous()
    if bias is None:
        bias_values = torch.empty((1,), device=x.device, dtype=torch.float32)
        has_bias = False
    else:
        bias_dtype = x.dtype if x.device.type == "cuda" else torch.float32
        bias_values = bias.to(device=x.device, dtype=bias_dtype).contiguous()
        has_bias = True

    arguments = (
        out,
        x_2d,
        packed,
        norms,
        centroid_values,
        bias_values,
        has_bias,
        bits,
        out_features,
        in_features,
        block_m,
        block_n,
        block_k,
    )
    if x.device.type == "mps":
        _matmul_packed_weight_metal(*arguments)
    else:
        _ops(x.device.type).matmul_packed_weight(*arguments)
    return out.reshape(*original_shape[:-1], out_features)


def matmul_packed_adaln_int4_cpu(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scales: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_size: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.device.type != "cpu":
        raise RuntimeError("native packed AdaLN requires CPU tensors")
    if x.shape[-1] != in_features:
        raise ValueError(f"expected input last dimension {in_features}, got {x.shape[-1]}")
    if group_size <= 0:
        raise ValueError("group_size must be positive")

    original_shape = x.shape
    x_2d = x.to(dtype=torch.bfloat16).contiguous().reshape(-1, in_features)
    out = torch.empty((x_2d.shape[0], out_features), dtype=torch.bfloat16, device="cpu")
    packed = packed_weight.to(device="cpu", dtype=torch.uint8).contiguous()
    scale_values = scales.to(device="cpu", dtype=torch.float32).contiguous()
    if bias is None:
        bias_values = torch.empty((1,), dtype=torch.float32, device="cpu")
        has_bias = False
    else:
        bias_values = (
            bias.to(device="cpu", dtype=torch.bfloat16).to(dtype=torch.float32).contiguous()
        )
        has_bias = True
    _ops("cpu").matmul_packed_adaln_int4_cpu(
        out,
        x_2d,
        packed,
        scale_values,
        bias_values,
        has_bias,
        out_features,
        in_features,
        group_size,
    )
    return out.reshape(*original_shape[:-1], out_features)


def matmul_packed_w4a4_int8(
    packed_activations: torch.Tensor,
    packed_weight_indices: torch.Tensor,
    token_norms: torch.Tensor,
    row_norms: torch.Tensor,
    activation_codes: torch.Tensor,
    weight_codes: torch.Tensor,
    *,
    activation_scale: float,
    weight_scale: float,
    out_features: int,
    in_features: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
    tile_m: int = 128,
    tile_n: int = 128,
    async_packed: bool = False,
    weight_k_major: bool = False,
) -> torch.Tensor:
    if not packed_activations.is_cuda:
        raise RuntimeError("packed W4A4 INT8 matmul requires CUDA tensors")
    if in_features <= 0 or in_features % 64 != 0:
        raise ValueError("in_features must be positive and divisible by 64")
    if packed_activations.shape[-1] != in_features // 2:
        raise ValueError(
            f"expected packed activation last dimension {in_features // 2}, "
            f"got {packed_activations.shape[-1]}"
        )
    if output_dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError("output_dtype must be float16 or bfloat16")
    if (tile_m, tile_n) not in {(128, 128), (256, 128), (128, 256)}:
        raise ValueError("tile must be 128x128, 256x128, or 128x256")

    original_shape = packed_activations.shape
    activations = (
        packed_activations.to(dtype=torch.uint8).contiguous().reshape(-1, in_features // 2)
    )
    weights = packed_weight_indices.to(device=activations.device, dtype=torch.uint8).contiguous()
    norms = token_norms.to(device=activations.device, dtype=torch.float32).contiguous()
    weight_norms = row_norms.to(device=activations.device, dtype=torch.bfloat16).contiguous()
    activation_code_values = activation_codes.to(
        device=activations.device, dtype=torch.int8
    ).contiguous()
    weight_code_values = weight_codes.to(device=activations.device, dtype=torch.int8).contiguous()
    out = torch.empty(
        (activations.shape[0], out_features),
        device=activations.device,
        dtype=output_dtype,
    )
    if bias is None:
        bias_values = out
        has_bias = False
    else:
        bias_values = bias.to(device=activations.device, dtype=output_dtype).contiguous()
        has_bias = True

    _ops("cuda").matmul_packed_w4a4_int8(
        out,
        activations,
        weights,
        norms,
        weight_norms,
        activation_code_values,
        weight_code_values,
        bias_values,
        has_bias,
        activation_scale,
        weight_scale,
        out_features,
        in_features,
        tile_m,
        tile_n,
        async_packed,
        weight_k_major,
    )
    return out.reshape(*original_shape[:-1], out_features)


def quantize_activations_packed_w4(
    x: torch.Tensor,
    permutation: torch.Tensor,
    signs: torch.Tensor,
    boundaries: torch.Tensor,
    *,
    eps: float = 1e-12,
    inv_sqrt_block: float,
    threads: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_cuda:
        raise RuntimeError("native packed W4 activation quantization requires CUDA tensors")
    if x.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError("x must be float16 or bfloat16")
    dim = x.shape[-1]
    if dim not in {512, 1024, 2048, 4096, 8192, 16384}:
        raise ValueError(
            "native packed W4 activation quantization supports dimensions "
            "512, 1024, 2048, 4096, 8192, and 16384"
        )
    if threads not in {128, 256, 512}:
        raise ValueError("threads must be 128, 256, or 512")
    if permutation.numel() != dim or signs.numel() != dim:
        raise ValueError("permutation and signs must match the input dimension")
    if boundaries.numel() != 15:
        raise ValueError("boundaries must contain 15 values")

    original_shape = x.shape
    values = x.contiguous().reshape(-1, dim)
    packed = torch.empty((values.shape[0], dim // 2), device=x.device, dtype=torch.uint8)
    norms = torch.empty(values.shape[0], device=x.device, dtype=torch.float32)
    permutation_dtype = torch.int32 if permutation.dtype == torch.int32 else torch.int64
    permutation_values = permutation.to(device=x.device, dtype=permutation_dtype).contiguous()
    sign_values = signs.to(device=x.device, dtype=torch.int8).contiguous()
    boundary_values = boundaries.to(device=x.device, dtype=torch.float32).contiguous()
    _ops("cuda").quantize_activations_packed_w4(
        packed,
        norms,
        values,
        permutation_values,
        sign_values,
        boundary_values,
        eps,
        inv_sqrt_block,
        threads,
    )
    return (
        packed.reshape(*original_shape[:-1], dim // 2),
        norms.reshape(original_shape[:-1]),
    )


def quantize_activations_int8(
    x: torch.Tensor,
    permutation: torch.Tensor,
    signs: torch.Tensor,
    boundaries: torch.Tensor,
    codes: torch.Tensor,
    *,
    eps: float = 1e-12,
    inv_sqrt_block: float,
    threads: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_cuda:
        raise RuntimeError("native INT8 activation quantization requires CUDA tensors")
    if x.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError("x must be float16 or bfloat16")
    dim = x.shape[-1]
    if dim not in {512, 1024, 2048, 4096, 8192, 12288, 16384}:
        raise ValueError(
            "native INT8 activation quantization supports dimensions "
            "512, 1024, 2048, 4096, 8192, 12288, and 16384"
        )
    if threads not in {128, 256, 512}:
        raise ValueError("threads must be 128, 256, or 512")
    if permutation.numel() != dim or signs.numel() != dim:
        raise ValueError("permutation and signs must match the input dimension")
    if boundaries.numel() != 15:
        raise ValueError("boundaries must contain 15 values")
    if codes.numel() != 16:
        raise ValueError("codes must contain 16 values")

    original_shape = x.shape
    values = x.contiguous().reshape(-1, dim)
    quantized = torch.empty(values.shape, device=x.device, dtype=torch.int8)
    norms = torch.empty(values.shape[0], device=x.device, dtype=torch.float32)
    permutation_dtype = torch.int32 if permutation.dtype == torch.int32 else torch.int64
    permutation_values = permutation.to(device=x.device, dtype=permutation_dtype).contiguous()
    sign_values = signs.to(device=x.device, dtype=torch.int8).contiguous()
    boundary_values = boundaries.to(device=x.device, dtype=torch.float32).contiguous()
    code_values = codes.to(device=x.device, dtype=torch.int8).contiguous()
    _ops("cuda").quantize_activations_int8(
        quantized,
        norms,
        values,
        permutation_values,
        sign_values,
        boundary_values,
        code_values,
        eps,
        inv_sqrt_block,
        threads,
    )
    return (
        quantized.reshape(*original_shape[:-1], dim),
        norms.reshape(original_shape[:-1]),
    )


def quantize_rows_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row absmax INT8 quantization of a BF16 [rows, K] tensor (K multiple of 4)."""
    if not x.is_cuda:
        raise RuntimeError("native INT8 row quantization requires CUDA tensors")
    if x.dtype != torch.bfloat16:
        raise ValueError("x must be bfloat16")
    original_shape = x.shape
    values = x.contiguous().reshape(-1, original_shape[-1])
    out = torch.empty(values.shape, device=x.device, dtype=torch.int8)
    scales = torch.empty(values.shape[0], device=x.device, dtype=torch.float32)
    _ops("cuda").quantize_rows_int8(out, scales, values)
    return out.reshape(original_shape), scales.reshape(original_shape[:-1])


def matmul_int8_rows(
    x_int8: torch.Tensor,
    x_scales: torch.Tensor,
    weight_int8: torch.Tensor,
    weight_scales: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """INT8 activations [rows, K] x INT8 row-quantized weights [N, K] -> [rows, N] (rows 1..8).

    The epilogue computes float(sum) * (x_scale * weight_scale) (+ bias), matching the
    torch._int_mm based reference bit for bit.
    """
    if not x_int8.is_cuda:
        raise RuntimeError("native INT8 row GEMV requires CUDA tensors")
    if output_dtype not in {torch.bfloat16, torch.float16}:
        raise ValueError("output_dtype must be bfloat16 or float16")
    original_shape = x_int8.shape
    values = x_int8.contiguous().reshape(-1, original_shape[-1])
    n = weight_int8.shape[0]
    out = torch.empty((values.shape[0], n), device=x_int8.device, dtype=output_dtype)
    if bias is None:
        bias_values = out
    else:
        bias_values = bias.to(device=x_int8.device, dtype=output_dtype).contiguous()
    _ops("cuda").matmul_int8_rows(
        out,
        values,
        x_scales.to(device=x_int8.device, dtype=torch.float32).contiguous().reshape(-1),
        weight_int8.contiguous(),
        weight_scales.to(device=x_int8.device, dtype=torch.float32).contiguous(),
        bias_values,
        bias is not None,
    )
    return out.reshape(*original_shape[:-1], n)


def matmul_stq(
    x_int8: torch.Tensor,
    x_scales: torch.Tensor,
    packed: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    bits: int | float,
    scale: float,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """INT8 activations ``[rows, in]`` by STQ tiles of ``[out, in]`` weights, on CUDA.

    Bit for bit what ``matmul_int8_scaled_with_triton`` makes of the decoded INT8 weight. The
    library picks a kernel for the number of rows, the shape of the weight and the GPU.
    """
    (rows, inputs), outputs = x_int8.shape, row_scales.numel()
    out = torch.empty((rows, outputs), device=x_int8.device, dtype=output_dtype)
    # The activations in the order in which the kernels read them: blocks of 8 rows and 64 inputs.
    # One row needs none, and a new tensor, even an empty one, would cost the call microseconds.
    workspace = x_int8
    if rows > 1:
        block = (-(-rows // 8) * 8, -(-inputs // 64) * 64)
        workspace = torch.empty(block, device=x_int8.device, dtype=torch.int8)
    _ops("cuda").matmul_stq(
        out,
        x_int8.contiguous(),
        _flat(x_scales.to(torch.float32)),
        _aligned_tiles(packed, 16),
        _flat(row_scales),
        out if bias is None else bias.to(output_dtype).contiguous(),
        bias is not None,
        workspace,
        scale,
        stq_width(bits),
    )
    return out


def rpbh_supports(dim: int, block: int, device: torch.device) -> bool:
    """Whether the kernels below rotate rows of ``dim`` values in blocks of ``block`` there."""
    return _ops("cuda").rpbh_supports(torch.empty(0, device=device), dim, block)


def rpbh_rotate(
    x: torch.Tensor, permutation: torch.Tensor, signs: torch.Tensor, block_size: int
) -> torch.Tensor:
    """``x [rows, dim]`` in the basis of an RPBH rotation, in the type of ``x``."""
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _ops("cuda").rpbh_rotate(out, x.contiguous(), permutation, signs, block_size)
    return out


def rpbh_quantize(
    x: torch.Tensor,
    permutation: torch.Tensor,
    signs: torch.Tensor,
    block_size: int,
    *,
    boundaries: torch.Tensor | None = None,
    codes: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """INT8 codes of ``x [rows, dim]`` in the basis of an RPBH rotation and one scale per row.

    With a codebook (``boundaries`` and the INT8 ``codes`` of its levels) a scale is the norm of the
    row, without one its largest rotated value divided by 127.
    """
    quantized = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    scales = torch.empty(len(x), device=x.device, dtype=torch.float32)
    if codes is None:
        codes, boundaries = quantized.new_empty(0), scales.new_empty(0)
    _ops("cuda").rpbh_quantize(
        quantized, scales, x.contiguous(), permutation, signs, block_size, boundaries, codes, eps
    )
    return quantized, scales
