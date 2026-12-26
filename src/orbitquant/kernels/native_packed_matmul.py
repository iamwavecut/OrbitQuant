from __future__ import annotations

import platform
import sys
from functools import cache
from typing import Any

import torch
import torch.nn.functional as F

from orbitquant.codebooks import LloydMaxCodebook
from orbitquant.codebooks.stq import packed_bytes
from orbitquant.kernels import native_ops, provision

_DEVICE_TYPES = ("cpu", "cuda", "mps")
# The provider of each device type that was asked for.
_KERNELS: dict[str, Any] = {}


def _load_importable_packed_matmul_kernel() -> Any | None:
    """The separate package of OrbitQuant 0.19 and older: it still serves PyTorch before 2.10."""
    try:
        import orbitquant_packed_matmul
    except Exception:
        return None
    return orbitquant_packed_matmul


def _native_unavailable_detail() -> str:
    details = [f"{name}: {provision.library_detail(name)}" for name in provision.BACKENDS]
    return "; ".join(details)


def _package_supports(package: Any, device_type: str) -> bool:
    supports_device = getattr(package, "supports_device", None)
    if callable(supports_device):
        return bool(supports_device(device_type))
    # Packages built before CPU support had no such function. They were for CUDA or Metal only.
    return device_type in {"cuda", "mps"}


def _find_kernel(device_type: str) -> Any | None:
    """The kernels for one device type. The others are not touched: asking about CUDA creates a
    CUDA context, which work on the CPU must not do."""
    if device_type not in _DEVICE_TYPES:
        raise ValueError(f"unknown device type {device_type!r}")
    if device_type not in _KERNELS:
        kernel = native_ops if native_ops.supports_device(device_type) else None
        if kernel is None:
            package = _load_importable_packed_matmul_kernel()
            if package is not None and _package_supports(package, device_type):
                kernel = package
        _KERNELS[device_type] = kernel
    return _KERNELS[device_type]


def load_native_packed_matmul_kernel(device_type: str) -> Any:
    kernel = _find_kernel(device_type)
    if kernel is None:
        raise RuntimeError(
            f"OrbitQuant has no native {device_type.upper()} kernels here "
            f"({_native_unavailable_detail()}). runtime_mode='dequant_bf16' works without them."
        )
    return kernel


def native_packed_matmul_device_available(device_type: str) -> bool:
    return _find_kernel(device_type) is not None


def native_cpu_activation_available() -> bool:
    kernel = _find_kernel("cpu")
    supports_cpu_activation = getattr(kernel, "supports_cpu_activation", None)
    return callable(supports_cpu_activation) and bool(supports_cpu_activation())


def native_cpu_adaln_available() -> bool:
    kernel = _find_kernel("cpu")
    supports_cpu_adaln = getattr(kernel, "supports_cpu_adaln", None)
    return callable(supports_cpu_adaln) and bool(supports_cpu_adaln())


def quantize_activations_with_native_cpu_kernel(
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
    kernel = load_native_packed_matmul_kernel("cpu")
    operation = getattr(kernel, "quantize_activations_cpu", None)
    if not callable(operation) or not native_cpu_activation_available():
        raise RuntimeError(
            "the loaded native library does not provide the CPU "
            "activation pipeline. Install a current OrbitQuant wheel or use the reference "
            "activation backend."
        )
    return operation(
        x,
        permutation,
        signs,
        centroids,
        boundaries,
        eps=eps,
        inv_sqrt_block=inv_sqrt_block,
        block_size=block_size,
    )


def matmul_packed_adaln_int4_with_native_cpu_kernel(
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
    kernel = load_native_packed_matmul_kernel("cpu")
    operation = getattr(kernel, "matmul_packed_adaln_int4_cpu", None)
    if not callable(operation) or not native_cpu_adaln_available():
        raise RuntimeError(
            "the loaded native library does not provide the CPU "
            "AdaLN INT4 group kernel. Install a current OrbitQuant wheel or use "
            "runtime_mode='dequant_bf16'."
        )
    return operation(
        x,
        packed_weight,
        scales,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        bias=bias,
    )


def native_stq_available(device_type: str = "cpu") -> bool:
    """Whether the native kernels decode STQ tiles on the device type (the CPU ones also encode)."""
    if device_type == "cuda":
        return native_cuda_operation_available("stq_decode")
    supports_cpu_stq = getattr(_find_kernel("cpu"), "supports_cpu_stq", None)
    return device_type == "cpu" and callable(supports_cpu_stq) and bool(supports_cpu_stq())


def encode_stq_with_native_kernel(weight: torch.Tensor, *, bits: int | float) -> torch.Tensor:
    """``orbitquant.trellis.encode_stq`` on the CPU."""
    kernel = load_native_packed_matmul_kernel("cpu")
    return kernel.stq_encode_cpu(weight.to(torch.float32).contiguous(), bits)


def decode_stq_with_native_kernel(
    packed: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    bits: int | float,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Packed STQ tiles on the CPU or a CUDA device -> ``[out, in]`` weights, each row times its
    scale."""
    kernel = load_native_packed_matmul_kernel(packed.device.type)
    decode = kernel.stq_decode if packed.is_cuda else kernel.stq_decode_cpu
    return decode(
        packed.contiguous(), row_scales.contiguous(), out_features, in_features, bits, dtype
    )


def native_cuda_operation_available(name: str) -> bool:
    kernel = _find_kernel("cuda")
    return callable(getattr(kernel, name, None))


# Up to this many rows the CPU library multiplies by STQ tiles without decoding a band of outputs
# first. The CUDA library does it for more, see native_stq_product_available.
STQ_DIRECT_ROWS = 8
# Up to this many rows the product of the CUDA library, which decodes the tiles once for every 256
# rows, is faster than decoding the whole weight for the Triton GEMM (RTX 4060 Ti).
STQ_NATIVE_ROWS = 768
# Up to this many rows the CUDA library is faster than the dense FP16 product on V100. With absmax
# INT8 activations it is faster for any number of rows. Only 2, 3 and 4 bits have FP16 kernels for
# Volta in the library; half as many rows of the other widths are the limit.
STQ_VOLTA_FP16_ROWS = 256


def has_low_precision_tensor_cores(device: torch.device) -> bool:
    """NVIDIA GPUs multiply both INT8 and BF16 on tensor cores from compute capability 8.0 on."""
    return torch.cuda.get_device_capability(device)[0] >= 8


def native_stq_product_available(rows: int, device: torch.device) -> bool:
    """Whether the CUDA library multiplies this many rows of activations by STQ tiles."""
    return native_cuda_operation_available("matmul_stq") and (
        rows <= STQ_DIRECT_ROWS or torch.cuda.get_device_capability(device) >= (7, 0)
    )


def dense_stq_product_is_faster(
    rows: int, dtype: torch.dtype, absmax: bool, device: torch.device, bits: int | float
) -> bool:
    """Whether PyTorch decodes STQ tiles and multiplies by the dense weight in less time than the
    CUDA library multiplies by the tiles. Never on GPUs with tensor cores for INT8 (Turing)."""
    if rows <= STQ_DIRECT_ROWS:
        return False
    capability = torch.cuda.get_device_capability(device)
    if capability >= (7, 5):
        return False
    if capability < (7, 0):
        return True
    # Volta multiplies only FP16 on tensor cores, and PyTorch multiplies BF16 and FP32 without them.
    limit = STQ_VOLTA_FP16_ROWS if bits in (2, 3, 4) else STQ_VOLTA_FP16_ROWS // 2
    return dtype == torch.float16 and not absmax and rows > limit


def native_rotation_available(dim: int, block: int, device: torch.device) -> bool:
    """Whether the CUDA library quantizes activations of this width in the RPBH basis."""
    return native_cuda_operation_available("rpbh_quantize") and native_ops.rpbh_supports(
        dim, block, device
    )


@cache
def _cpu_multiplies_bf16() -> bool:
    """Whether PyTorch multiplies BF16 matrices with BF16 instructions of this CPU."""
    # On Windows, BF16 products of PyTorch 2.16 crash on processors with AMX.
    if sys.platform == "win32" or not torch.backends.mkldnn.is_available():
        return False
    if platform.machine() == "x86_64":
        checks = [
            (torch.cpu, "_is_avx512_bf16_supported"),
            (torch.cpu, "_is_amx_tile_supported"),
        ]
    else:
        checks = [(torch.ops.mkldnn, "_is_mkldnn_bf16_supported")]
    # The names are private. Without them the product takes FP32, which is correct but slower.
    return any(getattr(owner, name, bool)() for owner, name in checks)


def matmul_stq_with_native_cpu_kernel(
    x: torch.Tensor,
    packed: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    bits: int | float,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x [..., in]`` times the weights of ``decode_stq_with_native_kernel``."""
    kernel = load_native_packed_matmul_kernel("cpu")
    rows = x.reshape(-1, x.shape[-1])
    out_features, in_features = len(row_scales), x.shape[-1]
    if 0 < len(rows) <= STQ_DIRECT_ROWS:
        output = kernel.matmul_stq_rows_cpu(rows, packed, row_scales, out_features, bits, bias)
        return output.reshape(*x.shape[:-1], out_features)
    # Decode a band of outputs at a time: it stays in the cache, and so does the memory it takes.
    # Without BF16 instructions a BF16 product takes several times longer than an FP32 one.
    dtype = x.dtype if x.dtype == torch.bfloat16 and _cpu_multiplies_bf16() else torch.float32
    rows = rows.to(dtype)
    output = torch.empty((len(rows), out_features), dtype=x.dtype, device="cpu")
    flat, band = packed.reshape(-1), 16 * max(16, torch.get_num_threads())
    band_bytes = packed_bytes(band * in_features, bits)
    for index, first in enumerate(range(0, out_features, band)):
        outputs = slice(first, first + band)
        scales = row_scales[outputs]
        tiles = flat[index * band_bytes : (index + 1) * band_bytes]
        weight = kernel.stq_decode_cpu(tiles, scales, len(scales), in_features, bits, dtype)
        offsets = None if bias is None else bias[outputs].to(dtype)
        output[:, outputs] = F.linear(rows, weight, offsets).to(x.dtype)
    return output.reshape(*x.shape[:-1], out_features)


def matmul_stq_with_native_cuda_kernel(
    codes: torch.Tensor,
    token_scales: torch.Tensor,
    packed: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    bits: int | float,
    scale: float,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return load_native_packed_matmul_kernel("cuda").matmul_stq(
        codes,
        token_scales,
        packed,
        row_scales,
        bits=bits,
        scale=scale,
        bias=bias,
        output_dtype=output_dtype,
    )


def native_packed_w4a4_available() -> bool:
    return native_cuda_operation_available("matmul_packed_w4a4_int8")


def native_packed_w4_activation_available() -> bool:
    return native_cuda_operation_available("quantize_activations_packed_w4")


def native_int8_activation_available() -> bool:
    return native_cuda_operation_available("quantize_activations_int8")


def matmul_packed_weight_with_native_kernel(
    x: torch.Tensor,
    packed_weight_indices: torch.Tensor,
    row_norms: torch.Tensor,
    codebook: LloydMaxCodebook | torch.Tensor,
    *,
    bits: int,
    out_features: int,
    in_features: int,
    bias: torch.Tensor | None = None,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 128,
) -> torch.Tensor:
    if x.device.type not in {"cpu", "cuda", "mps"}:
        raise RuntimeError(
            "native_packed_matmul runtime requires CPU, CUDA, or MPS input tensors; "
            f"got {x.device.type}."
        )
    if x.shape[-1] != in_features:
        raise ValueError(f"expected input last dimension {in_features}, got {x.shape[-1]}")

    kernel = load_native_packed_matmul_kernel(x.device.type)
    centroids = codebook if isinstance(codebook, torch.Tensor) else codebook.centroids
    return kernel.matmul_packed_weight(
        x,
        packed_weight_indices,
        row_norms,
        centroids,
        bits=bits,
        out_features=out_features,
        in_features=in_features,
        bias=bias,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
    )


def matmul_packed_w4a4_int8_with_native_kernel(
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
    async_packed: bool = True,
    weight_k_major: bool = False,
) -> torch.Tensor:
    if not packed_activations.is_cuda:
        raise RuntimeError("native packed W4A4 INT8 matmul requires CUDA tensors")
    kernel = load_native_packed_matmul_kernel("cuda")
    operation = getattr(kernel, "matmul_packed_w4a4_int8", None)
    if not callable(operation):
        raise RuntimeError(
            "the loaded native library does not provide matmul_packed_w4a4_int8"
        )
    return operation(
        packed_activations,
        packed_weight_indices,
        token_norms,
        row_norms,
        activation_codes,
        weight_codes,
        activation_scale=activation_scale,
        weight_scale=weight_scale,
        out_features=out_features,
        in_features=in_features,
        bias=bias,
        output_dtype=output_dtype,
        tile_m=tile_m,
        tile_n=tile_n,
        async_packed=async_packed,
        weight_k_major=weight_k_major,
    )


def quantize_activations_packed_w4_with_native_kernel(
    x: torch.Tensor,
    permutation: torch.Tensor,
    signs: torch.Tensor,
    boundaries: torch.Tensor,
    *,
    eps: float,
    inv_sqrt_block: float,
    threads: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_cuda:
        raise RuntimeError("native packed W4 activation quantization requires CUDA tensors")
    kernel = load_native_packed_matmul_kernel("cuda")
    operation = getattr(kernel, "quantize_activations_packed_w4", None)
    if not callable(operation):
        raise RuntimeError(
            "the loaded native library does not provide "
            "quantize_activations_packed_w4"
        )
    return operation(
        x,
        permutation,
        signs,
        boundaries,
        eps=eps,
        inv_sqrt_block=inv_sqrt_block,
        threads=threads,
    )


def quantize_activations_int8_with_native_kernel(
    x: torch.Tensor,
    permutation: torch.Tensor,
    signs: torch.Tensor,
    boundaries: torch.Tensor,
    codes: torch.Tensor,
    *,
    eps: float,
    inv_sqrt_block: float,
    threads: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_cuda:
        raise RuntimeError("native INT8 activation quantization requires CUDA tensors")
    kernel = load_native_packed_matmul_kernel("cuda")
    operation = getattr(kernel, "quantize_activations_int8", None)
    if not callable(operation):
        raise RuntimeError(
            "the loaded native library does not provide "
            "quantize_activations_int8"
        )
    return operation(
        x,
        permutation,
        signs,
        boundaries,
        codes,
        eps=eps,
        inv_sqrt_block=inv_sqrt_block,
        threads=threads,
    )
