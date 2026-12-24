from __future__ import annotations

from typing import Any

import torch

from orbitquant.codebooks import LloydMaxCodebook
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


def encode_stq_with_native_kernel(weight: torch.Tensor, *, bits: int) -> torch.Tensor:
    """``orbitquant.trellis.encode_stq`` on the CPU."""
    kernel = load_native_packed_matmul_kernel("cpu")
    return kernel.stq_encode_cpu(weight.to(torch.float32).contiguous(), bits)


def decode_stq_with_native_kernel(
    packed: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    bits: int,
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


# Up to this many rows the product that reads STQ tiles directly beats decoding the whole weight.
STQ_DIRECT_ROWS = 8


def native_stq_rows_available(rows: int, device_type: str = "cuda") -> bool:
    """Whether the native kernels multiply this many rows of activations by STQ tiles."""
    if not 0 < rows <= STQ_DIRECT_ROWS:
        return False
    if device_type == "cpu":
        return native_stq_available()
    return device_type == "cuda" and native_cuda_operation_available("matmul_stq_rows")


def matmul_stq_rows_with_native_cpu_kernel(
    x: torch.Tensor,
    packed: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    bits: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x [..., in]`` times the weights of ``decode_stq_with_native_kernel``."""
    output = load_native_packed_matmul_kernel("cpu").matmul_stq_rows_cpu(
        x.reshape(-1, x.shape[-1]), packed, row_scales, len(row_scales), bits, bias
    )
    return output.reshape(*x.shape[:-1], -1)


def matmul_stq_rows_with_native_kernel(
    codes: torch.Tensor,
    token_scales: torch.Tensor,
    packed: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    bits: int,
    scale: float,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return load_native_packed_matmul_kernel("cuda").matmul_stq_rows(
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
