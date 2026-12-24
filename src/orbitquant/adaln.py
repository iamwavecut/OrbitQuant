from __future__ import annotations

import logging
from functools import cache

import torch
from torch import nn

from orbitquant.config import OrbitQuantConfig
from orbitquant.kernels import current_gpu, dense_product, on_input_gpu
from orbitquant.linear_adapters import canonical_linear_weight, linear_module_spec
from orbitquant.packing import pack_lowbit, unpack_lowbit
from orbitquant.streaming import (
    accelerate_hook_offloads,
    cast_then_move,
    iter_aligned_row_tiles,
    tile_to_device,
)

logger = logging.getLogger("orbitquant")


def _packed_length(value_count: int, bits: int) -> int:
    return (value_count * bits + 7) // 8


def _quantize_adaln_weight_reference(
    weight: torch.Tensor,
    *,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_groups = (weight.shape[1] + group_size - 1) // group_size
    padded = torch.zeros(
        weight.shape[0],
        num_groups * group_size,
        dtype=torch.float32,
        device=weight.device,
    )
    padded[:, : weight.shape[1]] = weight.to(torch.float32)
    grouped = padded.reshape(weight.shape[0], num_groups, group_size)
    scales = grouped.abs().amax(dim=-1).clamp_min(1e-12) / 7.0
    quantized_signed = torch.round(grouped / scales[..., None]).clamp(-8, 7).to(torch.int16)
    quantized_unsigned = (quantized_signed + 8).to(torch.uint8)
    packed = pack_lowbit(quantized_unsigned.flatten(), bits=4, validate=False)
    return packed, scales


# Candidate INT4 scales of adaln_scale="mse": absmax x factor / divisor. Factor 1.0
# with divisor 7 is the absmax / 7 default, so no group gets a larger error.
_MSE_SCALE_FACTORS = tuple(0.6 + 0.025 * step for step in range(23))
_MSE_SCALE_DIVISORS = (7.0, 7.5, 8.0)


def _quantize_adaln_weight_mse(
    weight: torch.Tensor,
    *,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """INT4 codes with the per-group BF16 scale that minimizes the squared weight error."""
    num_groups = (weight.shape[1] + group_size - 1) // group_size
    padded = torch.zeros(
        weight.shape[0],
        num_groups * group_size,
        dtype=torch.float32,
        device=weight.device,
    )
    padded[:, : weight.shape[1]] = weight.to(torch.float32)
    grouped = padded.reshape(weight.shape[0], num_groups, group_size)
    absmax = grouped.abs().amax(dim=-1).clamp_min(1e-12)

    def candidate(factor: float, divisor: float) -> tuple[torch.Tensor, torch.Tensor]:
        # Scales are stored in BF16; codes and errors use the stored value.
        scale = (absmax * (factor / divisor)).to(torch.bfloat16).to(torch.float32)
        scale = scale.clamp_min(1e-12)
        codes = torch.round(grouped / scale[..., None]).clamp(-8, 7)
        error = (codes * scale[..., None] - grouped).square().sum(dim=-1)
        return scale, error

    best_scale, best_error = candidate(1.0, 7.0)
    for divisor in _MSE_SCALE_DIVISORS:
        for factor in _MSE_SCALE_FACTORS:
            scale, error = candidate(factor, divisor)
            better = error < best_error
            best_scale = torch.where(better, scale, best_scale)
            best_error = torch.where(better, error, best_error)
    quantized_signed = torch.round(grouped / best_scale[..., None]).clamp(-8, 7).to(torch.int16)
    quantized_unsigned = (quantized_signed + 8).to(torch.uint8)
    packed = pack_lowbit(quantized_unsigned.flatten(), bits=4, validate=False)
    return packed, best_scale


def _quantize_adaln_weight(
    weight: torch.Tensor,
    *,
    group_size: int,
    scale_method: str = "absmax",
) -> tuple[torch.Tensor, torch.Tensor]:
    if scale_method == "mse":
        return _quantize_adaln_weight_mse(weight, group_size=group_size)
    if weight.device.type == "xpu":
        try:
            from orbitquant.kernels.triton_cuda import quantize_adaln_weight_with_triton
        except Exception as exc:
            raise RuntimeError(
                "XPU AdaLN quantization requires the Intel XPU Triton backend; "
                "use CPU quantization for the reference path"
            ) from exc
        return quantize_adaln_weight_with_triton(weight, group_size=group_size)
    if weight.device.type == "cuda":
        try:
            from orbitquant.kernels.triton_cuda import quantize_adaln_weight_with_triton
        except Exception:
            pass
        else:
            return quantize_adaln_weight_with_triton(weight, group_size=group_size)
    return _quantize_adaln_weight_reference(weight, group_size=group_size)


def _quantize_adaln_weight_bounded(
    weight: torch.Tensor,
    *,
    group_size: int,
    row_tile_size: int,
    quantization_device: torch.device | None = None,
    scale_method: str = "absmax",
    module_name: str = "the weight",
) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.ndim != 2:
        raise ValueError("weight must be a matrix")
    out_features, in_features = weight.shape
    num_groups = (in_features + group_size - 1) // group_size
    padded_values_per_row = num_groups * group_size
    output_device = weight.device
    work_device = output_device if quantization_device is None else quantization_device
    packed = torch.empty(
        _packed_length(out_features * padded_values_per_row, 4),
        dtype=torch.uint8,
        device=output_device,
    )
    scales_output = torch.empty(
        out_features,
        num_groups,
        dtype=torch.bfloat16,
        device=output_device,
    )
    packed_offset = 0
    for row_start, row_end in iter_aligned_row_tiles(
        out_features,
        padded_values_per_row,
        4,
        row_tile_size,
    ):
        tile = tile_to_device(weight[row_start:row_end], work_device)
        if not torch.isfinite(tile).all():
            raise ValueError(
                f"{module_name} has NaN or infinite values in rows {row_start} to {row_end - 1}"
            )
        packed_tile, scales = _quantize_adaln_weight(
            tile, group_size=group_size, scale_method=scale_method
        )
        packed_end = packed_offset + packed_tile.numel()
        packed[packed_offset:packed_end].copy_(packed_tile.to(device=output_device))
        scales_output[row_start:row_end].copy_(
            cast_then_move(scales, output_device, torch.bfloat16)
        )
        packed_offset = packed_end
    if packed_offset != packed.numel():
        raise RuntimeError(
            f"row-tiled packing wrote {packed_offset} bytes, expected {packed.numel()}"
        )
    return packed, scales_output


@cache
def _warn_dense_cuda_weights(reason: str) -> None:
    logger.warning(
        "INT4 AdaLN layers keep a dense BF16 copy of their weights on CUDA, because their kernel "
        "needs Triton: %s",
        reason,
    )


class RTNInt4Linear(nn.Module):
    """Symmetric INT4 round-to-nearest linear used for AdaLN modulation weights."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == "_hf_hook" and accelerate_hook_offloads(self):
            self.clear_dequantized_cache()

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        group_size: int,
        runtime_mode: str,
        module_name: str,
        source_weight_layout: str,
        packed_weight: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.runtime_mode = runtime_mode
        self.module_name = module_name
        self.source_weight_layout = source_weight_layout
        self.num_groups = (in_features + group_size - 1) // group_size
        self.packed_weight = nn.Parameter(packed_weight, requires_grad=False)
        self.scales = nn.Parameter(scales, requires_grad=False)
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        self._dequantized_weight_cache: torch.Tensor | None = None
        self._dequantized_weight_cache_key: tuple[str, torch.dtype] | None = None
        self._bias_cache: tuple[tuple[str, torch.dtype], torch.Tensor] | None = None
        self.last_effective_runtime_mode: str | None = None
        from orbitquant.layers import _compile_registry_register

        self._compile_handle = _compile_registry_register(self)

    def __setstate__(self, state) -> None:
        from orbitquant.layers import _compile_registry_register

        super().__setstate__(state)
        # A copy must not run the weights of the original in a compiled graph.
        self._compile_handle = _compile_registry_register(self)

    def _load_from_state_dict(self, *args) -> None:
        super()._load_from_state_dict(*args)
        self._bias_cache = None
        self.clear_dequantized_cache()

    def _bias_for(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if self.bias is None:
            return None
        if self.bias.device == device and self.bias.dtype == dtype:
            return self.bias
        key = (str(device), dtype)
        if self._bias_cache is not None and self._bias_cache[0] == key:
            return self._bias_cache[1]
        value = cast_then_move(self.bias, device, dtype)
        self._bias_cache = (key, value)
        return value

    def clear_dequantized_cache(self) -> None:
        self._dequantized_weight_cache = None
        self._dequantized_weight_cache_key = None

    def _remember_dequantized_weight(
        self,
        weight: torch.Tensor,
        cache_key: tuple[str, torch.dtype],
    ) -> torch.Tensor:
        if not accelerate_hook_offloads(self):
            self._dequantized_weight_cache = weight.detach()
            self._dequantized_weight_cache_key = cache_key
        return weight

    @classmethod
    def from_linear(
        cls,
        layer: nn.Module,
        *,
        config: OrbitQuantConfig,
        module_name: str,
        quantization_device: torch.device | None = None,
    ) -> RTNInt4Linear:
        spec = linear_module_spec(layer)
        if spec is None:
            raise TypeError(f"no OrbitQuant linear adapter registered for {type(layer).__name__}")
        weight = canonical_linear_weight(layer).detach()
        source_bias = getattr(layer, "bias", None)
        bias = None if source_bias is None else source_bias.detach()
        return cls.from_weight(
            weight,
            bias=bias,
            in_features=spec.in_features,
            out_features=spec.out_features,
            source_weight_layout=spec.weight_layout,
            config=config,
            module_name=module_name,
            quantization_device=quantization_device,
        )

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None,
        in_features: int,
        out_features: int,
        source_weight_layout: str,
        config: OrbitQuantConfig,
        module_name: str,
        quantization_device: torch.device | None = None,
    ) -> RTNInt4Linear:
        expected_shape = (out_features, in_features)
        if tuple(weight.shape) != expected_shape:
            raise ValueError(
                f"expected canonical weight shape {expected_shape}, got {tuple(weight.shape)}"
            )
        group_size = config.adaln_group_size
        with current_gpu(quantization_device or weight.device):
            packed, scales = _quantize_adaln_weight_bounded(
                weight,
                group_size=group_size,
                row_tile_size=config.weight_row_tile_size,
                quantization_device=quantization_device,
                scale_method=config.adaln_scale,
                module_name=module_name,
            )
        return cls(
            in_features=in_features,
            out_features=out_features,
            group_size=group_size,
            runtime_mode=config.runtime_mode,
            module_name=module_name,
            source_weight_layout=source_weight_layout,
            packed_weight=packed,
            scales=scales,
            bias=bias,
        )

    @classmethod
    def empty_from_linear(
        cls,
        layer: nn.Module,
        *,
        config: OrbitQuantConfig,
        module_name: str,
    ) -> RTNInt4Linear:
        spec = linear_module_spec(layer)
        if spec is None:
            raise TypeError(f"no OrbitQuant linear adapter registered for {type(layer).__name__}")
        group_size = config.adaln_group_size
        num_groups = (spec.in_features + group_size - 1) // group_size
        packed = torch.empty(
            _packed_length(spec.out_features * num_groups * group_size, 4),
            dtype=torch.uint8,
            device=layer.weight.device,
        )
        scales = torch.empty(
            spec.out_features, num_groups, dtype=torch.bfloat16, device=layer.weight.device
        )
        source_bias = getattr(layer, "bias", None)
        bias = None
        if source_bias is not None:
            bias = torch.zeros(
                spec.out_features, dtype=source_bias.dtype, device=source_bias.device
            )
        return cls(
            in_features=spec.in_features,
            out_features=spec.out_features,
            group_size=group_size,
            runtime_mode=config.runtime_mode,
            module_name=module_name,
            source_weight_layout=spec.weight_layout,
            packed_weight=packed,
            scales=scales,
            bias=bias,
        )

    def _dequantize_weight(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        cache_key = (str(device), dtype)
        if (
            not accelerate_hook_offloads(self)
            and self._dequantized_weight_cache is not None
            and self._dequantized_weight_cache_key == cache_key
        ):
            return self._dequantized_weight_cache

        if device.type in {"cuda", "xpu"}:
            try:
                from orbitquant.kernels.triton_cuda import dequantize_adaln_weight_with_triton
            except Exception:
                dequantize_adaln_weight_with_triton = None
            if dequantize_adaln_weight_with_triton is not None:
                weight = dequantize_adaln_weight_with_triton(
                    self.packed_weight,
                    self.scales,
                    out_features=self.out_features,
                    in_features=self.in_features,
                    group_size=self.group_size,
                    device=device,
                )
                dequantized = weight.to(dtype=dtype)
                return self._remember_dequantized_weight(dequantized, cache_key)

        total = self.out_features * self.num_groups * self.group_size
        unsigned = unpack_lowbit(self.packed_weight, bits=4, length=total).to(device=device)
        signed = unsigned.to(torch.int16).sub(8).to(torch.float32)
        grouped = signed.reshape(self.out_features, self.num_groups, self.group_size)
        scales = self.scales.to(device=device, dtype=torch.float32)
        weight = (grouped * scales[..., None]).reshape(
            self.out_features, self.num_groups * self.group_size
        )
        weight = weight[:, : self.in_features]
        dequantized = weight.to(device=device, dtype=dtype)
        return self._remember_dequantized_weight(dequantized, cache_key)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return torch.ops.orbitquant.packed_linear_forward(
                x, self._compile_handle, self.out_features, True
            )
        return self._forward_impl(x)

    @on_input_gpu
    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        activation = x.to(torch.bfloat16)
        uses_hip = bool(getattr(torch.version, "hip", None))
        if x.device.type == "xpu":
            if self.runtime_mode == "auto_fused":
                raise RuntimeError(
                    "auto_fused XPU AdaLN dispatch remains experimental until real "
                    "Intel GPU correctness, memory, profiler, and performance proof is "
                    "recorded. For explicit validation, set "
                    "runtime_mode='triton_packed_matmul'. Set "
                    "runtime_mode='dequant_bf16' for the reference/debug path."
                )
            if self.runtime_mode == "native_packed_matmul":
                raise RuntimeError(
                    "native_packed_matmul AdaLN has no XPU kernel. Use "
                    "runtime_mode='triton_packed_matmul' for explicit XPU validation "
                    "or runtime_mode='dequant_bf16' for the reference/debug path."
                )
        if x.device.type == "cuda" and uses_hip:
            if self.runtime_mode == "auto_fused":
                raise RuntimeError(
                    "auto_fused ROCm AdaLN dispatch remains experimental until real "
                    "supported AMD hardware correctness, memory, and performance proof "
                    "is recorded. For explicit validation, set "
                    "runtime_mode='triton_packed_matmul'. Set "
                    "runtime_mode='dequant_bf16' for the reference/debug path."
                )
            if self.runtime_mode == "native_packed_matmul":
                raise RuntimeError(
                    "native_packed_matmul AdaLN currently provides CUDA, not HIP, "
                    "accelerator kernels. Use runtime_mode='triton_packed_matmul' for "
                    "explicit ROCm validation or runtime_mode='dequant_bf16' for the "
                    "reference/debug path."
                )
        if x.device.type in {"cuda", "xpu"} and self.runtime_mode in {
            "auto_fused",
            "native_packed_matmul",
            "triton_packed_matmul",
        }:
            try:
                from orbitquant.kernels.triton_cuda import (
                    matmul_packed_adaln_int4_with_triton,
                )
            except Exception as exc:
                if self.runtime_mode != "auto_fused":
                    backend = (
                        "XPU"
                        if x.device.type == "xpu"
                        else "ROCm"
                        if getattr(torch.version, "hip", None)
                        else "CUDA"
                    )
                    raise RuntimeError(
                        f"{self.runtime_mode} AdaLN on {backend} requires the Triton "
                        "packed INT4 group kernel and will not materialize a full BF16 "
                        "weight. Install the matching PyTorch Triton package or use "
                        "runtime_mode='dequant_bf16'."
                    ) from exc
                _warn_dense_cuda_weights(str(exc))
            else:
                self.last_effective_runtime_mode = "triton_packed_adaln_int4"
                return matmul_packed_adaln_int4_with_triton(
                    activation,
                    self.packed_weight,
                    self.scales,
                    out_features=self.out_features,
                    in_features=self.in_features,
                    group_size=self.group_size,
                    bias=self._bias_for(x.device, torch.bfloat16),
                )
        if x.device.type == "cpu" and self.runtime_mode in {
            "auto_fused",
            "native_packed_matmul",
        }:
            try:
                from orbitquant.kernels.native_packed_matmul import (
                    matmul_packed_adaln_int4_with_native_cpu_kernel,
                    native_cpu_adaln_available,
                )

                native_available = native_cpu_adaln_available()
            except Exception as exc:
                if self.runtime_mode == "native_packed_matmul":
                    raise RuntimeError(
                        "native_packed_matmul AdaLN on CPU requires the native CPU "
                        "library of OrbitQuant; install a platform wheel, run `orbitquant "
                        "kernels-install`, or use runtime_mode='dequant_bf16'."
                    ) from exc
                native_available = False
            if native_available:
                self.last_effective_runtime_mode = "native_packed_adaln_int4"
                return matmul_packed_adaln_int4_with_native_cpu_kernel(
                    activation,
                    self.packed_weight,
                    self.scales,
                    out_features=self.out_features,
                    in_features=self.in_features,
                    group_size=self.group_size,
                    bias=self._bias_for(x.device, torch.bfloat16),
                )
            if self.runtime_mode == "native_packed_matmul":
                raise RuntimeError(
                    "the native CPU library has no packed AdaLN INT4 kernel; "
                    "install a current OrbitQuant wheel or use "
                    "runtime_mode='dequant_bf16'."
                )

        self.last_effective_runtime_mode = "dequant_bf16"
        weight = self._dequantize_weight(device=x.device, dtype=torch.bfloat16)
        bias = self._bias_for(x.device, torch.bfloat16)
        return dense_product(activation, weight, bias)
