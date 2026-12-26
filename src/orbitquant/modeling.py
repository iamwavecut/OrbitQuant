from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from orbitquant.adaln import RTNInt4Linear
from orbitquant.codebooks.lloyd_max import LLOYD_MAX_BITS
from orbitquant.codebooks.stq import TILE, supports_stq
from orbitquant.config import OrbitQuantConfig
from orbitquant.kernels import available_backends
from orbitquant.kernels.cuda_stq import cuda_stq_available
from orbitquant.kernels.mps import mps_metal_available
from orbitquant.layers import OrbitQuantLinear
from orbitquant.linear_adapters import (
    is_linear_module,
    is_unregistered_linear_candidate,
    linear_module_spec,
)
from orbitquant.parallel import map_in_order, quantization_devices
from orbitquant.policies import PolicyDecision, classify_linear_modules, resolve_target_policy
from orbitquant.policies.lowbit_protection import apply_lowbit_protection
from orbitquant.progress import quantization_progress
from orbitquant.trellis import stq_encoder

_TORCH_DTYPE_BY_NAME = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


@dataclass
class QuantizationSummary:
    quantized_modules: list[str] = field(default_factory=list)
    adaln_modules: list[str] = field(default_factory=list)
    skipped_modules: list[str] = field(default_factory=list)
    quantization_device: str = "auto"
    weight_quantization_backend: str = "torch_reference"
    quantization_staging_mode: str = "streaming"
    synchronize_per_module: bool = False
    elapsed_seconds: float = 0.0
    orbitquant_seconds: float = 0.0
    adaln_seconds: float = 0.0
    device_transfer_seconds: float = 0.0
    module_device_transfer_count: int = 0
    source_linear_device_counts: dict[str, int] = field(default_factory=dict)
    quantized_buffer_device_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class QuantizationPrewarmSummary:
    orbitquant_modules: int
    adaln_modules: int
    total_modules: int
    elapsed_seconds: float
    device: str
    dtype: str


def classify_linear_modules_for_quantization(
    model: torch.nn.Module,
    config: OrbitQuantConfig,
    *,
    loading: bool = False,
) -> dict[str, PolicyDecision]:
    """What becomes of every linear module. With ``loading`` the model gets the tensors of a saved
    one, perhaps of its class with a head: the names in ``config.module_bits`` may then differ by
    the prefix of the base model, or belong to a module that this class does not have."""
    decisions = apply_lowbit_protection(
        classify_linear_modules(model, config),
        config,
        target_policy=resolve_target_policy(model, config),
    )
    prefix = str(getattr(model, "base_model_prefix", "") or "") if loading else ""
    for name, bits in config.module_bits.items():
        if loading and name not in decisions:
            others = (name.removeprefix(f"{prefix}."), f"{prefix}.{name}") if prefix else ()
            name = next((other for other in others if other in decisions), None)
            if name is None:
                continue
        if name not in decisions or decisions[name].action != "orbitquant":
            raise ValueError(f"module_bits names {name}, which OrbitQuant does not quantize")
        decisions[name] = dataclasses.replace(decisions[name], weight_bits=bits)
    for name, decision in decisions.items():
        bits = decision.weight_bits or config.weight_bits
        if decision.action != "orbitquant" or bits in LLOYD_MAX_BITS:
            continue
        spec = linear_module_spec(model.get_submodule(name))
        if not supports_stq(bits, spec.out_features, spec.in_features):
            raise ValueError(
                f"{name} has {spec.in_features} inputs and {spec.out_features} outputs, weights of "
                f"{bits} bits need multiples of {TILE}: give it 2, 3, 4, 6 or 8 bits in module_bits"
            )
    return decisions


def inspect_linear_module_policy(
    model: torch.nn.Module,
    config: OrbitQuantConfig,
) -> dict[str, Any]:
    decisions = classify_linear_modules_for_quantization(model, config)
    target_policy = resolve_target_policy(model, config)
    modules: list[dict[str, Any]] = []
    by_action: dict[str, list[str]] = {
        "orbitquant": [],
        "adaln_int4_rtn": [],
        "bf16_skip": [],
    }
    unsupported_linear_modules: list[dict[str, Any]] = []

    for name, module in model.named_modules():
        if not is_unregistered_linear_candidate(module):
            continue
        unsupported_linear_modules.append(
            {
                "name": name,
                "module_type": type(module).__name__,
                "weight_shape": list(module.weight.shape),
            }
        )

    for name, decision in decisions.items():
        module = model.get_submodule(name)
        spec = linear_module_spec(module)
        if spec is None:
            continue
        by_action.setdefault(decision.action, []).append(name)
        modules.append(
            {
                "name": name,
                "action": decision.action,
                "reason": decision.reason,
                "dtype": decision.dtype,
                "module_type": type(module).__name__,
                "adapter": spec.adapter_name,
                "weight_layout": spec.weight_layout,
                "in_features": spec.in_features,
                "out_features": spec.out_features,
                "bias": getattr(module, "bias", None) is not None,
                "weight_bits": (
                    decision.weight_bits or config.weight_bits
                    if decision.action == "orbitquant"
                    else None
                ),
                "weight_dtype": str(module.weight.dtype).removeprefix("torch."),
                "weight_device": str(module.weight.device),
            }
        )

    return {
        "target_policy": target_policy,
        "linear_module_count": len(modules),
        "supported_linear_module_count": len(modules),
        "unsupported_linear_module_count": len(unsupported_linear_modules),
        "unsupported_linear_modules": unsupported_linear_modules,
        "unclassified_modules": [
            name
            for name, decision in decisions.items()
            if decision.reason == "outside known transformer block policy"
        ],
        "action_counts": {action: len(names) for action, names in by_action.items()},
        "quantized_modules": by_action.get("orbitquant", []),
        "adaln_modules": by_action.get("adaln_int4_rtn", []),
        "skipped_modules": by_action.get("bf16_skip", []),
        "modules": modules,
    }


def _parent_and_child(model: torch.nn.Module, module_name: str) -> tuple[torch.nn.Module, str]:
    parts = module_name.split(".")
    parent = model
    for part in parts[:-1]:
        if part.isdigit() and isinstance(parent, torch.nn.ModuleList | torch.nn.Sequential):
            parent = parent[int(part)]
        else:
            parent = getattr(parent, part)
    return parent, parts[-1]


def _set_child(parent: torch.nn.Module, child_name: str, module: torch.nn.Module) -> None:
    if child_name.isdigit() and isinstance(parent, torch.nn.ModuleList | torch.nn.Sequential):
        parent[int(child_name)] = module
    elif isinstance(parent, torch.nn.ModuleDict):
        parent[child_name] = module
    else:
        setattr(parent, child_name, module)


def _apply_dtype_override(module: torch.nn.Module, decision: PolicyDecision) -> None:
    if decision.dtype is None:
        return
    module.to(dtype=_TORCH_DTYPE_BY_NAME[decision.dtype])


def _cuda_quantization_backend() -> str | None:
    """Triton where it is installed; else, on NVIDIA GPUs, PyTorch with the NVRTC-compiled STQ
    search, which also runs on Windows."""
    hip = getattr(torch.version, "hip", None)
    backend = "triton_rocm" if hip else "triton_cuda"
    if available_backends().get(backend, False):
        return backend
    return None if hip or not cuda_stq_available(torch.device("cuda")) else "torch_cuda"


def _auto_quantization_device() -> torch.device:
    """The GPU of this machine that can quantize weights: NVIDIA or AMD, then Apple; else the
    CPU."""
    if torch.cuda.is_available() and _cuda_quantization_backend() is not None:
        return torch.device("cuda")
    if mps_metal_available():
        return torch.device("mps")
    return torch.device("cpu")


def _quantization_device(device: str | torch.device | None) -> torch.device | None:
    if device is None:
        return None
    if device == "auto":
        return _auto_quantization_device()
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA quantization device requested but CUDA is not available")
    if torch_device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS quantization device requested but MPS is not available")
    if torch_device.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            raise RuntimeError("XPU quantization device requested but XPU is not available")
    return torch_device


def _weight_quantization_backend(
    device: torch.device | None, weight_quantizer: str = "lloyd_max", bits: int | float = 4
) -> str:
    """The implementation that finds the codes of the weights, for the artifact metadata."""
    if device is None:
        return "module_device"
    if weight_quantizer == "stq" and device.type in {"cpu", "mps"}:
        return stq_encoder(device, bits)
    if device.type == "cuda":
        backend = _cuda_quantization_backend()
        if backend is None:
            missing = "triton_rocm" if getattr(torch.version, "hip", None) else "triton_cuda"
            raise RuntimeError(
                f"GPU quantization requires the {missing} backend. Install the "
                "matching PyTorch Triton package or use --device cpu for the "
                "reference quantization path."
            )
        return stq_encoder(device, bits) if weight_quantizer == "stq" else backend
    if device.type == "mps":
        return "torch_reference_mps"
    if device.type == "xpu":
        backend = "triton_xpu"
        if not available_backends().get(backend, False):
            raise RuntimeError(
                "XPU quantization requires the triton_xpu backend. Install the "
                "PyTorch XPU wheel with its matching Intel Triton package or use "
                "--device cpu for the reference quantization path."
            )
        return backend
    return "torch_reference"


def _count_tensor_device(summary: QuantizationSummary, tensor: torch.Tensor | None) -> None:
    if tensor is None:
        return
    key = str(tensor.device)
    summary.quantized_buffer_device_counts[key] = (
        summary.quantized_buffer_device_counts.get(key, 0) + 1
    )


def _record_orbitquant_buffers(summary: QuantizationSummary, module: OrbitQuantLinear) -> None:
    _count_tensor_device(summary, module.packed_weight_indices)
    _count_tensor_device(summary, module.row_norms)
    _count_tensor_device(summary, module.debug_weight)
    if module.bias is not None:
        _count_tensor_device(summary, module.bias)


def _record_adaln_buffers(summary: QuantizationSummary, module: RTNInt4Linear) -> None:
    _count_tensor_device(summary, module.packed_weight)
    _count_tensor_device(summary, module.scales)
    if module.bias is not None:
        _count_tensor_device(summary, module.bias)


def _record_source_linear_device(summary: QuantizationSummary, module: torch.nn.Module) -> None:
    key = str(module.weight.device)
    summary.source_linear_device_counts[key] = summary.source_linear_device_counts.get(key, 0) + 1


def _move_module_to_device(
    module: torch.nn.Module,
    target_device: torch.device,
    summary: QuantizationSummary,
    *,
    synchronize: bool,
) -> None:
    if _first_recursive_tensor_device(module) == target_device:
        return
    transfer_started_at = time.perf_counter()
    module.to(device=target_device)
    if synchronize:
        _synchronize_if_needed(target_device)
    summary.device_transfer_seconds += time.perf_counter() - transfer_started_at
    summary.module_device_transfer_count += 1


def quantize_linear_modules(
    model: torch.nn.Module,
    config: OrbitQuantConfig,
    *,
    quantization_device: str | torch.device | None = "auto",
    staging_mode: str = "streaming",
    synchronize_per_module: bool = False,
) -> QuantizationSummary:
    if staging_mode not in {"streaming", "component"}:
        raise ValueError("staging_mode must be 'streaming' or 'component'")

    decisions = classify_linear_modules_for_quantization(model, config)
    target_device = _quantization_device(quantization_device)
    summary = QuantizationSummary(
        quantization_device="preserve" if target_device is None else str(target_device),
        weight_quantization_backend=_weight_quantization_backend(
            target_device, config.weight_quantizer, config.weight_bits
        ),
        quantization_staging_mode=staging_mode,
        synchronize_per_module=synchronize_per_module,
    )
    started_at = time.perf_counter()
    # The Apple GPU works on row tiles and the result stays on the device of its module: a model
    # that ran on the CPU still does. An explicit device moves the modules.
    borrowed_device = None
    if quantization_device == "auto" and target_device.type == "mps":
        borrowed_device, target_device = target_device, None

    weights = 0
    for name, decision in decisions.items():
        module = model.get_submodule(name)
        if is_linear_module(module):
            _record_source_linear_device(summary, module)
            if decision.action in {"orbitquant", "adaln_int4_rtn"}:
                weights += module.weight.numel()
    # Several GPUs work on tiles as well, and then the results move to the target.
    devices = [borrowed_device]
    if staging_mode == "streaming" and not synchronize_per_module and target_device is not None:
        gpus = quantization_devices(target_device, every_gpu=quantization_device == "auto")
        devices = gpus if len(gpus) > 1 else devices
    label = borrowed_device or target_device
    progress = quantization_progress(
        weights, label if len(devices) == 1 else f"{len(devices)} GPUs"
    )

    if target_device is not None and staging_mode == "component":
        _move_module_to_device(
            model, target_device, summary, synchronize=synchronize_per_module
        )

    def quantized(name: str, device: torch.device | None) -> tuple[torch.nn.Module, float]:
        module, decision = model.get_submodule(name), decisions[name]
        if len(devices) == 1 and target_device is not None and staging_mode == "streaming":
            _move_module_to_device(
                module, target_device, summary, synchronize=synchronize_per_module
            )
        module_started_at = time.perf_counter()
        module_config, layer = config, RTNInt4Linear
        if decision.action == "orbitquant":
            layer = OrbitQuantLinear
            if decision.weight_bits is not None and decision.weight_bits != config.weight_bits:
                module_config = dataclasses.replace(config, weight_bits=decision.weight_bits)
        replacement = layer.from_linear(
            module, config=module_config, module_name=name, quantization_device=device
        )
        if synchronize_per_module:
            _synchronize_if_needed(_first_tensor_device(replacement))
        return replacement, time.perf_counter() - module_started_at

    selected = []
    for name, decision in decisions.items():
        module = model.get_submodule(name)
        if not is_linear_module(module):
            continue
        if decision.action in {"orbitquant", "adaln_int4_rtn"}:
            selected.append(name)
        else:
            _apply_dtype_override(module, decision)
            summary.skipped_modules.append(name)
    for name, (replacement, seconds) in map_in_order(quantized, selected, devices):
        if len(devices) > 1:
            _move_module_to_device(replacement, target_device, summary, synchronize=False)
        if decisions[name].action == "orbitquant":
            summary.orbitquant_seconds += seconds
            _record_orbitquant_buffers(summary, replacement)
            summary.quantized_modules.append(name)
        else:
            summary.adaln_seconds += seconds
            _record_adaln_buffers(summary, replacement)
            summary.adaln_modules.append(name)
        progress.update(model.get_submodule(name).weight.numel())
        parent, child_name = _parent_and_child(model, name)
        _set_child(parent, child_name, replacement)

    progress.close()
    if target_device is not None:
        _synchronize_if_needed(target_device)
    summary.elapsed_seconds = time.perf_counter() - started_at
    return summary


def prepare_prequantized_linear_modules(
    model: torch.nn.Module,
    config: OrbitQuantConfig,
) -> QuantizationSummary:
    decisions = classify_linear_modules_for_quantization(model, config, loading=True)
    summary = QuantizationSummary()

    for name, decision in decisions.items():
        module = model.get_submodule(name)
        if not is_linear_module(module):
            continue
        if decision.action == "orbitquant":
            module_config = config
            if decision.weight_bits is not None and decision.weight_bits != config.weight_bits:
                module_config = dataclasses.replace(config, weight_bits=decision.weight_bits)
            replacement = OrbitQuantLinear.empty_from_linear(
                module,
                config=module_config,
                module_name=name,
            )
            parent, child_name = _parent_and_child(model, name)
            _set_child(parent, child_name, replacement)
            summary.quantized_modules.append(name)
        elif decision.action == "adaln_int4_rtn":
            replacement = RTNInt4Linear.empty_from_linear(
                module,
                config=config,
                module_name=name,
            )
            parent, child_name = _parent_and_child(model, name)
            _set_child(parent, child_name, replacement)
            summary.adaln_modules.append(name)
        else:
            _apply_dtype_override(module, decision)
            summary.skipped_modules.append(name)

    return summary


def quantize_model(
    model: torch.nn.Module,
    config: OrbitQuantConfig | None = None,
    *,
    quantization_device: str | torch.device | None = "auto",
    staging_mode: str = "streaming",
    synchronize_per_module: bool = False,
) -> QuantizationSummary:
    """Quantize supported transformer projections and attach serializable metadata."""

    resolved_config = OrbitQuantConfig() if config is None else config
    summary = quantize_linear_modules(
        model,
        resolved_config,
        quantization_device=quantization_device,
        staging_mode=staging_mode,
        synchronize_per_module=synchronize_per_module,
    )
    model.quantization_config = resolved_config
    model.orbitquant_summary = summary
    model_config = getattr(model, "config", None)
    if hasattr(model, "register_to_config"):
        model.register_to_config(quantization_config=resolved_config.to_dict())
    elif model_config is not None:
        model_config.quantization_config = resolved_config.to_dict()
    return summary


def _first_tensor_device(module: torch.nn.Module) -> torch.device:
    for parameter in module.parameters(recurse=False):
        return parameter.device
    for buffer in module.buffers(recurse=False):
        return buffer.device
    return torch.device("cpu")


def _first_recursive_tensor_device(module: torch.nn.Module) -> torch.device:
    for parameter in module.parameters(recurse=True):
        return parameter.device
    for buffer in module.buffers(recurse=True):
        return buffer.device
    return torch.device("cpu")


def _first_floating_tensor_dtype(module: torch.nn.Module) -> torch.dtype:
    for parameter in module.parameters(recurse=False):
        if parameter.is_floating_point():
            return parameter.dtype
    for buffer in module.buffers(recurse=False):
        if buffer.is_floating_point():
            return buffer.dtype
    return torch.bfloat16


def _synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            xpu.synchronize(device)


def prewarm_quantized_linear_modules(
    model: torch.nn.Module,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> QuantizationPrewarmSummary:
    """Prewarm reference dequant caches, skipping auto_fused GPU/MPS modules."""

    target_device = None if device is None else _quantization_device(device)
    started_at = time.perf_counter()
    orbitquant_modules = 0
    adaln_modules = 0
    last_device = target_device or torch.device("cpu")
    last_dtype = dtype or torch.bfloat16
    synced_devices: dict[str, torch.device] = {}

    for module in model.modules():
        if not isinstance(module, OrbitQuantLinear | RTNInt4Linear):
            continue
        module_device = target_device or _first_tensor_device(module)
        module_dtype = dtype or _first_floating_tensor_dtype(module)
        device_key = str(module_device)
        if device_key not in synced_devices:
            _synchronize_if_needed(module_device)
            synced_devices[device_key] = module_device
        if not (
            isinstance(module, OrbitQuantLinear)
            and module.runtime_mode == "auto_fused"
            and module_device.type in {"cuda", "mps", "xpu"}
        ):
            module._dequantize_weight(device=module_device, dtype=module_dtype)
        last_device = module_device
        last_dtype = module_dtype
        if isinstance(module, OrbitQuantLinear):
            orbitquant_modules += 1
        else:
            adaln_modules += 1

    for module_device in synced_devices.values():
        _synchronize_if_needed(module_device)

    elapsed_seconds = time.perf_counter() - started_at
    return QuantizationPrewarmSummary(
        orbitquant_modules=orbitquant_modules,
        adaln_modules=adaln_modules,
        total_modules=orbitquant_modules + adaln_modules,
        elapsed_seconds=elapsed_seconds,
        device=str(last_device),
        dtype=str(last_dtype).removeprefix("torch."),
    )


def _frozen_linear_from_weight(
    *,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    in_features: int,
    out_features: int,
    device: torch.device,
) -> torch.nn.Linear:
    replacement = torch.nn.Linear(
        in_features,
        out_features,
        bias=bias is not None,
        device=device,
        dtype=torch.float32,
    )
    with torch.no_grad():
        replacement.weight.copy_(weight.to(device=device, dtype=torch.float32))
        if bias is not None and replacement.bias is not None:
            replacement.bias.copy_(bias.to(device=device, dtype=torch.float32))
    replacement.requires_grad_(False)
    return replacement


def dequantize_quantized_linear_modules(model: torch.nn.Module) -> torch.nn.Module:
    for name, module in list(model.named_modules()):
        if isinstance(module, OrbitQuantLinear):
            device = _first_tensor_device(module)
            rotated_weight = module._dequantize_weight(device=device, dtype=torch.float32)
            weight = module.rotation.apply_inverse_to_weight(rotated_weight)
            if module.pre_rotation is not None:
                weight = module.pre_rotation.apply_inverse_to_weight(weight)
            if module.outlier_channels is not None:
                channels = module.outlier_channels.to(weight.device)
                weight = weight.index_copy(
                    1, channels, module.outlier_weight.to(weight.device, weight.dtype)
                )
            bias = None if module.bias is None else module.bias.detach()
            replacement = _frozen_linear_from_weight(
                weight=weight,
                bias=bias,
                in_features=module.in_features,
                out_features=module.out_features,
                device=device,
            )
            parent, child_name = _parent_and_child(model, name)
            _set_child(parent, child_name, replacement)
        elif isinstance(module, RTNInt4Linear):
            device = _first_tensor_device(module)
            weight = module._dequantize_weight(device=device, dtype=torch.float32)
            bias = None if module.bias is None else module.bias.detach()
            replacement = _frozen_linear_from_weight(
                weight=weight,
                bias=bias,
                in_features=module.in_features,
                out_features=module.out_features,
                device=device,
            )
            parent, child_name = _parent_and_child(model, name)
            _set_child(parent, child_name, replacement)
    return model
