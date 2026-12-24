from __future__ import annotations

from typing import Any

from orbitquant.config import OrbitQuantConfig

_RECIPES: dict[str, tuple[int, int]] = {
    "w2a3": (2, 3),
    "w2a4": (2, 4),
    "w3a3": (3, 3),
    "w4a4": (4, 4),
    "w4a6": (4, 6),
    "w4a8": (4, 8),
}
# Recipe fields beyond the bit widths. W4A8 uses per-token absmax INT8
# activations: every fast CUDA path is an INT8 GEMM, so 8-bit activations cost
# no GEMM time over 4-bit ones.
_RECIPE_FIELDS: dict[str, dict[str, Any]] = {
    "w4a8": {"activation_quantizer": "absmax_int8"},
}


# The paper's method (arXiv 2607.02461) where the defaults go beyond it: one RPBH round,
# Lloyd-Max weight and activation codes at every width, no output gain correction.
PAPER_FIELDS: dict[str, Any] = {
    "rotation_rounds": 1,
    "activation_quantizer": "lloyd_max",
    "weight_quantizer": "lloyd_max",
    "output_gain_correction": False,
}


def recipe(name: str, *, paper: bool = False, **overrides: Any) -> OrbitQuantConfig:
    """Create a universal OrbitQuant config from a named bit profile.

    The defaults include the measured improvements over the paper; ``paper=True`` gives the
    paper's method as the baseline to compare against. The known models have policies of their
    own: ``target_policy="auto"`` selects them. At W2 the boundary blocks use W4 under every
    policy; ``lowbit_boundary_protection=0`` gives the paper's uniform width."""

    normalized_name = name.lower().replace("-", "")
    try:
        weight_bits, activation_bits = _RECIPES[normalized_name]
    except KeyError as exc:
        raise ValueError(f"unknown recipe {name!r}; choose one of {sorted(_RECIPES)}") from exc
    values = {
        "weight_bits": weight_bits,
        "activation_bits": activation_bits,
        "target_policy": "universal",
        **(PAPER_FIELDS if paper else _RECIPE_FIELDS.get(normalized_name, {})),
    }
    values.update(overrides)
    return OrbitQuantConfig(**values)


__all__ = ["PAPER_FIELDS", "recipe"]
