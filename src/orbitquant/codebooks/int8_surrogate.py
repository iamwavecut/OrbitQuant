"""INT8 codes that stand for the centroids of a codebook in the INT8 products."""

from __future__ import annotations

import torch

_CACHE: dict[tuple[float, ...], tuple[torch.Tensor, float]] = {}


def fit_int8_centroid_surrogate(centroids: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Fit a symmetric INT8 scale without changing the low-bit centroid indices.

    Accepts any power-of-two codebook that fits the INT8 code range: 4 (W2),
    8 (W3), 16 (W4), or 64 (W6) centroids. The fused kernels index the code
    table with masked packed indices, so only the first ``2**bits`` entries
    are ever read.
    """
    values = centroids.detach().to(device="cpu", dtype=torch.float64).flatten()
    levels = values.numel()
    if levels not in (4, 8, 16, 64):
        raise ValueError(
            "the INT8 centroid surrogate requires 4, 8, 16, or 64 centroids; "
            f"got {levels}"
        )
    cache_key = tuple(float(value) for value in values)
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached[0].clone(), cached[1]
    max_abs = float(values.abs().max())
    if max_abs == 0.0:
        result = (torch.zeros(levels, dtype=torch.int8), 1.0)
        _CACHE[cache_key] = result
        return result[0].clone(), result[1]
    base_scale = max_abs / 127.0
    candidate_scales = base_scale * torch.linspace(0.5, 2.0, 3001, dtype=torch.float64)
    candidate_codes = torch.round(values[None, :] / candidate_scales[:, None]).clamp(-127, 127)
    errors = (candidate_codes * candidate_scales[:, None] - values[None, :]).square().mean(dim=1)
    best = int(errors.argmin())
    result = (candidate_codes[best].to(torch.int8), float(candidate_scales[best]))
    _CACHE[cache_key] = result
    return result[0].clone(), result[1]
