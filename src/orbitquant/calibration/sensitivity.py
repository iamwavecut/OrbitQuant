"""How much the rounding error of every projection changes the output of the model."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch
from torch import nn

__all__ = ["measure_sensitivity"]


def _sampled_likelihood(output: Any, generator: torch.Generator) -> torch.Tensor:
    """Log likelihood of tokens drawn from the model's own next-token distribution."""
    logits = getattr(output, "logits", output)
    if not isinstance(logits, torch.Tensor):
        raise TypeError("the output has no logits; pass `score`")
    log_p = logits.reshape(-1, logits.shape[-1]).float().log_softmax(-1)
    # The generator is on the CPU. A draw there would copy every distribution to it.
    total = log_p.detach().exp().cumsum(-1)
    drawn = torch.rand(len(total), 1, generator=generator, device="cpu").to(total)
    labels = torch.searchsorted(total, drawn * total[:, -1:]).clamp_max(total.shape[-1] - 1)
    return log_p.gather(1, labels).sum()


def measure_sensitivity(
    model: nn.Module,
    names: Sequence[str],
    batches: Iterable[dict[str, Any]],
    *,
    score: Callable[[Any, torch.Generator], torch.Tensor] | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Harm of a relative weight error of 1 in every projection of ``names``, for ``plan_bits``.

    A weight error ``E`` with independent entries of relative energy ``e`` in every row changes the
    log likelihood of an outcome drawn from the model itself by ``sum(G * E)``, where ``G`` is its
    gradient by the weight. To second order the change of the model's output distribution is half
    the variance of that sum. Its mean over ``E`` needs no rounding:
    ``e / 2 * sum(|G_row|^2 * |w_row|^2) / columns``. For a language model it is the KL divergence,
    in nats per batch.

    ``score`` turns the output of ``model(**batch)`` and a random generator into that likelihood.
    The default draws the next token from ``output.logits``. For a model whose output is an image or
    a latent, return the scalar product of the output with random numbers from the generator, which
    measures the squared error of the output instead.

    Every batch is one random draw: many short batches give a more exact mean than a few long ones.
    The weights are not changed. The model must fit on its device together with one backward pass
    and the gradients of these weights."""
    score = _sampled_likelihood if score is None else score
    weights = [model.get_submodule(name).weight for name in names]
    rows = [weight.detach().float().square().sum(1) / weight.shape[1] for weight in weights]
    harm = dict.fromkeys(names, 0.0)
    training = [(module, module.training) for module in model.modules()]
    needed = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    generator, count = torch.Generator().manual_seed(seed), 0
    try:
        model.eval()
        for parameter, _ in needed:
            parameter.requires_grad_(False)
        for weight in weights:
            weight.requires_grad_(True)
        for batch in batches:
            with torch.enable_grad():
                value = score(model(**batch), generator)
            gradients = torch.autograd.grad(value, weights, allow_unused=True)
            for name, energy, gradient in zip(names, rows, gradients, strict=True):
                if gradient is not None:
                    harm[name] += (gradient.float().square().sum(1) @ energy).item() / 2
            del value, gradients
            count += 1
    finally:
        for parameter, flag in needed:
            parameter.requires_grad_(flag)
        for module, flag in training:
            module.training = flag
    if not count:
        raise ValueError("no batches")
    result = {name: value / count for name, value in harm.items()}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("the gradient is not finite; use a wider dtype")
    return result
