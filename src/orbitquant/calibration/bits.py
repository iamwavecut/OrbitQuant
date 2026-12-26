"""Weight widths under one size limit."""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence

from orbitquant.codebooks.stq import GAUSSIAN_NMSE, STQ_INT8_BITS

__all__ = ["expected_error", "plan_bits"]


def plan_bits(
    cost: Mapping[str, float],
    sizes: Mapping[str, int],
    *,
    mean_bits: float,
    widths: Sequence[int | float] = STQ_INT8_BITS,
    groups: Sequence[Sequence[str]] = (),
    error: Mapping[int | float, float] = GAUSSIAN_NMSE,
    lowest_share: float = 1.0,
) -> dict[str, int | float]:
    """Width of every projection with the lowest expected error at ``mean_bits`` per weight.

    ``cost`` is the harm of a projection per unit of relative weight error, as
    ``measure_sensitivity`` returns it, and ``sizes`` its number of weights. ``error`` is the
    relative weight error of a width, by default that of STQ tiles. Projections of one group get
    one width, which fused blocks need. The mean is a limit: no plan is larger. ``widths`` may also
    have 1.5, 1.75 and 2.5 bits, for a model that does not need the INT8 products.

    ``lowest_share`` is the largest part of all weights that may get the smallest width. A plan
    without it harms inputs of a kind that ``cost`` was not measured on more than equal widths
    do."""
    widths = sorted(widths)
    if not widths or mean_bits < widths[0]:
        raise ValueError(f"mean_bits={mean_bits} is below the smallest width of {widths}")
    if not 0 <= lowest_share <= 1:
        raise ValueError("lowest_share must be between 0 and 1")
    if cost.keys() != sizes.keys():
        raise ValueError("cost and sizes name different projections")
    falls = [
        (error[low] - error[high]) / (high - low)
        for low, high in zip(widths, widths[1:], strict=False)
    ]
    if any(later > earlier for earlier, later in zip(falls, falls[1:], strict=False)):
        raise ValueError("the error must fall more slowly with every further bit")
    grouped = {name for group in groups for name in group}
    if len(grouped) != sum(map(len, groups)) or not grouped <= cost.keys():
        raise ValueError("groups repeat a projection or name one without a cost")
    units = [*map(tuple, groups), *((name,) for name in cost if name not in grouped)]
    size = [sum(sizes[name] for name in unit) for unit in units]
    harm = [sum(cost[name] for name in unit) for unit in units]
    if any(not value >= 0 for value in harm) or any(value <= 0 for value in size):
        raise ValueError("costs must not be negative and sizes must be positive")

    level = [0] * len(units)
    budget = (mean_bits - widths[0]) * sum(size)
    # The step that saves the most error per stored bit comes first. Because the error falls more
    # slowly with every step, the steps of one unit come in order.
    steps = [(-harm[i] * falls[0] / size[i], i) for i in range(len(units))] if falls else []
    heapq.heapify(steps)
    lowest, limit = sum(size), lowest_share * sum(size) * (1 + 1e-9)
    while steps and lowest > limit:
        _, i = heapq.heappop(steps)  # the first steps of the units, the most useful one first
        price = (widths[1] - widths[0]) * size[i]
        if price > budget * (1 + 1e-9):
            continue  # a smaller unit may still fit
        level[i] = 1
        lowest -= size[i]
        budget -= price
    if lowest > limit:
        raise ValueError(f"no plan of {mean_bits} bits found for lowest_share={lowest_share}")
    if len(falls) > 1:
        for i in (i for i, step in enumerate(level) if step):
            heapq.heappush(steps, (-harm[i] * falls[1] / size[i], i))
    while steps:
        _, i = heapq.heappop(steps)
        price = (widths[level[i] + 1] - widths[level[i]]) * size[i]
        if price > budget * (1 + 1e-9):
            continue  # a smaller unit may still fit
        budget -= price
        level[i] += 1
        if level[i] < len(falls):
            heapq.heappush(steps, (-harm[i] * falls[level[i]] / size[i], i))
    return {name: widths[level[i]] for i, unit in enumerate(units) for name in unit}


def expected_error(
    cost: Mapping[str, float],
    module_bits: Mapping[str, int | float],
    *,
    error: Mapping[int | float, float] = GAUSSIAN_NMSE,
) -> float:
    """What ``plan_bits`` minimizes: the sum of ``cost`` times the relative weight error. Judge a
    plan with costs of other data than it was made from."""
    return sum(value * error[module_bits[name]] for name, value in cost.items())
