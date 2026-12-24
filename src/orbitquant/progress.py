from __future__ import annotations

import sys

import torch
from tqdm.auto import tqdm


def quantization_progress(weights: int, device: torch.device | str | None) -> tqdm:
    """A bar that counts the quantized weights of a model and estimates the remaining time.

    It appears after five seconds, so a small model shows nothing. In a log file it adds a line
    every 30 seconds. ``TQDM_DISABLE=1`` turns it off.
    """
    return tqdm(
        total=weights,
        unit=" weights",
        unit_scale=True,
        desc=f"OrbitQuant on {device or 'cpu'}",
        delay=5,
        mininterval=0.5 if sys.stderr is not None and sys.stderr.isatty() else 30,
        disable=sys.stderr is None,
    )


__all__ = ["quantization_progress"]
