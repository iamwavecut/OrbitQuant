from __future__ import annotations

import os
import sys

import torch
from huggingface_hub.utils import tqdm


def _is_terminal(stream) -> bool:
    try:
        return stream.isatty()
    except (AttributeError, ValueError):  # An object that only collects text; a closed stream.
        return False


def quantization_progress(weights: int, device: torch.device | str | None) -> tqdm:
    """A bar that counts the quantized weights of a model and estimates the remaining time.

    It appears after five seconds, so a small model shows nothing. In a log file it adds a line
    every 30 seconds. ``TQDM_DISABLE=1`` and ``HF_HUB_DISABLE_PROGRESS_BARS=1`` turn it off.
    """
    return tqdm(
        total=weights,
        unit=" weights",
        unit_scale=True,
        desc=f"OrbitQuant on {device or 'cpu'}",
        delay=5,
        mininterval=0.5 if _is_terminal(sys.stderr) else 30,
        disable=sys.stderr is None
        or getattr(sys.stderr, "closed", False)
        or bool(os.environ.get("TQDM_DISABLE")),
    )


__all__ = ["quantization_progress"]
