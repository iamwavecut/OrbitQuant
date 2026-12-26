"""Quantization of activations in the RPBH basis with the kernels of the native CUDA library."""

from __future__ import annotations

import torch

from orbitquant.codebooks import LloydMaxCodebook
from orbitquant.codebooks.int8_surrogate import fit_int8_centroid_surrogate
from orbitquant.kernels import native_ops
from orbitquant.rotations import RPBHRotation


class NativeActivationQuantizer:
    """Rows of activations to INT8, as ``triton_activation.ActivationQuantizer`` does it.

    A call takes ``[rows, dim]`` and returns the codes with one scale per row: the norm of the row,
    or without a codebook its largest rotated value divided by 127. ``scale`` turns a code into a
    centroid. ``pre_rotation`` is the first round of a two-round RPBH.
    """

    def __init__(
        self,
        rotation: RPBHRotation,
        codebook: LloydMaxCodebook | None,
        eps: float,
        device: torch.device,
        pre_rotation: RPBHRotation | None = None,
    ):
        self.rotation = self._tables(rotation, device)
        self.pre_rotation = None if pre_rotation is None else self._tables(pre_rotation, device)
        self.eps = float(eps)
        # Empty tables, made once: a new tensor in every call would cost microseconds.
        self.codes = torch.empty(0, device=device, dtype=torch.int8)
        self.boundaries = torch.empty(0, device=device, dtype=torch.float32)
        self.scale = 1.0
        if codebook is not None:
            codes, self.scale = fit_int8_centroid_surrogate(codebook.centroids)
            self.codes = codes.to(device)
            self.boundaries = codebook.boundaries.to(device=device, dtype=torch.float32)

    @staticmethod
    def _tables(rotation: RPBHRotation, device: torch.device):
        permutation = rotation.permutation.to(device=device, dtype=torch.int32)
        return permutation, rotation.signs.to(device=device, dtype=torch.int8), rotation.block_size

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pre_rotation is not None:
            x = native_ops.rpbh_rotate(x, *self.pre_rotation)
        return native_ops.rpbh_quantize(
            x, *self.rotation, boundaries=self.boundaries, codes=self.codes, eps=self.eps
        )
