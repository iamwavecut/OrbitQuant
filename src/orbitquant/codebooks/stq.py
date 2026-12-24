"""STQ (Sushi Trellis Quant) weight codes: 16x16 tiles of trellis-coded weights.

A tile is a circular bit stream of ``256 * bits`` bits. A 16-bit window slides over it and every
window position decodes to one weight (SPEC1, 3 and 4 bits) or two (PAIR1, 2 bits) through a
multiplicative hash and a binary16 addition, so neighbouring weights share bits and the encoder
(``orbitquant.trellis``) searches the best path instead of rounding each weight. The codebooks,
the bit order and the slot order inside a tile are those of https://github.com/beamivalice/sushi.

OrbitQuant stores tiles in ``[out / 16, in / 16]`` order. Sixteen output rows are therefore one
contiguous run of ``16 * in * bits / 8`` bytes, the size of the same rows in the Lloyd-Max
packing: tensor shapes do not depend on the weight quantizer, and row slices at multiples of 16
stay valid.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import torch

TILE = 16
TILE_VALUES = TILE * TILE
STQ_BITS = (2, 3, 4)

# Constants of the packed format, per weight width; orbitquant_stq (C++) holds the same ones.
# HASH is the multiplier of a window and the masks of its values: the rows of sushi's tables
# pair1-w16-v1 (2 bits) and spec1-w15 (3 and 4 bits), which have one row per width.
# UNIT_SCALE turns codebook units into weights of unit variance with the lowest squared error on
# Gaussian weights, GAUSSIAN_NMSE is that error. INT8_FACTOR turns codebook units into INT8 codes.
HASH = {
    2: (0x3B22BE15, (0x8ED78C13, 0x8ECE8C03)),
    3: (0x84181FB5, (0x8FE08F80,)),
    4: (0x3FED4CEF, (0x8FF08FF0,)),
}
UNIT_SCALE = {2: 1.0325839, 3: 0.867, 4: 0.8897471}
GAUSSIAN_NMSE = {2: 0.0690, 3: 0.0176, 4: 0.0046}
# Weights that the portable decoder expands at once.
_DECODE_VALUES = 1 << 22
INT8_FACTOR = {2: 46.545, 3: 32.0, 4: 32.0}


@dataclass(frozen=True)
class STQCodebook:
    """``table[window]`` holds the ``values_per_window`` unit-variance weights of a window."""

    bits: int
    window_bits: int
    values_per_window: int
    table: torch.Tensor
    int8_table: torch.Tensor
    int8_scale: float
    gaussian_nmse: float

    @property
    def fresh_bits(self) -> int:
        """Bits a window adds to the stream."""
        return self.bits * self.values_per_window

    @property
    def windows_per_tile(self) -> int:
        return TILE_VALUES // self.values_per_window

    @property
    def words_per_tile(self) -> int:
        """32-bit words of one tile."""
        return TILE_VALUES * self.bits // 32


def supports_stq(bits: int, out_features: int, in_features: int) -> bool:
    return bits in STQ_BITS and out_features % TILE == 0 and in_features % TILE == 0


def _half_sum(products: np.ndarray) -> np.ndarray:
    low = (products & 0xFFFF).astype(np.uint16).view(np.float16)
    high = (products >> 16).astype(np.uint16).view(np.float16)
    return (low + high).astype(np.float16).astype(np.float32) * 4096.0


@cache
def get_stq_codebook(bits: int) -> STQCodebook:
    if bits not in STQ_BITS:
        raise ValueError(f"STQ weights support {STQ_BITS} bits, got {bits}")
    multiplier, masks = HASH[bits]
    window_bits = 16 if bits == 2 else 15
    products = np.arange(1 << window_bits, dtype=np.uint32) * np.uint32(multiplier)
    # The second value of a PAIR1 window comes from the product rotated by three bits.
    rotated = (products << np.uint32(3)) | (products >> np.uint32(29))
    hashes = (products, rotated)[: len(masks)]
    values = [_half_sum(value & mask) for value, mask in zip(hashes, masks, strict=True)]
    raw = torch.from_numpy(np.stack(values, axis=1))
    return STQCodebook(
        bits=bits,
        window_bits=window_bits,
        values_per_window=raw.shape[1],
        table=raw * UNIT_SCALE[bits],
        int8_table=torch.round(raw * INT8_FACTOR[bits]).to(torch.int8),
        int8_scale=UNIT_SCALE[bits] / INT8_FACTOR[bits],
        gaussian_nmse=GAUSSIAN_NMSE[bits],
    )


@cache
def tile_slot_positions() -> torch.Tensor:
    """Position ``16 * output + input`` inside a tile of each of its 256 stream slots."""
    slot = torch.arange(TILE_VALUES, device="cpu")
    lane, j = slot // 8, slot % 8
    inputs = 2 * (lane % 4) + torch.tensor([0, 1, 8, 9], device="cpu")[j % 4]
    outputs = lane // 4 + 8 * (j // 4)
    return TILE * outputs + inputs


def pack_stq_windows(windows: torch.Tensor, codebook: STQCodebook) -> torch.Tensor:
    """``[tiles, windows_per_tile]`` trellis windows -> ``[tiles, bytes_per_tile]`` UINT8."""
    fresh = codebook.fresh_bits
    shifts = torch.arange(fresh - 1, -1, -1, device=windows.device)
    stream = ((windows.to(torch.int64)[..., None] >> shifts) & 1).reshape(len(windows), -1, 32)
    # A Python number as the left operand of a shift goes wrong on MPS in PyTorch 2.5.
    places = torch.arange(31, -1, -1, device=windows.device, dtype=torch.int64)
    weights = torch.ones_like(places) << places
    words = (stream * weights).sum(-1)
    byte_shifts = torch.arange(0, 32, 8, device=windows.device)
    return ((words[..., None] >> byte_shifts) & 0xFF).to(torch.uint8).reshape(len(windows), -1)


def unpack_stq_windows(packed: torch.Tensor, codebook: STQCodebook) -> torch.Tensor:
    """Inverse of :func:`pack_stq_windows`, as INT64 table indices."""
    count = codebook.words_per_tile
    data = packed.reshape(-1, count, 4).to(torch.int64)
    words = data[..., 0] | (data[..., 1] << 8) | (data[..., 2] << 16) | (data[..., 3] << 24)
    steps = torch.arange(1, codebook.windows_per_tile + 1, device=packed.device)
    start = (steps * codebook.fresh_bits - 16) % (32 * count)
    first, offset = start >> 5, start & 31
    high = words[:, first] & (torch.full_like(offset, 0xFFFFFFFF) >> offset)
    # The window ends at bit offset + 16 of the 64-bit pair (first, first + 1).
    pair = (high << 32) | words[:, (first + 1) % count]
    return (pair >> (48 - offset)) & ((1 << codebook.window_bits) - 1)


def decode_stq(
    packed: torch.Tensor,
    *,
    bits: int,
    out_features: int,
    in_features: int,
    int8: bool = False,
) -> torch.Tensor:
    """Packed tiles -> ``[out, in]``: unit-variance FP32 values, or INT8 codes that times
    ``int8_scale`` approximate them. Portable reference for every device; its workspace is
    bounded by a few rows of tiles."""
    codebook = get_stq_codebook(bits)
    table = (codebook.int8_table if int8 else codebook.table).to(packed.device)
    positions = tile_slot_positions().to(packed.device)
    output = torch.empty((out_features, in_features), dtype=table.dtype, device=packed.device)
    rows = max(TILE, _DECODE_VALUES // in_features // TILE * TILE)
    for start in range(0, out_features, rows):
        stop = min(start + rows, out_features)
        row_bytes = in_features * bits // 8
        part = packed.reshape(-1)[start * row_bytes : stop * row_bytes]
        slots = table[unpack_stq_windows(part, codebook)].reshape(-1, TILE_VALUES)
        tiles = torch.empty_like(slots)
        tiles[:, positions] = slots
        tiles = tiles.reshape(-1, in_features // TILE, TILE, TILE)
        output[start:stop] = tiles.transpose(1, 2).reshape(-1, in_features)
    return output


def stq_row_fit(weight: torch.Tensor, decoded: torch.Tensor) -> torch.Tensor:
    """Per-row factor of ``decoded`` with the lowest squared error; 1 for a row of zeros, which
    the codebook can represent exactly."""
    energy = decoded.square().sum(-1)
    fit = (weight * decoded).sum(-1) / energy.clamp_min(1e-30)
    return torch.where(energy > 0, fit, 1.0)


__all__ = [
    "STQ_BITS",
    "STQCodebook",
    "TILE",
    "decode_stq",
    "get_stq_codebook",
    "pack_stq_windows",
    "stq_row_fit",
    "supports_stq",
    "tile_slot_positions",
    "unpack_stq_windows",
]
