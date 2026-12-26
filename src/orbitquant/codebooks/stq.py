"""STQ (Sushi Trellis Quant) weight codes: 16x16 tiles of trellis-coded weights.

A tile is a circular bit stream of ``256 * bits`` bits. A 16-bit window slides over it and every
window position decodes to two weights (PAIR1, from 1.5 to less than 3 bits) or one (SPEC1, the
other widths) through a multiplicative hash and a binary16 addition, so neighbouring weights share
bits and the encoder (``orbitquant.trellis``) searches the best path instead of rounding each
weight. The codebooks, the bit order and the slot order inside a tile are those of
https://github.com/beamivalice/sushi.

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
# Constants of the packed format, per weight width; orbitquant_stq (C++) holds the same ones.
# The first three are the multiplier of a window, the masks of its values and the rotation of the
# hash for the second one: the rows of sushi's tables pair1-w16-v1 (from 1.5 to less than 3 bits)
# and spec1-w15 (the other widths). Then the factor that turns codebook units into weights of unit
# variance with the lowest squared error on Gaussian weights, the factor that turns codebook units
# into INT8 codes, and the squared error on Gaussian weights.
_WIDTHS = {
    1: (0x84D1CF89, (0x8FE08947,), 0, 0.895, 48.53125, 0.268),
    1.125: (0x84C1CF49, (0x8FE48A47,), 0, 0.905, 46.21875, 0.226),
    1.25: (0x84D1CFE9, (0x8FE08A47,), 0, 0.93, 46.28125, 0.191),
    1.375: (0x84D1CFC9, (0x8FF08B67,), 0, 0.93, 43.78125, 0.161),
    1.5: (0x58F41BF3, (0x8ED78C13, 0x8EEE8C03), 3, 0.985, 46.545, 0.136),
    1.625: (0x58F41BF3, (0x8ED78C13, 0x8EEE8C03), 3, 0.985, 46.59375, 0.115),
    1.75: (0x7AA2BE15, (0x8ED78C13, 0x8ECE8C03), 3, 1.0, 46.545, 0.0969),
    1.875: (0x7B229E11, (0x8ED78C13, 0x8ECE8C03), 3, 1.01, 46.71875, 0.0818),
    2: (0x3B22BE15, (0x8ED78C13, 0x8ECE8C03), 3, 1.0325839, 46.545, 0.069),
    2.125: (0x46C63E17, (0x8F9A8E6E, 0x8E258FFE), 19, 0.895, 36.0625, 0.0583),
    2.25: (0x46C63E17, (0x8F9A8E6E, 0x8E258FFE), 19, 0.89, 36.0625, 0.0493),
    2.375: (0x46C63E17, (0x8E6E8F9A, 0x8E258FFE), 19, 0.89, 36.0625, 0.0416),
    2.5: (0x46C63E17, (0x8F9A8E6E, 0x8E258FFE), 19, 0.925, 32.0, 0.0352),
    2.625: (0xF75D60FF, (0x8E6E8F9A, 0x8E258FFE), 19, 0.91, 36.0625, 0.0297),
    2.75: (0xF75D60FF, (0x8E6E8F9A, 0x8E258FFE), 19, 0.915, 36.0625, 0.0251),
    2.875: (0xF75D60FF, (0x8E6E8F9A, 0x8E258FFE), 19, 0.925, 36.0625, 0.0213),
    3: (0x84181FB5, (0x8FE08F80,), 0, 0.867, 32.0, 0.0176),
    3.125: (0x84081F75, (0x8FFA8F72,), 0, 0.875, 33.0625, 0.0149),
    3.25: (0x84081F75, (0x8FD68FD0,), 0, 0.865, 32.5625, 0.0126),
    3.375: (0x84241F27, (0x8FFC8FC0,), 0, 0.87, 32.40625, 0.0106),
    3.5: (0x84081F73, (0x8FE08F80,), 0, 0.885, 33.15625, 0.00897),
    3.625: (0x84081F75, (0x8FBE8FF0,), 0, 0.89, 32.5, 0.00758),
    3.75: (0x3FED4CEF, (0x8FE08FE0,), 0, 0.89, 32.375, 0.00639),
    3.875: (0x3FED4CEF, (0x8FC18FF2,), 0, 0.885, 32.5, 0.0054),
    4: (0x3FED4CEF, (0x8FF08FF0,), 0, 0.8897471, 32.0, 0.00455),
    4.125: (0x3FED4CEF, (0x8FE28FF0,), 0, 0.895, 32.25, 0.00385),
    4.25: (0x3FED4CEF, (0x8FE08FE0,), 0, 0.915, 32.375, 0.00326),
    4.375: (0x80081B7B, (0x8FF08FC8,), 0, 0.91, 32.4375, 0.00276),
    4.5: (0x80081B7B, (0x8FF48FC0,), 0, 0.935, 32.46875, 0.00234),
    4.625: (0x400036CB, (0x8F448FFF,), 0, 0.995, 33.46875, 0.00197),
    4.75: (0x400036CB, (0x8FE48FFF,), 0, 1.0, 32.28125, 0.00166),
    4.875: (0x400036CB, (0x8F448FF9,), 0, 1.025, 33.46875, 0.0014),
    5: (0x8000387B, (0x8FE08FF7,), 0, 1.02, 32.0, 0.00118),
    5.125: (0x8000387B, (0x8FC08FEE,), 0, 0.98, 32.5, 0.001),
    5.25: (0x80003779, (0x8FE88FFE,), 0, 0.985, 32.09375, 0.000848),
    5.375: (0x80003779, (0x8FC88FFC,), 0, 0.995, 32.375, 0.000718),
    5.5: (0x80003779, (0x8FCA8FFC,), 0, 1.03, 32.375, 0.000608),
    5.625: (0x80003779, (0x8FCC8FFE,), 0, 1.0, 32.375, 0.000515),
    5.75: (0x80003879, (0x8FFC8FEF,), 0, 1.005, 32.28125, 0.000436),
    5.875: (0x50003851, (0x8FF98FFF,), 0, 1.005, 32.125, 0.000368),
    6: (0xD0003751, (0x8FF98FFF,), 0, 1.005, 32.0, 0.000311),
    6.125: (0x50003851, (0x8FF98FF6,), 0, 1.045, 32.125, 0.000264),
    6.25: (0xD0003931, (0x8FF98FFF,), 0, 1.025, 32.25, 0.000224),
    6.375: (0xD0003931, (0x8FF98FFA,), 0, 1.045, 32.28125, 0.00019),
    6.5: (0xD0003931, (0x8FF48FFA,), 0, 1.025, 32.34375, 0.000162),
    6.625: (0x300031B1, (0x8FFB8FFC,), 0, 1.045, 32.0625, 0.000137),
    6.75: (0x300031B1, (0x8FFA8FFE,), 0, 1.045, 32.09375, 0.000116),
    6.875: (0x300031B1, (0x8FFB8FFC,), 0, 1.105, 32.0625, 9.84e-05),
    7: (0xC00031F1, (0x8FFE8FFA,), 0, 1.045, 31.96875, 8.35e-05),
    7.125: (0x400031F1, (0x8FFE8FFE,), 0, 1.045, 31.9375, 7.11e-05),
    7.25: (0x400031F1, (0x8FFE8FFE,), 0, 1.065, 31.9375, 6.02e-05),
    7.375: (0x40003931, (0x8FFC8FFC,), 0, 1.085, 32.28125, 5.13e-05),
    7.5: (0x40003931, (0x8FFC8FFC,), 0, 1.045, 32.28125, 4.49e-05),
    7.625: (0x40003931, (0x8FF88FFE,), 0, 1.085, 32.25, 3.73e-05),
    7.75: (0x40003931, (0x8FF88FFC,), 0, 1.065, 32.28125, 3.24e-05),
    7.875: (0x80003811, (0x8FFC8FFC,), 0, 1.105, 32.1875, 2.68e-05),
}
# Every multiple of 1/8 bit from 1 to less than 8. The format also has 8 bits, but the INT8 products
# round a weight to one of 255 values, and rounding it once is more accurate than twice.
STQ_BITS = tuple(_WIDTHS)
HASH = {bits: row[:3] for bits, row in _WIDTHS.items()}
UNIT_SCALE = {bits: row[3] for bits, row in _WIDTHS.items()}
INT8_FACTOR = {bits: row[4] for bits, row in _WIDTHS.items()}
GAUSSIAN_NMSE = {bits: row[5] for bits, row in _WIDTHS.items()}
# Weights that the portable decoder expands at once.
_DECODE_VALUES = 1 << 22


@dataclass(frozen=True)
class STQCodebook:
    """``table[window]`` holds the ``values_per_window`` unit-variance weights of a window."""

    bits: int | float
    window_bits: int
    values_per_window: int
    table: torch.Tensor
    int8_table: torch.Tensor
    int8_scale: float
    gaussian_nmse: float

    @property
    def fresh_bits(self) -> int:
        """Bits the first window adds to the stream. Others add one more if the bits of a window
        are no whole number: at 1.75 bits windows add 3 and 4 in turn."""
        return self.ends[0]

    @property
    def ends(self) -> list[int]:
        """Length of the stream after each window of a tile."""
        step = self.bits * self.values_per_window
        return [int(step * count) for count in range(1, self.windows_per_tile + 1)]

    @property
    def windows_per_tile(self) -> int:
        return TILE_VALUES // self.values_per_window

    @property
    def words_per_tile(self) -> int:
        """32-bit words of one tile."""
        return packed_bytes(TILE_VALUES, self.bits) // 4


def weight_width(bits: int | float) -> int | float:
    """``bits`` as this package writes a width: an integer unless it has a fraction."""
    return int(bits) if bits == int(bits) else float(bits)


def packed_bytes(values: int, bits: int | float) -> int:
    """Bytes of ``values`` weights, a whole number of tiles."""
    return int(values * bits) // 8


def supports_stq(bits: int | float, out_features: int, in_features: int) -> bool:
    return bits in STQ_BITS and out_features % TILE == 0 and in_features % TILE == 0


def _half_sum(products: np.ndarray) -> np.ndarray:
    low = (products & 0xFFFF).astype(np.uint16).view(np.float16)
    high = (products >> 16).astype(np.uint16).view(np.float16)
    return (low + high).astype(np.float16).astype(np.float32) * 4096.0


@cache
def get_stq_codebook(bits: int | float) -> STQCodebook:
    if bits not in STQ_BITS:
        raise ValueError(f"STQ weights have a multiple of 1/8 bit from 1 to 7.875 bits, got {bits}")
    multiplier, masks, turn = HASH[bits]
    window_bits = 14 + len(masks)
    products = np.arange(1 << window_bits, dtype=np.uint32) * np.uint32(multiplier)
    rotated = (products << np.uint32(turn)) | (products >> np.uint32(32 - turn))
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
    ends = torch.tensor(codebook.ends, device="cpu")
    places = torch.arange(codebook.ends[-1], device="cpu")
    window = torch.searchsorted(ends, places, right=True)
    shifts = (ends[window] - 1 - places).to(windows.device)
    stream = (windows.to(torch.int64)[:, window.to(windows.device)] >> shifts) & 1
    stream = stream.reshape(len(windows), -1, 32)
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
    start = (torch.tensor(codebook.ends, device=packed.device) - 16) % (32 * count)
    first, offset = start >> 5, start & 31
    high = words[:, first] & (torch.full_like(offset, 0xFFFFFFFF) >> offset)
    # The window ends at bit offset + 16 of the 64-bit pair (first, first + 1).
    pair = (high << 32) | words[:, (first + 1) % count]
    return (pair >> (48 - offset)) & ((1 << codebook.window_bits) - 1)


def decode_stq(
    packed: torch.Tensor,
    *,
    bits: int | float,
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
        first, last = (packed_bytes(row * in_features, bits) for row in (start, stop))
        part = packed.reshape(-1)[first:last]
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
    "packed_bytes",
    "stq_row_fit",
    "supports_stq",
    "tile_slot_positions",
    "unpack_stq_windows",
    "weight_width",
]
