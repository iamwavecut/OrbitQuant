"""STQ (Sushi Trellis Quant) weight codes: 16x16 tiles of trellis-coded weights.

A tile is a circular bit stream of ``256 * bits`` bits. A 16-bit window slides over it and every
window position decodes to one weight (SPEC1, 3 and 4 bits) or two (PAIR1, up to 2.5 bits) through a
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
STQ_BITS = (1.5, 1.75, 2, 2.5, 3, 4)
# The widths with INT8 products. A weight of another one is decoded for a dense product.
STQ_INT8_BITS = (2, 3, 4)

# Constants of the packed format, per weight width; orbitquant_stq (C++) holds the same ones.
# HASH is the multiplier of a window, the masks of its values and the rotation of the hash for the
# second one: the rows of sushi's tables pair1-w16-v1 (up to 2.5 bits) and spec1-w15 (3 and 4 bits),
# which have one row per width.
# UNIT_SCALE turns codebook units into weights of unit variance with the lowest squared error on
# Gaussian weights, GAUSSIAN_NMSE is that error. INT8_FACTOR turns codebook units into INT8 codes.
HASH = {
    1.5: (0x58F41BF3, (0x8ED78C13, 0x8EEE8C03), 3),
    1.75: (0x7AA2BE15, (0x8ED78C13, 0x8ECE8C03), 3),
    2: (0x3B22BE15, (0x8ED78C13, 0x8ECE8C03), 3),
    2.5: (0x46C63E17, (0x8F9A8E6E, 0x8E258FFE), 19),
    3: (0x84181FB5, (0x8FE08F80,), 0),
    4: (0x3FED4CEF, (0x8FF08FF0,), 0),
}
UNIT_SCALE = {1.5: 0.985, 1.75: 1.0, 2: 1.0325839, 2.5: 0.925, 3: 0.867, 4: 0.8897471}
GAUSSIAN_NMSE = {1.5: 0.1363, 1.75: 0.0969, 2: 0.0690, 2.5: 0.0352, 3: 0.0176, 4: 0.0046}
# Weights that the portable decoder expands at once.
_DECODE_VALUES = 1 << 22
INT8_FACTOR = {1.5: 46.545, 1.75: 46.545, 2: 46.545, 2.5: 32.0, 3: 32.0, 4: 32.0}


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
        """Bits a window adds to the stream. At 1.75 bits windows add 3 and 4 in turn: this is 3."""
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
        raise ValueError(f"STQ weights support {STQ_BITS} bits, got {bits}")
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
    "STQ_INT8_BITS",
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
