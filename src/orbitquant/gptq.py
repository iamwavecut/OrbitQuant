"""Optional calibration: GPTQ rounding of OrbitQuant weight codes.

Plain OrbitQuant codes every rotated, row-normalized weight without data: as STQ trellis tiles
(``weight_quantizer="stq"``) or as the nearest Lloyd-Max centroid. GPTQ keeps the codebook,
rotation, bit width and packed layout, and chooses the codes against the Hessian ``X^T X`` of the
projection's rotated calibration inputs: the rounding error of each column is compensated in the
columns not yet rounded. Lloyd-Max codes are chosen column by column and keep the row norm as
their scale. STQ tiles are searched 16 columns at a time, the error of the whole block moves on,
and the row scales are refit to the result. The packed result loads and runs through every
existing runtime path unchanged.

Flow, with the BF16 model on the GPU::

    groups = [["blocks.0.attn.q", "blocks.0.attn.k", "blocks.0.attn.v"], ["blocks.0.attn.o"]]
    with HessianCollector(model, groups, config) as hessians:
        for batch in calibration:
            model(**batch)
    codes = round_groups(model, groups, hessians, config)
    quantize_model(model, config)
    load_rounded_codes(model, codes)

Projections in one group read the same input and share one Hessian. For a model too large for all
Hessians at once, collect and round a few blocks at a time; ``sequential=True`` writes the rounded
weights back into the BF16 model so that later blocks are calibrated on rounded inputs.
"""

from __future__ import annotations

import contextlib
import logging
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from orbitquant.codebooks.lloyd_max import get_codebook
from orbitquant.codebooks.stq import TILE, decode_stq, stq_row_fit
from orbitquant.config import OrbitQuantConfig
from orbitquant.packing import pack_lowbit
from orbitquant.rotations.rpbh import get_pre_rotation, get_rpbh_rotation
from orbitquant.streaming import cast_then_move
from orbitquant.trellis import encode_stq, uses_stq

logger = logging.getLogger("orbitquant")

__all__ = [
    "HessianCollector",
    "RoundedCodes",
    "gptq_round",
    "load_rounded_codes",
    "round_groups",
    "stq_round",
    "update_state_dict",
]


@dataclass
class RoundedCodes:
    """Packed codes and BF16 row norms of one projection, with the Hessian-weighted relative
    output error of the codes chosen without data (``rtn_error``) and of GPTQ rounding
    (``gptq_error``) and the relative damping its Hessian needed."""

    packed: torch.Tensor
    row_norms: torch.Tensor
    bits: int
    rtn_error: float
    gptq_error: float
    damping: float = 0.0
    weight_quantizer: str = "lloyd_max"


@contextlib.contextmanager
def _full_fp32():
    """Hessians and GPTQ updates need full float32 matmuls: with TF32 a few large-norm tokens
    leave rounding noise above the damping in the weak directions, and Cholesky fails."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _inverse_factor(H: torch.Tensor, damp: float, attempts: int = 6):
    """Upper Cholesky factor of the damped inverse Hessian per group, and the damping it took:
    a group that is not positive definite at ``damp`` retries with ten times the damping."""
    eye = torch.eye(H.shape[-1], device=H.device)
    mean = torch.diagonal(H, dim1=1, dim2=2).mean(dim=1)
    level = torch.full_like(mean, damp)
    for _ in range(attempts):
        L, info = torch.linalg.cholesky_ex(H + (level * mean)[:, None, None] * eye)
        if not info.any():
            U, info = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)
            if not info.any():
                return U, level
        level = torch.where(info != 0, level * 10, level)
    raise torch.linalg.LinAlgError(f"Hessian not positive definite at damping {level.tolist()}")


def _weighted_error(weight: torch.Tensor, approx: torch.Tensor, hessian: torch.Tensor) -> float:
    """Output error of ``approx`` relative to the output of ``weight`` on the calibration inputs.
    A projection whose inputs were all zero has no output to compare: its error is 0."""
    diff = weight - approx
    with _full_fp32():
        reference = torch.sum((weight @ hessian) * weight)
        if reference == 0:
            return 0.0
        return (torch.sum((diff @ hessian) * diff) / reference).item()


def gptq_round(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    bits: int,
    codebook_version: int = 3,
    damp: float = 0.01,
    block: int = 128,
    act_order: bool = True,
    eps: float = 1e-10,
    return_damping: bool = False,
):
    """Codes ``[rows, cols]`` (uint8) and row scales ``[rows]`` (BF16-representable float32) of a
    rotated weight against the Hessian of its rotated input; with ``return_damping`` also the
    relative damping each Hessian needed (``damp`` or a tenfold multiple of it).

    ``weight`` is the rotated weight in float32. The row scale is the BF16-rounded row norm, as in
    nearest rounding, so only the codes differ. A leading batch dimension (``[G, rows, cols]``
    weights with ``[G, cols, cols]`` Hessians) rounds G same-shape projections in one pass, which
    keeps the GPU busy: the column loop launches the same number of kernels for any G."""
    with _full_fp32():
        return _gptq_round(
            weight, hessian, bits, codebook_version, damp, block, act_order, eps, return_damping
        )


def _gptq_round(
    weight, hessian, bits, codebook_version, damp, block, act_order, eps, return_damping
):
    batched = weight.ndim == 3
    W = (weight if batched else weight[None]).clone()
    H = (hessian if batched else hessian[None]).to(torch.float32).clone()
    groups, rows, cols = W.shape
    if H.shape != (groups, cols, cols):
        raise ValueError("weight must be [(G,) rows, cols] and hessian [(G,) cols, cols]")
    codebook = get_codebook(cols, bits, codebook_version)
    centroids = codebook.centroids.to(W.device)
    boundaries = codebook.boundaries.to(W.device)
    eye = torch.eye(cols, device=H.device)
    diag = torch.diagonal(H, dim1=1, dim2=2)
    dead = diag == 0
    H = H + eye * dead[:, None, :]
    W = W.masked_fill(dead[:, None, :], 0)
    scale = W.new_empty(groups, rows)
    scale[:] = (
        (weight if batched else weight[None]).norm(dim=2).to(torch.bfloat16).to(torch.float32)
    )
    scale = scale.clamp_min(eps)
    if act_order:
        perm = torch.argsort(torch.diagonal(H, dim1=1, dim2=2), dim=1, descending=True)
    else:
        perm = torch.arange(cols, device=W.device).expand(groups, cols)
    W = torch.gather(W, 2, perm[:, None, :].expand(groups, rows, cols))
    H = torch.gather(
        torch.gather(H, 1, perm[:, :, None].expand(groups, cols, cols)),
        2,
        perm[:, None, :].expand(groups, cols, cols),
    )
    Hinv, used_damp = _inverse_factor(H, damp)
    codes = torch.zeros(groups, rows, cols, dtype=torch.uint8, device=W.device)
    for start in range(0, cols, block):
        stop = min(start + block, cols)
        W1 = W[:, :, start:stop].clone()
        E1 = torch.zeros_like(W1)
        Hinv1 = Hinv[:, start:stop, start:stop]
        for i in range(stop - start):
            column = W1[:, :, i]
            index = torch.bucketize(column / scale, boundaries)
            codes[:, :, start + i] = index.to(torch.uint8)
            err = (column - centroids[index] * scale) / Hinv1[:, i, i][:, None]
            W1[:, :, i:] -= err[:, :, None] * Hinv1[:, i, i:][:, None, :]
            E1[:, :, i] = err
        W[:, :, stop:] -= E1 @ Hinv[:, start:stop, stop:]
    out = torch.empty_like(codes)
    out.scatter_(2, perm[:, None, :].expand(groups, rows, cols), codes)
    result = (out, scale, used_damp) if batched else (out[0], scale[0], used_damp[0])
    return result if return_damping else result[:2]


def stq_round(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    bits: int,
    damp: float = 0.01,
    eps: float = 1e-10,
    sweeps: int = 0,
):
    """Calibrated STQ tiles of ``[G, rows, cols]`` rotated weights against ``[G, cols, cols]``
    Hessians of their rotated inputs.

    Returns the packed tiles ``[G, rows / 16, bytes]``, the unscaled decoded weights, the row
    scales ``[G, rows]`` (BF16-representable float32) and the damping each Hessian needed.

    The first pass chooses a block of 16 columns before the errors of the later blocks exist. Each
    of the ``sweeps`` searches every block again, given the errors of all others, and keeps a new
    tile where it lowers the output error. A sweep takes about as long as the first pass."""
    with _full_fp32():
        W, H = weight.clone(), hessian.to(torch.float32).clone()
        groups, rows, cols = W.shape
        if H.shape != (groups, cols, cols):
            raise ValueError("weight must be [G, rows, cols] and hessian [G, cols, cols]")
        if rows % TILE or cols % TILE:
            raise ValueError(f"STQ tiles need dimensions divisible by {TILE}")
        dead = torch.diagonal(H, dim1=1, dim2=2) == 0
        H += torch.diag_embed(dead.to(H.dtype))
        W = W.masked_fill(dead[:, None, :], 0)
        scale = weight.norm(dim=2).clamp_min(eps) * cols**-0.5
        factor, used_damp = _inverse_factor(H, damp)
        packed, decoded = [], torch.empty_like(W)
        for start in range(0, cols, TILE):
            stop = start + TILE
            block = W[:, :, start:stop] / scale[:, :, None]
            tiles = encode_stq(block.reshape(-1, TILE), bits=bits)
            packed.append(tiles.reshape(groups, rows // TILE, 1, -1))
            part = decode_stq(tiles, bits=bits, out_features=groups * rows, in_features=TILE)
            decoded[:, :, start:stop] = part.reshape(groups, rows, TILE)
            error = W[:, :, start:stop] - decoded[:, :, start:stop] * scale[:, :, None]
            error = torch.linalg.solve_triangular(
                factor[:, start:stop, start:stop], error, upper=True, left=False
            )
            W[:, :, stop:] -= error @ factor[:, start:stop, stop:]
        W = weight.masked_fill(dead[:, None, :], 0)
        tiles = torch.cat(packed, dim=2)
        norm = _fitted_norm(W, H, decoded, scale, eps)
        for _ in range(sweeps):
            _search_again(W, H, tiles, decoded, norm[:, :, None] * cols**-0.5, bits)
            norm = _fitted_norm(W, H, decoded, norm * cols**-0.5, eps)
        return tiles.flatten(2), decoded * cols**-0.5, norm, used_damp


def _fitted_norm(weight, hessian, decoded, scale, eps):
    """The scale with the lowest output error for these codes, row by row, as it is stored: the BF16
    norm of the whole row."""
    response = decoded @ hessian
    energy = (response * decoded).sum(2)
    fit = (response * weight).sum(2) / energy.clamp_min(eps)
    scale = torch.where((energy > 0) & (fit > 0), fit, scale)
    return (scale * weight.shape[2] ** 0.5).to(torch.bfloat16).to(torch.float32)


def _search_again(weight, hessian, tiles, decoded, scale, bits):
    """One sweep of ``stq_round`` over all blocks of 16 columns, in ``tiles`` and ``decoded``."""
    groups, rows, cols = weight.shape
    level = torch.diagonal(hessian, dim1=1, dim2=2).mean(1)[:, None, None] * 1e-4
    level = level * torch.eye(TILE, device=weight.device)
    pull = (weight - decoded * scale) @ hessian  # kept up to date with every new tile
    for start in range(0, cols, TILE):
        part = slice(start, start + TILE)
        own, old = hessian[:, part, part], decoded[:, :, part].clone()
        others = pull[:, :, part] - (weight[:, :, part] - old * scale) @ own
        # The best values of these columns while all others stay.
        target = weight[:, :, part] + torch.linalg.solve(own + level, others.mT).mT
        codes = encode_stq((target / scale).reshape(-1, TILE), bits=bits)
        new = decode_stq(codes, bits=bits, out_features=groups * rows, in_features=TILE)
        new = new.reshape(groups, rows, TILE)
        loss = [
            ((error @ own) * error).sum(2).reshape(groups, rows // TILE, TILE).sum(2)
            for error in (target - new * scale, target - old * scale)
        ]
        better = loss[0] < loss[1]
        new = torch.where(better.repeat_interleave(TILE, 1)[:, :, None], new, old)
        pull -= ((new - old) * scale) @ hessian[:, part, :]
        decoded[:, :, part] = new
        block = tiles[:, :, start // TILE]
        block.copy_(torch.where(better[:, :, None], codes.reshape(block.shape), block))


class HessianCollector:
    """Accumulates ``X^T X`` of the rotated input of the first projection of every group while the
    context is open. Index it by any projection name of a group.

    ``originals`` holds, by name, the projections of an unrounded copy of the model. Run the copy on
    every batch before ``model``. ``round_groups`` then fits a projection to what its original gave
    for the original input: behind rounded projections it also makes up for the part of their error
    that its own input reveals."""

    def __init__(
        self,
        model: nn.Module,
        groups: list[list[str]],
        config: OrbitQuantConfig,
        originals: Mapping[str, nn.Module] | None = None,
    ):
        self.model = model
        self.groups = [list(group) for group in groups]
        self.config = config
        self.originals = originals or {}
        unknown = self.originals.keys() - {name for group in self.groups for name in group}
        if unknown:
            raise ValueError(f"originals names projections of no group: {sorted(unknown)}")
        self._hessians: dict[str, torch.Tensor] = {}
        self._products: dict[str, torch.Tensor] = {}  # X_original^T X
        self._owner: dict[str, str] = {}
        self._handles = []
        self.tokens: dict[str, int] = {}

    def __enter__(self) -> HessianCollector:
        modules = [self.model.get_submodule(group[0]) for group in self.groups]
        channels = [_group_outlier_channels(self.config, group) for group in self.groups]
        for group, module, outliers in zip(self.groups, modules, channels, strict=True):
            head, dim = group[0], module.in_features
            rotation = get_rpbh_rotation(
                dim=dim, seed=self.config.rotation_seed, block_size=self.config.block_size
            )
            pre_rotation = get_pre_rotation(
                dim,
                seed=self.config.rotation_seed,
                block_size=self.config.block_size,
                rotation_rounds=self.config.rotation_rounds,
            )
            device = module.weight.device
            self._hessians[head] = torch.zeros(dim, dim, dtype=torch.float32, device=device)
            self.tokens[head] = 0
            for name in group:
                self._owner[name] = head
            expected = None
            original = next((self.originals[n] for n in group if n in self.originals), None)
            if original is not None:
                self._products[head], expected = torch.zeros_like(self._hessians[head]), deque()

                def remember(_module, args, expected=expected):
                    expected.append(args[0].detach())

                self._handles.append(original.register_forward_pre_hook(remember))

            def hook(
                _module,
                args,
                head=head,
                dim=dim,
                rotation=rotation,
                pre_rotation=pre_rotation,
                outliers=outliers,
                expected=expected,
            ):
                def rotate(x):
                    if pre_rotation is not None:
                        x = pre_rotation.apply_to_activations(x)
                    return rotation.apply_to_activations(x)

                x = args[0].reshape(-1, dim).to(torch.float32)
                if expected is not None:
                    if not expected or expected[0].shape != args[0].shape:
                        raise RuntimeError(
                            f"{head}: run the original on every batch first. An expert behind a "
                            "router reads other tokens than its original: round it without one"
                        )
                    wanted = expected.popleft().reshape(-1, dim).to(x)
                if outliers is not None:
                    # The quantized path sees the input with its outlier channels zeroed.
                    index = torch.tensor(outliers, device=x.device)
                    if expected is not None:
                        # Their columns keep the source weight and act on the present input.
                        wanted = wanted.index_add(1, index, x.index_select(1, index), alpha=-1)
                    x = x.index_fill(1, index, 0)
                x = rotate(x)
                with _full_fp32():
                    self._hessians[head].addmm_(x.T, x)
                    if expected is not None:
                        self._products[head].addmm_(rotate(wanted).T, x)
                self.tokens[head] += x.shape[0]

            self._handles.append(module.register_forward_pre_hook(hook))
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._hessians[self._owner[name]]

    def fits(self, name: str) -> bool:
        """Whether the group of ``name`` has an original."""
        return self._owner[name] in self._products

    def fitted(
        self, name: str, source: torch.Tensor, weight: torch.Tensor, damp: float
    ) -> torch.Tensor:
        """The rotated weight whose output for the present input is closest to that of ``source``
        for the original input. ``weight`` is ``source`` without its outlier columns, which the
        result does not have."""
        hessian = self[name]
        level = hessian.diagonal().mean() * damp
        with _full_fp32():
            wanted = source @ self._products[self._owner[name]] + weight * level
            damped = hessian + torch.eye(len(hessian), device=hessian.device) * level
            return torch.linalg.solve(damped, wanted.T).T

    def shrink(self, names: list[str], tokens: int, *, toward: str = "mean") -> None:
        """Blend the Hessians of these projections with a common one, as if each had read ``tokens``
        more tokens of it. An expert that the router seldom chose has fewer tokens than input
        columns, and codes fitted to those alone fail on other tokens.

        ``"mean"`` is the mean over all ``names`` and fits projections with the same kind of input,
        such as the first layers of the experts of one block. ``"identity"`` is an input without any
        structure at the level of the projection's own, for inputs that have nothing in common, such
        as the hidden neurons of different experts."""
        if toward not in ("mean", "identity"):
            raise ValueError('toward must be "mean" or "identity"')
        heads = list(dict.fromkeys(self._owner[name] for name in names))
        read = sum(self.tokens[head] for head in heads)
        if not read:
            return
        with _full_fp32():
            mean = sum(self._hessians[head] / read for head in heads)
            for head in heads:
                hessian, prior = self._hessians[head], mean
                if toward == "identity":
                    own = hessian if self.tokens[head] else mean
                    level = own.diagonal().mean() / (self.tokens[head] or 1)
                    prior = torch.eye(len(hessian), device=hessian.device) * level
                hessian += prior * tokens
                if head in self._products:
                    self._products[head] += prior * tokens
                self.tokens[head] += tokens

    def release(self, name: str) -> None:
        """Free the Hessian of ``name``'s group."""
        self._hessians.pop(self._owner[name], None)
        self._products.pop(self._owner[name], None)


def _group_outlier_channels(config: OrbitQuantConfig, group: list[str]) -> list[int] | None:
    """Outlier channels of a group sharing one input; every member must keep the same ones."""
    channel_sets = {tuple(config.outlier_channels.get(name, ())) for name in group}
    if len(channel_sets) != 1:
        raise ValueError(f"group {group} mixes outlier_channels {sorted(channel_sets)}")
    channels = channel_sets.pop()
    return list(channels) or None


def _quantized_columns(weight: torch.Tensor, outliers: list[int] | None) -> torch.Tensor:
    if outliers is None:
        return weight
    return weight.index_fill(1, torch.tensor(outliers, device=weight.device), 0)


def _to_quantization_basis(rotation, pre_rotation, weight: torch.Tensor) -> torch.Tensor:
    if pre_rotation is not None:
        weight = pre_rotation.apply_to_weight(weight)
    return rotation.apply_to_weight(weight)


def _from_quantization_basis(rotation, pre_rotation, weight: torch.Tensor) -> torch.Tensor:
    weight = rotation.apply_inverse_to_weight(weight)
    if pre_rotation is not None:
        weight = pre_rotation.apply_inverse_to_weight(weight)
    return weight


def round_groups(
    model: nn.Module,
    groups: list[list[str]],
    hessians: HessianCollector,
    config: OrbitQuantConfig,
    *,
    module_bits: dict[str, int | float] | None = None,
    damp: float = 0.01,
    block: int = 128,
    act_order: bool = True,
    sequential: bool = False,
    release: bool = True,
    batch: int = 8,
    memory_budget: int = 6 << 30,
    sweeps: int = 0,
) -> dict[str, RoundedCodes]:
    """GPTQ codes of every projection in ``groups`` from the BF16 weights of ``model``.

    ``module_bits`` overrides ``config.weight_bits`` per projection name (one width per group).
    ``sweeps`` searches STQ tiles again (see ``stq_round``); Lloyd-Max codes take one pass.
    Up to ``batch`` groups of the same shape and width round together in one pass, fewer when
    their float32 work tensors would exceed ``memory_budget`` bytes.
    With ``sequential`` the BF16 weights are replaced by their rounded values.
    A collector with ``originals`` changes the target: the errors of ``RoundedCodes`` then refer to
    the fitted weight."""
    module_bits = config.module_bits | (module_bits or {})
    prepared = []
    for group in groups:
        modules = [model.get_submodule(name) for name in group]
        bits = {module_bits.get(name, config.weight_bits) for name in group}
        if len(bits) != 1:
            raise ValueError(f"group {group} mixes weight widths {sorted(bits)}")
        sizes = [m.out_features for m in modules]
        width, cols = bits.pop(), modules[0].in_features
        quantizers = {uses_stq(config, width, size, cols) for size in sizes}
        if len(quantizers) != 1:
            raise ValueError(f"group {group} mixes STQ and Lloyd-Max projections")
        if not hessians[group[0]].any():
            logger.warning(
                "GPTQ: no calibration input, or only zeros, reached %s. It keeps its codes.",
                ", ".join(group),
            )
            if release:
                hessians.release(group[0])
            continue
        prepared.append((group, modules, sizes, width, sum(sizes), cols, quantizers.pop()))
    buckets: dict[tuple[int, int, int, bool], list] = {}
    for item in prepared:
        buckets.setdefault(item[3:], []).append(item)
    result: dict[str, RoundedCodes] = {}
    for (bits, rows, dim, stq), items in buckets.items():
        rotation = get_rpbh_rotation(
            dim=dim, seed=config.rotation_seed, block_size=config.block_size
        )
        pre_rotation = get_pre_rotation(
            dim,
            seed=config.rotation_seed,
            block_size=config.block_size,
            rotation_rounds=config.rotation_rounds,
        )

        codebook = None if stq else get_codebook(dim, bits, config.codebook_version)
        # Per group: about five [cols, cols] (Hessian copies, Cholesky factors) and eight
        # [rows, cols] float32 work tensors; the batch also stays within half the free GPU memory.
        per_group = 4 * dim * (5 * dim + 8 * rows)
        budget = memory_budget
        if torch.cuda.is_available() and items[0][1][0].weight.is_cuda:
            budget = min(budget, torch.cuda.mem_get_info(items[0][1][0].weight.device)[0] // 2)
        size = max(1, min(batch, budget // per_group))
        for first in range(0, len(items), size):
            chunk = items[first : first + size]
            H = torch.stack([hessians[item[0][0]] for item in chunk])

            def rotated(modules, outliers, rotation=rotation, pre_rotation=pre_rotation, H=H):
                source = torch.cat([m.weight.detach().to(H) for m in modules])
                source = _quantized_columns(source, outliers)
                return _to_quantization_basis(rotation, pre_rotation, source)

            weight = torch.stack(
                [rotated(item[1], _group_outlier_channels(config, item[0])) for item in chunk]
            )
            for g, item in enumerate(chunk):
                if hessians.fits(item[0][0]):
                    source = rotated(item[1], None)
                    weight[g] = hessians.fitted(item[0][0], source, weight[g], damp)
                    del source
            if stq:
                codes, decoded, scale, used = stq_round(
                    weight, H, bits=bits, damp=damp, eps=config.activation_eps, sweeps=sweeps
                )
            else:
                codes, scale, used = gptq_round(
                    weight,
                    H,
                    bits=bits,
                    codebook_version=config.codebook_version,
                    damp=damp,
                    block=block,
                    act_order=act_order,
                    eps=config.activation_eps,
                    return_damping=True,
                )
                centroids = codebook.centroids.to(weight.device)
                boundaries = codebook.boundaries.to(weight.device)
            for g, (group, modules, sizes, *_) in enumerate(chunk):
                if stq:
                    rounded = decoded[g] * scale[g, :, None]
                    nearest = _uncalibrated_stq(weight[g], bits, config.activation_eps)
                else:
                    rounded = centroids[codes[g].long()] * scale[g, :, None]
                    nearest = centroids[torch.bucketize(weight[g] / scale[g, :, None], boundaries)]
                    nearest = nearest * scale[g, :, None]
                rtn_error = _weighted_error(weight[g], nearest, H[g])
                gptq_error = _weighted_error(weight[g], rounded, H[g])
                del nearest
                for name, part, part_scale in zip(
                    group,
                    codes[g].split([size // TILE for size in sizes] if stq else sizes),
                    scale[g].split(sizes),
                    strict=True,
                ):
                    result[name] = RoundedCodes(
                        packed=(
                            part.reshape(-1).contiguous()
                            if stq
                            else pack_lowbit(part.contiguous(), bits=bits)
                        ),
                        weight_quantizer="stq" if stq else "lloyd_max",
                        row_norms=part_scale.to(torch.bfloat16),
                        bits=bits,
                        rtn_error=rtn_error,
                        gptq_error=gptq_error,
                        damping=float(used[g]),
                    )
                if sequential:
                    original = _from_quantization_basis(rotation, pre_rotation, rounded)
                    outliers = _group_outlier_channels(config, group)
                    for module, part in zip(modules, original.split(sizes), strict=True):
                        if outliers is not None:
                            # Outlier columns stay at their source values (BF16 side GEMM).
                            index = torch.tensor(outliers, device=part.device)
                            source = module.weight.detach().to(part.device, part.dtype)
                            part = part.index_copy(1, index, source.index_select(1, index))
                        module.weight.data = cast_then_move(
                            part, module.weight.device, module.weight.dtype
                        )
                if release:
                    hessians.release(group[0])
                del rounded
            del H, weight, codes, scale
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return result


def _uncalibrated_stq(weight: torch.Tensor, bits: int | float, eps: float) -> torch.Tensor:
    """``weight`` after the STQ search that uses no Hessian."""
    rows, cols = weight.shape
    scale = weight.norm(dim=1, keepdim=True).clamp_min(eps) * cols**-0.5
    packed = encode_stq(weight / scale, bits=bits)
    decoded = decode_stq(packed, bits=bits, out_features=rows, in_features=cols)
    return decoded * stq_row_fit(weight, decoded)[:, None]


def load_rounded_codes(model: nn.Module, codes: dict[str, RoundedCodes]) -> None:
    """Copy rounded codes into the ``OrbitQuantLinear`` modules of a quantized ``model``."""
    from orbitquant.layers import OrbitQuantLinear

    for name, rounded in codes.items():
        module = model.get_submodule(name)
        if not isinstance(module, OrbitQuantLinear) or module.packed_weight_indices is None:
            raise TypeError(f"{name} is not a packed OrbitQuantLinear")
        if module.weight_bits != rounded.bits:
            raise ValueError(f"{name}: {module.weight_bits}-bit module, {rounded.bits}-bit codes")
        if module.weight_quantizer != rounded.weight_quantizer:
            raise ValueError(
                f"{name}: {module.weight_quantizer} module, {rounded.weight_quantizer} codes"
            )
        target = module.packed_weight_indices
        if target.numel() != rounded.packed.numel():
            raise ValueError(f"{name}: packed size {rounded.packed.numel()} != {target.numel()}")
        target.data.copy_(rounded.packed.reshape(target.shape).to(target.device))
        row_norms = rounded.row_norms.to(torch.float32).to(module.row_norms.device)
        module.row_norms.data.copy_((row_norms * module.output_gain).to(module.row_norms.dtype))
        module.clear_dequantized_cache()


def update_state_dict(
    state: dict[str, torch.Tensor],
    codes: dict[str, RoundedCodes],
    config: OrbitQuantConfig | None = None,
) -> None:
    """Write rounded codes into a quantized state dict (``<name>.packed_weight_indices`` and
    ``<name>.row_norms``), keeping each tensor's shape and dtype. ``config`` is the config of the
    artifact. STQ codes need it: the tensors alone do not tell the weight formats apart."""
    for name, rounded in codes.items():
        if config is None:
            if rounded.weight_quantizer != "lloyd_max":
                raise ValueError(f"{name}: pass the artifact config to write STQ codes")
        else:
            rows = rounded.row_norms.numel()
            cols = int(rounded.packed.numel() * 8 / rounded.bits) // rows
            expected = "stq" if uses_stq(config, rounded.bits, rows, cols) else "lloyd_max"
            if rounded.weight_quantizer != expected:
                raise ValueError(f"{name}: {expected} artifact, {rounded.weight_quantizer} codes")
        packed_key, norms_key = f"{name}.packed_weight_indices", f"{name}.row_norms"
        packed = state[packed_key]
        if packed.numel() != rounded.packed.numel():
            raise ValueError(f"{name}: packed size {rounded.packed.numel()} != {packed.numel()}")
        state[packed_key] = rounded.packed.reshape(packed.shape).to("cpu")
        state[norms_key] = cast_then_move(
            rounded.row_norms, torch.device("cpu"), state[norms_key].dtype
        )
