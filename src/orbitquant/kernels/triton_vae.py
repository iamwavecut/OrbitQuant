"""Normalization and attention kernels for VAE decoders and encoders (Triton).

* ``channel_rms_norm``: the Kandinsky 6 SR K-VAE RMSNorm over channels with its ``sqrt(C)`` and
  ``gamma`` scales, the optional FiLM of the decoder's spatial norm (``* y + b``, read through an
  index map from latent resolution) and SiLU, rounding to BF16 after every step as the eager
  operations do. Only the order of the FP32 sum of squares differs from PyTorch.
  ``channel_rms_norm_int8`` writes the same values as the INT8 grid of ``triton_conv_int8``.
* ``group_norm_stats`` / ``group_norm_bf16`` / ``group_norm_int8``: GroupNorm (+SiLU) of
  channels-last BF16 maps with two-pass FP32 statistics (sums, then centered squares); the INT8
  form writes the padded grid of a 3x3 convolution.
* ``materialized_attention``: one-head attention as an FP32-logit GEMM, a Triton row softmax to
  BF16 probabilities and a second GEMM, in query chunks. VAE mid-block attention has head width
  512, which the flash and cuDNN SDPA kernels do not support.
"""

from __future__ import annotations

import torch

from orbitquant.kernels.triton_conv_int8 import empty_grid, rows_layout
from orbitquant.kernels.triton_cuda import _load_triton

triton, tl = _load_triton()

from triton.language.extra import libdevice  # noqa: E402


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _rms_chain(x, denom, scale, g, yv, bv, HAS_MOD: tl.constexpr, SILU: tl.constexpr):
    n = _bf16(x / denom[None, :])
    n = _bf16(n * scale)
    n = _bf16(n * g[:, None])
    if HAS_MOD:
        n = _bf16(_bf16(n * yv) + bv)
    if SILU:
        n = _bf16(n / (1.0 + tl.exp(-n)))
    return n


@triton.jit
def _rms_denominator(
    x_ptr, base, offs_s, smask, C, S, CL: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr
):
    acc = tl.zeros([BLOCK_S], tl.float32)
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        m = (offs_c[:, None] < C) & smask[None, :]
        if CL:
            ptrs = base + offs_s[None, :].to(tl.int64) * C + offs_c[:, None]
        else:
            ptrs = base + offs_c[:, None].to(tl.int64) * S + offs_s[None, :]
        x = tl.load(x_ptr + ptrs, mask=m, other=0.0).to(tl.float32)
        acc += tl.sum(x * x, axis=0)
    return tl.maximum(tl.sqrt(acc), 1e-12)


@triton.jit
def _channel_rms_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    b_ptr,
    o_ptr,
    idx_ptr,
    C,
    S,
    SY,
    scale,
    HAS_MOD: tl.constexpr,
    MOD_BCAST: tl.constexpr,
    SILU: tl.constexpr,
    CL: tl.constexpr,
    GATHER: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    offs_s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    smask = offs_s < S
    base = batch * C * S
    denom = _rms_denominator(x_ptr, base, offs_s, smask, C, S, CL, BLOCK_S, BLOCK_C)
    if GATHER:
        ys = tl.load(idx_ptr + offs_s, mask=smask, other=0).to(tl.int64)
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        cmask = offs_c < C
        m = cmask[:, None] & smask[None, :]
        if CL:
            ptrs = base + offs_s[None, :].to(tl.int64) * C + offs_c[:, None]
        else:
            ptrs = base + offs_c[:, None].to(tl.int64) * S + offs_s[None, :]
        x = tl.load(x_ptr + ptrs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs_c, mask=cmask, other=0.0).to(tl.float32)
        yv = tl.zeros([BLOCK_C, BLOCK_S], tl.float32)
        bv = tl.zeros([BLOCK_C, BLOCK_S], tl.float32)
        if HAS_MOD:
            if GATHER:
                mptrs = batch * C * SY + offs_c[:, None].to(tl.int64) * SY + ys[None, :]
            elif MOD_BCAST:
                mptrs = ptrs - base
            else:
                mptrs = ptrs
            yv = tl.load(y_ptr + mptrs, mask=m, other=0.0).to(tl.float32)
            bv = tl.load(b_ptr + mptrs, mask=m, other=0.0).to(tl.float32)
        n = _rms_chain(x, denom, scale, g, yv, bv, HAS_MOD, SILU)
        tl.store(o_ptr + ptrs, n.to(tl.bfloat16), mask=m)


def _channels_last_5d(x):
    return x.dim() == 5 and not x.is_contiguous() and rows_layout(x)


def channel_rms_norm(x, gamma, scale, y=None, b=None, *, silu=False, index=None):
    """``silu(bf16(bf16(bf16(bf16(x / max(||x||, 1e-12)) * scale) * gamma) * y) + b)``, the norm
    over the channel dimension.

    ``x``: BF16 ``(B, C, ...)``, channel-first contiguous or 5D channels_last_3d (the output keeps
    the layout). ``y``/``b``: the shape of ``x`` (or batch one), or, with ``index``,
    ``(B, C, *low)`` tensors read at flat low-resolution positions ``index[s]`` (a nearest
    upsampling that is never materialized). ``silu`` applies SiLU last.
    """
    cl = _channels_last_5d(x)
    fmt = torch.channels_last_3d if cl else torch.contiguous_format
    if not cl and not x.is_contiguous():
        x = x.contiguous()
    batch, channels = x.shape[:2]
    positions = x[0, 0].numel()
    out = torch.empty_like(x, memory_format=fmt)
    has_mod = y is not None
    gather = index is not None
    low = positions
    if gather:
        y, b = y.contiguous(), b.contiguous()
        low = y[0, 0].numel()
    elif has_mod:
        y, b = y.contiguous(memory_format=fmt), b.contiguous(memory_format=fmt)
    bcast = has_mod and not gather and y.shape[0] == 1 and batch > 1
    if cl:
        block_s, block_c = 64, min(64, triton.next_power_of_2(channels))
    else:
        block_s, block_c = 256, (16 if channels >= 16 else triton.next_power_of_2(channels))
    _channel_rms_kernel[(triton.cdiv(positions, block_s), batch)](
        x,
        gamma.reshape(-1).contiguous(),
        y if has_mod else x,
        b if has_mod else x,
        out,
        index if gather else gamma,
        channels,
        positions,
        low,
        float(scale),
        HAS_MOD=has_mod,
        MOD_BCAST=bcast,
        SILU=silu,
        CL=cl,
        GATHER=gather,
        BLOCK_S=block_s,
        BLOCK_C=block_c,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return out


@triton.jit
def _channel_rms_int8_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    b_ptr,
    idx_ptr,
    q_ptr,
    s_ptr,
    C,
    S,
    SY,
    H,
    W,
    Hp,
    Wp,
    PT,
    PH,
    PW,
    scale,
    HAS_MOD: tl.constexpr,
    SILU: tl.constexpr,
    CL: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    smask = offs_s < S
    denom = _rms_denominator(x_ptr, 0, offs_s, smask, C, S, CL, BLOCK_S, BLOCK_C)
    ys = tl.zeros([BLOCK_S], tl.int64)
    if HAS_MOD:
        ys = tl.load(idx_ptr + offs_s, mask=smask, other=0).to(tl.int64)
    amax = tl.zeros([BLOCK_S], tl.float32)
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        cmask = offs_c < C
        m = cmask[:, None] & smask[None, :]
        if CL:
            ptrs = offs_s[None, :].to(tl.int64) * C + offs_c[:, None]
        else:
            ptrs = offs_c[:, None].to(tl.int64) * S + offs_s[None, :]
        x = tl.load(x_ptr + ptrs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs_c, mask=cmask, other=0.0).to(tl.float32)
        yv = tl.zeros([BLOCK_C, BLOCK_S], tl.float32)
        bv = tl.zeros([BLOCK_C, BLOCK_S], tl.float32)
        if HAS_MOD:
            mp = offs_c[:, None].to(tl.int64) * SY + ys[None, :]
            yv = tl.load(y_ptr + mp, mask=m, other=0.0).to(tl.float32)
            bv = tl.load(b_ptr + mp, mask=m, other=0.0).to(tl.float32)
        n = tl.where(m, _rms_chain(x, denom, scale, g, yv, bv, HAS_MOD, SILU), 0.0)
        amax = tl.maximum(amax, tl.max(tl.abs(n), axis=0))
    inv = tl.where(amax > 0, 127.0 / amax, 0.0)
    hw = H * W
    t = offs_s // hw
    rem = offs_s - t * hw
    h = rem // W
    w = rem - h * W
    row = ((t + PT) * Hp + (h + PH)) * Wp + (w + PW)
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        cmask = offs_c < C
        m = cmask[:, None] & smask[None, :]
        if CL:
            ptrs = offs_s[None, :].to(tl.int64) * C + offs_c[:, None]
        else:
            ptrs = offs_c[:, None].to(tl.int64) * S + offs_s[None, :]
        x = tl.load(x_ptr + ptrs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs_c, mask=cmask, other=0.0).to(tl.float32)
        yv = tl.zeros([BLOCK_C, BLOCK_S], tl.float32)
        bv = tl.zeros([BLOCK_C, BLOCK_S], tl.float32)
        if HAS_MOD:
            mp = offs_c[:, None].to(tl.int64) * SY + ys[None, :]
            yv = tl.load(y_ptr + mp, mask=m, other=0.0).to(tl.float32)
            bv = tl.load(b_ptr + mp, mask=m, other=0.0).to(tl.float32)
        n = _rms_chain(x, denom, scale, g, yv, bv, HAS_MOD, SILU)
        q = libdevice.rint(n * inv[None, :])
        tl.store(q_ptr + row[None, :].to(tl.int64) * C + offs_c[:, None], q.to(tl.int8), mask=m)
    tl.store(s_ptr + row, amax / 127.0, mask=smask)


def channel_rms_norm_int8(
    x, gamma, scale, y=None, b=None, *, index=None, silu=True, time_pad=2, ph=1, pw=1, front=None
):
    """``channel_rms_norm`` of ``x`` (1, C, T, H, W) written as the INT8 grid of a causal
    convolution with ``time_pad`` leading frames and ``ph``/``pw`` spatial zero padding.

    FiLM tensors ``y``/``b`` need ``index`` (they are read at latent resolution). The leading
    frames repeat the first normalized frame, or come from ``front = (q, s)`` (the last
    ``time_pad`` grid frames of the previous segment). Returns ``(q, s, (Tp, Hp, Wp), tail)``;
    ``tail`` is the ``(q, s)`` of the last ``time_pad`` grid frames, for the next segment.
    """
    if x.dim() != 5 or x.shape[0] != 1:
        raise ValueError("expected a (1, C, T, H, W) tensor")
    if (y is None) != (index is None):
        raise ValueError("FiLM tensors need an index map")
    cl = _channels_last_5d(x)
    if not cl and not x.is_contiguous():
        x = x.contiguous()
    _, channels, frames, height, width = x.shape
    positions = frames * height * width
    tp, hp, wp = frames + time_pad, height + 2 * ph, width + 2 * pw
    q, s, qg, sg = empty_grid(tp, hp, wp, channels, ph, pw, x.device)
    has_mod = y is not None
    low = positions
    if has_mod:
        y, b = y.contiguous(), b.contiguous()
        low = y[0, 0].numel()
    block_s = 64 if cl else 128
    block_c = min(64, triton.next_power_of_2(channels)) if cl else 16
    _channel_rms_int8_kernel[(triton.cdiv(positions, block_s),)](
        x,
        gamma.reshape(-1).contiguous(),
        y if has_mod else x,
        b if has_mod else x,
        index if has_mod else gamma,
        q,
        s,
        channels,
        positions,
        low,
        height,
        width,
        hp,
        wp,
        time_pad,
        ph,
        pw,
        float(scale),
        HAS_MOD=has_mod,
        SILU=silu,
        CL=cl,
        BLOCK_S=block_s,
        BLOCK_C=block_c,
        num_warps=4,
        enable_fp_fusion=True,
    )
    tail = None
    if time_pad:
        if front is None:
            qg[:time_pad] = qg[time_pad : time_pad + 1]
            sg[:time_pad] = sg[time_pad : time_pad + 1]
        else:
            qg[:time_pad] = front[0]
            sg[:time_pad] = front[1]
        tail = (qg[-time_pad:].clone(), sg[-time_pad:].clone())
    return q, s, (tp, hp, wp), tail


# ------------------------------------------------------------------------------------- GroupNorm
@triton.jit
def _group_sum_kernel(
    x_ptr,
    acc_ptr,
    mean_ptr,
    S,
    C,
    G,
    NG,
    CPG: tl.constexpr,
    CENTERED: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # One partial sum per (position block, group), reduced by the caller: no atomics, so the
    # statistics (and every INT8 code derived from them) are the same in every run.
    pid = tl.program_id(0)
    n = tl.program_id(1)
    offs_s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    smask = offs_s < S
    base = n.to(tl.int64) * S * C
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        x = tl.load(
            x_ptr + base + offs_s[:, None].to(tl.int64) * C + offs_c[None, :],
            mask=smask[:, None],
            other=0.0,
        ).to(tl.float32)
        if CENTERED:
            mu = tl.load(mean_ptr + n * G + offs_c // CPG)
            x = tl.where(smask[:, None], x - mu[None, :], 0.0)
            x = x * x
        col = tl.sum(x, axis=0)
        sums = tl.sum(tl.reshape(col, (BLOCK_C // CPG, CPG)), axis=1)
        tl.store(acc_ptr + pid * NG + n * G + c0 // CPG + tl.arange(0, BLOCK_C // CPG), sums)


def _channels_last(x):
    return x if rows_layout(x) else x.contiguous(memory_format=torch.channels_last)


def _group_block(channels, groups):
    cpg = channels // groups
    block = 64 if channels % 64 == 0 and 64 % cpg == 0 else channels
    if channels % groups or block % cpg or block & (block - 1):
        raise ValueError(f"unsupported GroupNorm shape: {channels} channels in {groups} groups")
    return cpg, block


def group_norm_stats(x, groups, eps):
    """Channels-last BF16 ``x`` (N, C, H, W) -> ``mean, rstd`` (N*G,) FP32 with the biased
    variance of ``F.group_norm``."""
    batch, channels, height, width = x.shape
    positions = height * width
    cpg, block_c = _group_block(channels, groups)
    grid = (triton.cdiv(positions, 128), batch)
    part = torch.empty(grid[0], batch * groups, dtype=torch.float32, device=x.device)
    meta = {"CPG": cpg, "BLOCK_S": 128, "BLOCK_C": block_c, "num_warps": 4}
    args = (positions, channels, groups, batch * groups)
    _group_sum_kernel[grid](x, part, part, *args, CENTERED=False, **meta, enable_fp_fusion=True)
    mean = part.sum(0) / (positions * cpg)
    _group_sum_kernel[grid](x, part, mean, *args, CENTERED=True, **meta, enable_fp_fusion=True)
    return mean, torch.rsqrt(part.sum(0) / (positions * cpg) + eps)


@triton.jit
def _group_affine(x, mean_ptr, rstd_ptr, g_ptr, b_ptr, grp, offs_c, SILU: tl.constexpr):
    y = (x - tl.load(mean_ptr + grp)[None, :]) * tl.load(rstd_ptr + grp)[None, :]
    y = y * tl.load(g_ptr + offs_c).to(tl.float32)[None, :]
    y = _bf16(y + tl.load(b_ptr + offs_c).to(tl.float32)[None, :])
    if SILU:
        y = _bf16(y / (1.0 + tl.exp(-y)))
    return y


@triton.jit
def _group_norm_int8_kernel(
    x_ptr,
    mean_ptr,
    rstd_ptr,
    g_ptr,
    b_ptr,
    q_ptr,
    s_ptr,
    S,
    C,
    G,
    W,
    Hp,
    Wp,
    PH,
    PW,
    CPG: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    offs_s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    smask = offs_s < S
    base = n.to(tl.int64) * S * C
    amax = tl.zeros([BLOCK_S], tl.float32)
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        x = tl.load(
            x_ptr + base + offs_s[:, None].to(tl.int64) * C + offs_c[None, :],
            mask=smask[:, None],
            other=0.0,
        ).to(tl.float32)
        y = _group_affine(x, mean_ptr, rstd_ptr, g_ptr, b_ptr, n * G + offs_c // CPG, offs_c, SILU)
        y = tl.where(smask[:, None], y, 0.0)
        amax = tl.maximum(amax, tl.max(tl.abs(y), axis=1))
    inv = tl.where(amax > 0, 127.0 / amax, 0.0)
    h = offs_s // W
    w = offs_s - h * W
    row = (n * Hp + (h + PH)) * Wp + (w + PW)
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        x = tl.load(
            x_ptr + base + offs_s[:, None].to(tl.int64) * C + offs_c[None, :],
            mask=smask[:, None],
            other=0.0,
        ).to(tl.float32)
        y = _group_affine(x, mean_ptr, rstd_ptr, g_ptr, b_ptr, n * G + offs_c // CPG, offs_c, SILU)
        q = libdevice.rint(y * inv[:, None])
        tl.store(
            q_ptr + row[:, None].to(tl.int64) * C + offs_c[None, :],
            q.to(tl.int8),
            mask=smask[:, None],
        )
    tl.store(s_ptr + row, amax / 127.0, mask=smask)


def group_norm_int8(x, norm, *, silu=True, ph=1, pw=1):
    """``silu(group_norm(x))`` of BF16 ``x`` (N, C, H, W) as the INT8 grid of a 3x3 convolution
    (the N maps are frames). The affine output and SiLU round to BF16 as the eager operations do.
    Returns ``(q, s, (N, Hp, Wp))``."""
    x = _channels_last(x)
    batch, channels, height, width = x.shape
    mean, rstd = group_norm_stats(x, norm.num_groups, norm.eps)
    hp, wp = height + 2 * ph, width + 2 * pw
    q, s, _, _ = empty_grid(batch, hp, wp, channels, ph, pw, x.device)
    cpg, block_c = _group_block(channels, norm.num_groups)
    _group_norm_int8_kernel[(triton.cdiv(height * width, 64), batch)](
        x,
        mean,
        rstd,
        norm.weight,
        norm.bias,
        q,
        s,
        height * width,
        channels,
        norm.num_groups,
        width,
        hp,
        wp,
        ph,
        pw,
        CPG=cpg,
        SILU=silu,
        BLOCK_S=64,
        BLOCK_C=block_c,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return q, s, (batch, hp, wp)


@triton.jit
def _group_norm_kernel(
    x_ptr,
    mean_ptr,
    rstd_ptr,
    g_ptr,
    b_ptr,
    o_ptr,
    S,
    C,
    G,
    CPG: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    offs_s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    smask = offs_s < S
    base = n.to(tl.int64) * S * C
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        ptrs = base + offs_s[:, None].to(tl.int64) * C + offs_c[None, :]
        x = tl.load(x_ptr + ptrs, mask=smask[:, None], other=0.0).to(tl.float32)
        grp = n * G + offs_c // CPG
        y = (x - tl.load(mean_ptr + grp)[None, :]) * tl.load(rstd_ptr + grp)[None, :]
        y = y * tl.load(g_ptr + offs_c).to(tl.float32)[None, :]
        y = y + tl.load(b_ptr + offs_c).to(tl.float32)[None, :]
        if SILU:
            y = _bf16(y)
            y = y / (1.0 + tl.exp(-y))
        tl.store(o_ptr + ptrs, y.to(tl.bfloat16), mask=smask[:, None])


def group_norm_bf16(x, norm, *, silu=False):
    """GroupNorm (+SiLU) of BF16 ``x`` (N, C, H, W), written channels-last."""
    x = _channels_last(x)
    batch, channels, height, width = x.shape
    mean, rstd = group_norm_stats(x, norm.num_groups, norm.eps)
    out = torch.empty_like(x)
    cpg, block_c = _group_block(channels, norm.num_groups)
    _group_norm_kernel[(triton.cdiv(height * width, 64), batch)](
        x,
        mean,
        rstd,
        norm.weight,
        norm.bias,
        out,
        height * width,
        channels,
        norm.num_groups,
        CPG=cpg,
        SILU=silu,
        BLOCK_S=64,
        BLOCK_C=block_c,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return out


# ------------------------------------------------------------------------- one-head attention
@triton.jit
def _softmax_rows_kernel(s_ptr, p_ptr, N, scale, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = tl.full([BLOCK], float("-inf"), tl.float32)
    total = tl.zeros([BLOCK], tl.float32)
    for c in range(0, N, BLOCK):
        x = tl.load(s_ptr + row * N + c + offs, mask=c + offs < N, other=float("-inf")) * scale
        m_new = tl.maximum(m, x)
        alpha = tl.where(m_new > float("-inf"), tl.exp(m - m_new), 1.0)
        total = total * alpha + tl.where(x > float("-inf"), tl.exp(x - m_new), 0.0)
        m = m_new
    row_max = tl.max(m, 0)
    inv = 1.0 / tl.sum(total * tl.exp(m - row_max), 0)
    for c in range(0, N, BLOCK):
        x = tl.load(s_ptr + row * N + c + offs, mask=c + offs < N, other=float("-inf")) * scale
        p = tl.exp(x - row_max) * inv
        tl.store(p_ptr + row * N + c + offs, p.to(tl.bfloat16), mask=c + offs < N)


def materialized_attention(q, k, v, scale, *, chunk=4096):
    """``softmax(q k^T * scale) v`` of one head; ``q``/``k``/``v``: BF16 ``(L, D)``.

    Per chunk of query rows: FP32 logits from a BF16 GEMM, BF16 probabilities from a row softmax,
    then ``P v``. Needs a Torch version whose ``torch.mm`` accepts ``out_dtype``.
    """
    out = torch.empty_like(q)
    kt = k.t()
    for c0 in range(0, q.shape[0], chunk):
        logits = torch.mm(q[c0 : c0 + chunk], kt, out_dtype=torch.float32)
        probs = torch.empty(logits.shape, dtype=torch.bfloat16, device=q.device)
        _softmax_rows_kernel[(logits.shape[0],)](
            logits,
            probs,
            logits.shape[1],
            float(scale),
            BLOCK=1024,
            num_warps=8,
            enable_fp_fusion=True,
        )
        del logits
        torch.mm(probs, v, out=out[c0 : c0 + chunk])
    return out
