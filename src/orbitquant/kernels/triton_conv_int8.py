"""W8A8 stride-1 convolutions as shifted implicit GEMMs (Triton), for VAE decoders and encoders.

Activations are padded channels-last INT8 grids: ``rows = T * Hp * Wp`` rows of ``C`` channels
(batch one; a 4D batch is laid out as ``T`` frames) with one FP32 absmax scale per grid position
and zero rows on the spatial padding. Row ``r = t*Hp*Wp + h*Wp + w`` of the output reads input
rows ``r + dt*Hp*Wp + dh*Wp + dw``, so every kernel tap is a plain GEMM over a shifted row range.
Per tap the kernel accumulates an INT32 dot over the input channels, scales it by the input
rows' scales and adds it to an FP32 accumulator; the per-output-channel weight scale, the bias,
a BF16 rounding and an optional BF16 residual come last. Rows on the padding columns are
computed and discarded (``Hp * Wp / (H * W)`` extra work).

``phase_upsample_int8`` computes "nearest 2x upsampling, then a 3x3 convolution" as four 2x2
convolutions of the low-resolution grid, one per output phase: an output pixel of a 3x3
convolution over a nearest-2x map reads only 2x2 distinct low-resolution pixels, so the four
phase kernels hold summed taps (16 instead of 36 multiply-adds per low-resolution pixel and
channel pair) and the upsampled map is never materialized.

Weights are symmetric INT8 per output channel (per phase and output channel for the phase form).
"""

from __future__ import annotations

import torch

from orbitquant.kernels.triton_cuda import _load_triton
from orbitquant.kernels.triton_int8_gemm import autotune

triton, tl = _load_triton()

from triton.language.extra import libdevice  # noqa: E402

# Spare zero rows after a grid: shifted tap loads of the last tile stay in bounds.
GRID_SLACK_ROWS = 16
# Output phase (py or px) -> low-resolution tap (0 or 1) of each kernel row/column 0..2.
_PHASE_TAP = {0: (0, 1, 1), 1: (0, 0, 1)}

_SHAPES = (
    (128, 128, 64, 8, 3),
    (128, 128, 128, 8, 3),
    (128, 256, 64, 8, 3),
    (256, 128, 64, 8, 3),
    (128, 64, 128, 4, 4),
    (64, 128, 128, 4, 4),
    (128, 128, 64, 4, 4),
    (256, 128, 128, 8, 3),
)


def _configs():
    return [
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
        for bm, bn, bk, w, s in _SHAPES
    ]


def rows_layout(x: torch.Tensor) -> bool:
    """Whether ``x`` (N, C, *spatial) stores the channels of each position contiguously."""
    if x.dim() == 5:
        return x.stride(1) == 1 and x.is_contiguous(memory_format=torch.channels_last_3d)
    return x.dim() == 4 and x.stride(1) == 1 and x.is_contiguous(memory_format=torch.channels_last)


def empty_grid(frames: int, hp: int, wp: int, channels: int, ph: int, pw: int, device):
    """INT8 grid rows and scales with zeroed spatial padding and slack rows; the interior is
    left for a kernel to write. Returns ``(q, s, q_view[T, Hp, Wp, C], s_view[T, Hp, Wp])``."""
    rows = frames * hp * wp
    q = torch.empty((rows + GRID_SLACK_ROWS, channels), dtype=torch.int8, device=device)
    s = torch.empty((rows + GRID_SLACK_ROWS,), dtype=torch.float32, device=device)
    q[rows:] = 0
    s[rows:] = 0
    qg, sg = q[:rows].view(frames, hp, wp, channels), s[:rows].view(frames, hp, wp)
    for view in (qg, sg):
        if ph:
            view[:, :ph] = 0
            view[:, hp - ph :] = 0
        if pw:
            view[:, :, :pw] = 0
            view[:, :, wp - pw :] = 0
    return q, s, qg, sg


@triton.jit
def _quant_pad_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    C,
    S,
    H,
    W,
    Hp,
    Wp,
    PH,
    PW,
    CL: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    smask = offs_s < S
    amax = tl.zeros([BLOCK_S], tl.float32)
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        m = (offs_c[:, None] < C) & smask[None, :]
        if CL:
            ptrs = offs_s[None, :].to(tl.int64) * C + offs_c[:, None]
        else:
            ptrs = offs_c[:, None].to(tl.int64) * S + offs_s[None, :]
        x = tl.load(x_ptr + ptrs, mask=m, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
    inv = tl.where(amax > 0, 127.0 / amax, 0.0)
    hw = H * W
    t = offs_s // hw
    rem = offs_s - t * hw
    h = rem // W
    w = rem - h * W
    row = (t * Hp + (h + PH)) * Wp + (w + PW)
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        m = (offs_c[:, None] < C) & smask[None, :]
        if CL:
            ptrs = offs_s[None, :].to(tl.int64) * C + offs_c[:, None]
        else:
            ptrs = offs_c[:, None].to(tl.int64) * S + offs_s[None, :]
        x = tl.load(x_ptr + ptrs, mask=m, other=0.0).to(tl.float32)
        q = libdevice.rint(x * inv[None, :])
        tl.store(q_ptr + row[None, :].to(tl.int64) * C + offs_c[:, None], q.to(tl.int8), mask=m)
    tl.store(s_ptr + row, amax / 127.0, mask=smask)


def quantize_padded(x: torch.Tensor, ph: int = 1, pw: int = 1):
    """BF16 ``x`` (1, C, T, H, W) or (N, C, H, W) as an INT8 grid with spatial zero padding.

    Returns ``(q [rows + slack, C] int8, s [rows + slack] fp32, (T, Hp, Wp))``; a 4D batch
    becomes ``T = N`` frames.
    """
    if x.dim() == 4:
        frames, channels, height, width = x.shape
    elif x.dim() == 5 and x.shape[0] == 1:
        _, channels, frames, height, width = x.shape
    else:
        raise ValueError("expected (1, C, T, H, W) or (N, C, H, W)")
    cl = rows_layout(x)
    if not cl:
        if x.dim() == 4 and frames > 1:  # NCHW frames are not channel-major over the whole batch
            x = x.contiguous(memory_format=torch.channels_last)
            cl = True
        else:
            x = x.contiguous()
    hp, wp = height + 2 * ph, width + 2 * pw
    q, s, _, _ = empty_grid(frames, hp, wp, channels, ph, pw, x.device)
    positions = frames * height * width
    block_s = 64 if cl else 128
    block_c = min(64, triton.next_power_of_2(channels)) if cl else 16
    _quant_pad_kernel[(triton.cdiv(positions, block_s),)](
        x,
        q,
        s,
        channels,
        positions,
        height,
        width,
        hp,
        wp,
        ph,
        pw,
        CL=cl,
        BLOCK_S=block_s,
        BLOCK_C=block_c,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return q, s, (frames, hp, wp)


def conv_weight_int8(weight: torch.Tensor):
    """Conv weight (Cout, Cin, kh, kw) or (Cout, Cin, kt, kh, kw) -> ``Wq [taps, Cin, Cout]`` INT8
    and ``(Cout,)`` FP32 scales (symmetric per output channel)."""
    if weight.dim() == 4:
        weight = weight[:, :, None]
    cout, cin = weight.shape[:2]
    w = weight.float()
    scale = w.reshape(cout, -1).abs().amax(1).clamp_min(1e-12) / 127.0
    q = torch.round(w / scale[:, None, None, None, None]).clamp(-127, 127).to(torch.int8)
    return q.permute(2, 3, 4, 1, 0).reshape(-1, cin, cout).contiguous(), scale.contiguous()


@triton.jit
def _conv_kernel(
    xq_ptr,
    sx_ptr,
    wq_ptr,
    sw_ptr,
    b_ptr,
    r_ptr,
    o_ptr,
    R_out,
    R_in,
    Cin,
    Cout,
    Hp,
    Wp,
    H,
    W,
    KT,
    KH: tl.constexpr,
    KW: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for tap in range(KT):
        dt = tap // (KH * KW)
        dhw = tap - dt * (KH * KW)
        dh = dhw // KW
        off = (dt * Hp + dh) * Wp + (dhw - dh * KW)
        src = rows + off
        smask = src < R_in
        acc_i = tl.zeros([BLOCK_M, BLOCK_N], tl.int32)
        for k0 in range(0, Cin, BLOCK_K):
            a = tl.load(
                xq_ptr + src[:, None].to(tl.int64) * Cin + (k0 + ks)[None, :],
                mask=smask[:, None] & ((k0 + ks)[None, :] < Cin),
                other=0,
            )
            b = tl.load(
                wq_ptr + (tap * Cin + k0 + ks)[:, None].to(tl.int64) * Cout + cols[None, :],
                mask=((k0 + ks)[:, None] < Cin) & (cols[None, :] < Cout),
                other=0,
            )
            acc_i = tl.dot(a, b, acc_i, out_dtype=tl.int32)
        sx = tl.load(sx_ptr + src, mask=smask, other=0.0)
        acc += acc_i.to(tl.float32) * sx[:, None]
    acc = acc * tl.load(sw_ptr + cols, mask=cols < Cout, other=0.0)[None, :]
    if HAS_BIAS:
        acc += tl.load(b_ptr + cols, mask=cols < Cout, other=0.0).to(tl.float32)[None, :]
    acc = acc.to(tl.bfloat16).to(tl.float32)
    hw = Hp * Wp
    t = rows // hw
    rem = rows - t * hw
    h = rem // Wp
    w = rem - h * Wp
    valid = (rows < R_out) & (h < H) & (w < W)
    optr = ((t * H + h) * W + w)[:, None].to(tl.int64) * Cout + cols[None, :]
    omask = valid[:, None] & (cols[None, :] < Cout)
    if HAS_RES:
        acc = acc + tl.load(r_ptr + optr, mask=omask, other=0.0).to(tl.float32)
    tl.store(o_ptr + optr, acc.to(tl.bfloat16), mask=omask)


_conv = autotune(_configs(), ["Cin", "Cout", "KT"])(_conv_kernel)


def conv_int8(q, s, grid_dims, wq, sw, bias, out_dims, kernel=(3, 3, 3), residual=None):
    """Convolution of an INT8 grid ``(q, s)`` of ``grid_dims = (Tp, Hp, Wp)`` with
    ``conv_weight_int8`` weights. The grid holds every padding row the kernel ``(kt, kh, kw)``
    reads, so the output ``out_dims = (T, H, W)`` has ``Tp = T + kt - 1``, ``Hp >= H + kh - 1``
    and ``Wp >= W + kw - 1``.

    ``bias``: FP32 ``(Cout,)`` or None; ``residual``: BF16 ``(1, Cout, T, H, W)`` added after the
    BF16 rounding of the convolution. Returns BF16 ``(1, Cout, T, H, W)`` channels_last_3d.
    """
    _, hp, wp = grid_dims
    frames, height, width = out_dims
    taps, cin, cout = wq.shape
    if taps != kernel[0] * kernel[1] * kernel[2] or q.shape[1] != cin:
        raise ValueError("weight taps or channels do not match the kernel and the grid")
    out = torch.empty(
        (1, cout, frames, height, width),
        dtype=torch.bfloat16,
        device=q.device,
        memory_format=torch.channels_last_3d,
    )
    if residual is not None:
        residual = residual.contiguous(memory_format=torch.channels_last_3d)
    rows_out = frames * hp * wp

    def grid(meta):
        return (triton.cdiv(rows_out, meta["BLOCK_M"]), triton.cdiv(cout, meta["BLOCK_N"]))

    _conv[grid](
        q,
        s,
        wq,
        sw,
        bias if bias is not None else sw,
        residual if residual is not None else out,
        out,
        rows_out,
        q.shape[0],
        cin,
        cout,
        hp,
        wp,
        height,
        width,
        taps,
        KH=kernel[1],
        KW=kernel[2],
        HAS_BIAS=bias is not None,
        HAS_RES=residual is not None,
        enable_fp_fusion=True,
    )
    return out


# ------------------------------------------------------------------ sub-pixel (phase) upsampling
def phase_weights(w3: torch.Tensor) -> torch.Tensor:
    """(Cout, Cin, 3, 3) kernel applied to a nearest-2x map -> (4 phases, 4 taps, Cout, Cin).

    Phase ``p = 2*py + px`` produces output pixel ``(2i + py, 2j + px)``; tap ``2*a + b`` reads
    low-resolution pixel ``(i - 1 + a + py, j - 1 + b + px)``.
    """
    cout, cin = w3.shape[:2]
    out = w3.new_zeros(4, 4, cout, cin)
    for py in (0, 1):
        for px in (0, 1):
            for ky in range(3):
                for kx in range(3):
                    tap = _PHASE_TAP[py][ky] * 2 + _PHASE_TAP[px][kx]
                    out[py * 2 + px, tap] += w3[:, :, ky, kx]
    return out


def phase_weight_int8(wp: torch.Tensor):
    """(4, 4, Cout, Cin) phase kernels -> ``Wq (4, 4, Cin, Cout)`` INT8 and ``(4, Cout)`` FP32
    scales (symmetric per phase and output channel)."""
    scale = wp.abs().amax(dim=(1, 3)).clamp_min(1e-12) / 127.0
    q = torch.round(wp / scale[:, None, :, None]).clamp(-127, 127).to(torch.int8)
    return q.permute(0, 1, 3, 2).contiguous(), scale.contiguous()


@triton.jit
def _phase_kernel(
    xq_ptr,
    sx_ptr,
    wq_ptr,
    sw_ptr,
    b_ptr,
    r_ptr,
    o_ptr,
    R_out,
    R_in,
    Cin,
    Cout,
    Hp,
    Wp,
    H,
    W,
    HAS_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    p = tl.program_id(2)
    py = p // 2
    px = p - py * 2
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for tap in tl.static_range(4):
        src = rows + (tap // 2 + py) * Wp + (tap % 2 + px)
        smask = src < R_in
        acc_i = tl.zeros([BLOCK_M, BLOCK_N], tl.int32)
        wbase = (p * 4 + tap) * Cin
        for k0 in range(0, Cin, BLOCK_K):
            a = tl.load(
                xq_ptr + src[:, None].to(tl.int64) * Cin + (k0 + ks)[None, :],
                mask=smask[:, None] & ((k0 + ks)[None, :] < Cin),
                other=0,
            )
            b = tl.load(
                wq_ptr + (wbase + k0 + ks)[:, None].to(tl.int64) * Cout + cols[None, :],
                mask=((k0 + ks)[:, None] < Cin) & (cols[None, :] < Cout),
                other=0,
            )
            acc_i = tl.dot(a, b, acc_i, out_dtype=tl.int32)
        sx = tl.load(sx_ptr + src, mask=smask, other=0.0)
        acc += acc_i.to(tl.float32) * sx[:, None]
    acc = acc * tl.load(sw_ptr + p * Cout + cols, mask=cols < Cout, other=0.0)[None, :]
    if HAS_BIAS:
        acc += tl.load(b_ptr + cols, mask=cols < Cout, other=0.0).to(tl.float32)[None, :]
    acc = acc.to(tl.bfloat16).to(tl.float32)
    hw = Hp * Wp
    t = rows // hw
    rem = rows - t * hw
    h = rem // Wp
    w = rem - h * Wp
    valid = (rows < R_out) & (h < H) & (w < W)
    cmask = valid[:, None] & (cols[None, :] < Cout)
    if HAS_RES:
        low = ((t * H + h) * W + w)[:, None].to(tl.int64) * Cout + cols[None, :]
        acc = acc + tl.load(r_ptr + low, mask=cmask, other=0.0).to(tl.float32)
    orow = (t * (2 * H) + 2 * h + py) * (2 * W) + 2 * w + px
    tl.store(
        o_ptr + orow[:, None].to(tl.int64) * Cout + cols[None, :], acc.to(tl.bfloat16), mask=cmask
    )


_phase = autotune(_configs(), ["Cin", "Cout", "HAS_RES"])(_phase_kernel)


def phase_upsample_int8(x, wq, sw, bias=None, residual=None):
    """``conv3x3(nearest2x(x))`` with ``phase_weight_int8`` weights, without the upsampled map.

    ``x``: BF16 (1, C, T, H, W) or (N, C, H, W); ``bias``: FP32 ``(Cout,)``; ``residual``: BF16
    low-resolution rows ``(T*H*W, Cout)`` (or ``(N*H*W, Cout)``) added to all four output pixels
    of each position after the BF16 rounding. Returns BF16 at twice the height and width, in the
    channels-last layout of the input rank.
    """
    q, s, (frames, hp, wp) = quantize_padded(x)
    height, width = hp - 2, wp - 2
    cin, cout = wq.shape[2], wq.shape[3]
    if q.shape[1] != cin:
        raise ValueError("weight channels do not match the input")
    if x.dim() == 5:
        shape, fmt = (1, cout, frames, 2 * height, 2 * width), torch.channels_last_3d
    else:
        shape, fmt = (frames, cout, 2 * height, 2 * width), torch.channels_last
    out = torch.empty(shape, dtype=torch.bfloat16, device=x.device, memory_format=fmt)
    rows_out = frames * hp * wp

    def grid(meta):
        return (triton.cdiv(rows_out, meta["BLOCK_M"]), triton.cdiv(cout, meta["BLOCK_N"]), 4)

    _phase[grid](
        q,
        s,
        wq,
        sw,
        bias if bias is not None else sw,
        residual if residual is not None else out,
        out,
        rows_out,
        q.shape[0],
        cin,
        cout,
        hp,
        wp,
        height,
        width,
        HAS_BIAS=bias is not None,
        HAS_RES=residual is not None,
        enable_fp_fusion=True,
    )
    return out
