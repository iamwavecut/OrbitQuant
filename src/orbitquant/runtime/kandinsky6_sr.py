"""Kandinsky 6.0 VSR 2.0 K-VAE and latent upscaler on fused and INT8 kernels.

``install_kandinsky6_sr_vae(vae)`` replaces, for CUDA BF16 inference without gradients:

* every channel RMSNorm, spatial norm (FiLM from ``zq``) and resnet-block norm with
  ``channel_rms_norm``: one kernel per norm instead of an FP32 copy, ``F.normalize`` and four
  elementwise passes. ``conv_y``/``conv_b`` are 1x1x1 convolutions, so they commute with the
  nearest upsampling of ``zq``; they run at latent resolution and the kernel reads the
  upsampled values through an index map. Values equal the eager path up to the order of the
  FP32 sum of squares;
* stride-1 causal convolutions with one convolution over ``[carried frames, segment]``, the
  spatial zero padding done by the convolution (the same sums as Diffusers' version, without
  its padded copy of the input);
* with ``int8=True``, the decoder resnet-block 3x3x3 convolutions with at least 128 input and
  output channels with W8A8 implicit GEMMs (``triton_conv_int8``): the norm writes the INT8
  grid directly and ``conv2`` adds the residual in its epilogue. Weights are symmetric INT8 per
  output channel; activations have one absmax scale per position. This changes decoded values
  (about 50 dB PSNR against the BF16 decoder on video tiles);
* with ``upsample=True``, the decoder ``Kandinsky6SRUpsample`` spatial part, ``linear(h + conv(h))``
  of the nearest-2x map ``h``, as ``nearest2x(Wl x) + (Wl Ws) * nearest2x(x) + (Wl bs + bl)``: a
  1x1 GEMM at low resolution plus an INT8 phase convolution with the composite kernel
  (``phase_upsample_int8``). The temporal part of time-compressing levels stays BF16.

``install_kandinsky6_sr_upscaler(upscaler)`` applies the norm fusion to the latent upscaler's
modulated norms, residual blocks and output heads.

Both return an ``Installation`` with ``restore()``. Batch-one inputs only take the INT8 paths;
other inputs, CPU tensors, other dtypes and gradient-enabled calls keep the original forwards.
Validated against Diffusers commit ``08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from orbitquant.runtime._patches import Installation, begin, cached, previous_forward

_MARKER_VAE = "_orbitquant_kandinsky6_sr_vae"
_MARKER_UPSCALER = "_orbitquant_kandinsky6_sr_upscaler"
_INT8_MIN_CHANNELS = 128


def _eligible(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype == torch.bfloat16 and not torch.is_grad_enabled()


def _original(module):
    return previous_forward(module)


def _kernels():
    from orbitquant.kernels import triton_vae

    return triton_vae


# ------------------------------------------------------------------------- nearest index maps
_INDEX: dict[tuple, torch.Tensor] = {}


def _nearest_source(out_size: int, in_size: int, device) -> torch.Tensor:
    """Source indices of ``mode="nearest"`` resizing ``in_size`` to ``out_size``, computed by
    PyTorch's own upsampling kernel so that the float arithmetic matches."""
    src = torch.arange(in_size, device=device, dtype=torch.float32).view(1, 1, in_size, 1, 1)
    out = F.interpolate(src, size=(out_size, 1, 1), mode="nearest")
    return out.view(-1).to(torch.int64)


def gather_index(low_thw, out_thw, first_segment: bool, device) -> torch.Tensor:
    """Flat low-resolution position of every ``(t, h, w)`` of ``out_thw``, as the K-VAE spatial
    norm places the nearest-upsampled ``zq`` (first segment: output frame 0 reads latent frame 0,
    the remaining frames read latent frames 1..)."""
    key = (tuple(low_thw), tuple(out_thw), bool(first_segment), str(device))
    index = _INDEX.get(key)
    if index is not None:
        return index
    (tz, hz, wz), (t, h, w) = low_thw, out_thw
    if first_segment and tz > 1:
        it = torch.cat(
            [
                torch.zeros(1, dtype=torch.int64, device=device),
                1 + _nearest_source(t - 1, tz - 1, device),
            ]
        )
    elif first_segment:
        it = torch.zeros(t, dtype=torch.int64, device=device)
    else:
        it = _nearest_source(t, tz, device)
    ih, iw = _nearest_source(h, hz, device), _nearest_source(w, wz, device)
    flat = it[:, None, None] * (hz * wz) + ih[None, :, None] * wz + iw[None, None, :]
    index = _INDEX[key] = flat.reshape(-1).to(torch.int32)
    return index


# ------------------------------------------------------------------------------------- norms
def _rms_forward(self, hidden_states):
    if not _eligible(hidden_states):
        return _original(self)(hidden_states)
    return _kernels().channel_rms_norm(hidden_states, self.gamma, self.scale)


def _film(norm, hidden_states, zq, cache):
    """FiLM tensors of a ``Kandinsky6SRSpatialNorm3D`` at latent resolution and their index map."""
    first = cache["is_first_segment"]
    if first and zq.size(2) == 1:
        zq = zq[:, :, :1]
    y, b = norm.conv_y(zq), norm.conv_b(zq)
    index = gather_index(zq.shape[2:], hidden_states.shape[2:], first, hidden_states.device)
    cache["is_first_segment"] = False
    return y, b, index


def _spatial_norm(norm, hidden_states, zq, cache, silu=False):
    y, b, index = _film(norm, hidden_states, zq, cache)
    layer = norm.norm_layer
    return _kernels().channel_rms_norm(
        hidden_states, layer.gamma, layer.scale, y, b, silu=silu, index=index
    )


def _spatial_forward(self, hidden_states, zq, cache):
    if not _eligible(hidden_states):
        return _original(self)(hidden_states, zq, cache)
    return _spatial_norm(self, hidden_states, zq, cache)


def _norm(norm, hidden_states, zq, cache, silu):
    if zq is None:
        return _kernels().channel_rms_norm(hidden_states, norm.gamma, norm.scale, silu=silu)
    return _spatial_norm(norm, hidden_states, zq, cache, silu=silu)


# -------------------------------------------------------------------------------- convolutions
def _causal_conv_forward(self, hidden_states, cache):
    """Stride-1 causal convolution over ``[carried frames, segment]``; the cache keeps the last
    ``k - 1`` unpadded frames (Diffusers keeps them padded; one call never mixes the forms)."""
    if not (_eligible(hidden_states) and self.time_stride == 1 and self.time_kernel_size > 1):
        return _original(self)(hidden_states, cache)
    from diffusers.models.autoencoders.autoencoder_kandinsky6_sr import CONV_CHUNK_ELEMENTS

    b, c, t, h, w = hidden_states.shape
    p = self.time_pad
    fmt = (
        torch.channels_last_3d
        if not hidden_states.is_contiguous()
        and hidden_states.is_contiguous(memory_format=torch.channels_last_3d)
        else torch.contiguous_format
    )
    full = torch.empty(
        (b, c, t + p, h, w),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
        memory_format=fmt,
    )
    full[:, :, :p] = hidden_states[:, :, :1] if cache["padding"] is None else cache["padding"]
    full[:, :, p:] = hidden_states
    conv = self.conv
    if full.numel() <= CONV_CHUNK_ELEMENTS:
        out = F.conv3d(full, conv.weight, conv.bias, 1, (0, self.height_pad, self.width_pad))
    else:
        out = conv(F.pad(full, (self.width_pad, self.width_pad, self.height_pad, self.height_pad)))
    cache["padding"] = full[:, :, -p:].clone()
    return out


def _int8_conv_eligible(causal) -> bool:
    conv = causal.conv
    return (
        causal.time_stride == 1
        and tuple(conv.kernel_size) == (3, 3, 3)
        and conv.in_channels >= _INT8_MIN_CHANNELS
        and conv.out_channels >= _INT8_MIN_CHANNELS
    )


def _int8_weight(causal):
    from orbitquant.kernels.triton_conv_int8 import conv_weight_int8

    conv = causal.conv

    def build():
        wq, sw = conv_weight_int8(conv.weight.data)
        bias = conv.bias.data.float().contiguous() if conv.bias is not None else None
        return wq, sw, bias

    return cached(causal, conv.weight.device, build)


def _int8_conv(norm, causal, hidden_states, zq, norm_cache, conv_cache, residual=None):
    """``causal(silu(norm(hidden_states)))`` with the norm writing the INT8 grid."""
    from orbitquant.kernels.triton_conv_int8 import conv_int8

    if zq is None:
        gamma, scale, y, b, index = norm.gamma, norm.scale, None, None, None
    else:
        y, b, index = _film(norm, hidden_states, zq, norm_cache)
        gamma, scale = norm.norm_layer.gamma, norm.norm_layer.scale
    q, s, dims, tail = _kernels().channel_rms_norm_int8(
        hidden_states, gamma, scale, y, b, index=index, front=conv_cache.get("oq_int8_tail")
    )
    conv_cache["oq_int8_tail"] = tail
    conv_cache["padding"] = True  # later segments are not first segments
    wq, sw, bias = _int8_weight(causal)
    _, _, t, h, w = hidden_states.shape
    return conv_int8(q, s, dims, wq, sw, bias, (t, h, w), residual=residual)


def _resnet_forward(self, hidden_states, cache, zq=None):
    if not _eligible(hidden_states) or (any(self._orbitquant_int8) and hidden_states.shape[0] != 1):
        return _original(self)(hidden_states, cache, zq)
    int8_1, int8_2 = self._orbitquant_int8
    spatial = zq is not None
    residual = hidden_states
    if int8_1:
        n1 = cache["norm1"] if spatial else None
        h = _int8_conv(self.norm1, self.conv1, hidden_states, zq, n1, cache["conv1"])
    else:
        h = _norm(self.norm1, hidden_states, zq, cache["norm1"] if spatial else None, True)
        h = self.conv1(h, cache["conv1"])
    if self.in_channels != self.out_channels:
        residual = self.nin_shortcut(residual)
    if int8_2:
        n2 = cache["norm2"] if spatial else None
        return _int8_conv(self.norm2, self.conv2, h, zq, n2, cache["conv2"], residual=residual)
    h = _norm(self.norm2, h, zq, cache["norm2"] if spatial else None, True)
    return residual + self.conv2(h, cache["conv2"])


# ------------------------------------------------------------------------------------ upsample
def _upsample_weights(self):
    from orbitquant.kernels.triton_conv_int8 import phase_weight_int8, phase_weights

    def build():
        ws = self.spatial_conv.weight.data.float()[:, :, 0]  # (C, C, 3, 3)
        wl = self.linear.weight.data.float()[:, :, 0, 0, 0]  # (C, C)
        bias = wl @ self.spatial_conv.bias.data.float() + self.linear.bias.data.float()
        wq, sw = phase_weight_int8(phase_weights(torch.einsum("om,mikl->oikl", wl, ws)))
        return wq, sw, bias.contiguous(), wl.to(torch.bfloat16).contiguous()

    return cached(self, self.spatial_conv.weight.device, build)


def _upsample_spatial_reference(self, hidden_states):
    hidden_states = F.interpolate(hidden_states, scale_factor=(1, 2, 2), mode="nearest")
    return self.linear(hidden_states + self.spatial_conv(hidden_states))


def _upsample_forward(self, hidden_states, cache):
    if not _eligible(hidden_states):
        return _original(self)(hidden_states, cache)
    from orbitquant.kernels.triton_conv_int8 import phase_upsample_int8, rows_layout

    if self.compress_time:
        repeated = hidden_states.repeat_interleave(2, dim=2)
        if cache["temporal_conv"]["padding"] is None:
            repeated = repeated[:, :, 1:]
        hidden_states = self.temporal_conv(repeated, cache["temporal_conv"]) + repeated
    if hidden_states.shape[0] != 1:
        return _upsample_spatial_reference(self, hidden_states)
    wq, sw, bias, wl = _upsample_weights(self)
    _, channels, t, h, w = hidden_states.shape
    x = hidden_states
    if not rows_layout(x):
        x = x.contiguous(memory_format=torch.channels_last_3d)
    residual = F.linear(x.permute(0, 2, 3, 4, 1).reshape(t * h * w, channels), wl)
    return phase_upsample_int8(x, wq, sw, bias, residual=residual)


# ---------------------------------------------------------------------------- latent upscaler
def _modulated_norm(self, hidden_states, zq, silu=False):
    kernels = _kernels()
    y, b = self.conv_y(zq), self.conv_b(zq)
    index = None
    if zq.shape[2:] != hidden_states.shape[2:]:
        index = gather_index(zq.shape[2:], hidden_states.shape[2:], False, hidden_states.device)
    return kernels.channel_rms_norm(
        hidden_states, self.norm.gamma, self.norm.scale, y, b, silu=silu, index=index
    )


def _modulated_norm_forward(self, hidden_states, zq):
    if not _eligible(hidden_states):
        return _original(self)(hidden_states, zq)
    return _modulated_norm(self, hidden_states, zq)


def _upscaler_block_forward(self, hidden_states, zq):
    if not _eligible(hidden_states):
        return _original(self)(hidden_states, zq)
    residual = self.conv1(_modulated_norm(self.norm1, hidden_states, zq, silu=True))
    residual = self.conv2(_modulated_norm(self.norm2, residual, zq, silu=True))
    return self.shortcut(hidden_states) + residual


def _upscaler_head_forward(self, hidden_states, zq):
    if not _eligible(hidden_states):
        return _original(self)(hidden_states, zq)
    return self.conv(_modulated_norm(self.norm, hidden_states, zq, silu=True))


_VAE_PATCHES = {
    "Kandinsky6SRCausalConv3d": ("causal_convolutions", _causal_conv_forward),
    "Kandinsky6VAERMSNorm": ("norms", _rms_forward),
    "Kandinsky6SRSpatialNorm3D": ("spatial_norms", _spatial_forward),
    "Kandinsky6SRResnetBlock3D": ("resnet_blocks", _resnet_forward),
}
_UPSCALER_PATCHES = {
    "Kandinsky6SRLatentUpscalerModulatedNorm": ("modulated_norms", _modulated_norm_forward),
    "Kandinsky6SRLatentUpscalerResidualBlock": ("residual_blocks", _upscaler_block_forward),
    "Kandinsky6SRLatentUpscalerOutputHead": ("output_heads", _upscaler_head_forward),
}


def _patch(installation, module, kind, fn):
    installation.patch_forward(module, fn, kind)


def install_kandinsky6_sr_vae(
    vae, *, int8: bool = True, upsample: bool = True, channels_last: bool = True
) -> Installation:
    """Fused norms and causal convolutions for the whole K-VAE; INT8 resnet-block convolutions
    and phase upsampling in the decoder. ``channels_last`` stores the 5D convolution weights
    channels_last_3d (the kernels read either layout). Install before CPU offload hooks."""
    installation = begin(vae, _MARKER_VAE)
    decoder = set(map(id, vae.decoder.modules())) if hasattr(vae, "decoder") else set()
    for module in vae.modules():
        name = type(module).__name__
        if name in _VAE_PATCHES:
            kind, fn = _VAE_PATCHES[name]
            if name == "Kandinsky6SRResnetBlock3D":
                in_decoder = int8 and id(module) in decoder
                convs = (module.conv1, module.conv2)
                flags = tuple(in_decoder and _int8_conv_eligible(c) for c in convs)
                installation.set(module, "_orbitquant_int8", flags)
                installation.count("int8_convolutions", sum(flags))
            _patch(installation, module, kind, fn)
        elif name == "Kandinsky6SRUpsample" and upsample and id(module) in decoder:
            _patch(installation, module, "phase_upsamples", _upsample_forward)
    if channels_last:
        _weights_channels_last(installation, vae)
    return installation


def install_kandinsky6_sr_upscaler(upscaler, *, channels_last: bool = False) -> Installation:
    """Fused modulated norms (+SiLU) for the latent upscaler (or its bank)."""
    installation = begin(upscaler, _MARKER_UPSCALER)
    for module in upscaler.modules():
        entry = _UPSCALER_PATCHES.get(type(module).__name__)
        if entry is not None:
            _patch(installation, module, *entry)
    if channels_last:
        _weights_channels_last(installation, upscaler)
    return installation


def _weights_channels_last(installation, root):
    """channels_last_3d weights for every 5D convolution; ``restore()`` brings back the layout."""
    changed = []
    for m in root.modules():
        if isinstance(m, torch.nn.Conv3d) and m.weight.is_contiguous():
            m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last_3d)
            changed.append(m)
    installation.count("channels_last_weights", len(changed))

    def undo():
        for m in changed:
            m.weight.data = m.weight.data.contiguous()

    installation.on_restore(undo)
