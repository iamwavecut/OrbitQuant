"""Diffusers ``AutoencoderKL`` (the FLUX.1 VAE of Kandinsky ImageSR 2.0) on INT8 kernels.

``install_autoencoder_kl_int8(vae)`` replaces, for CUDA BF16 inference without gradients:

* ``ResnetBlock2D`` blocks without a time embedding or resampling, whose two convolutions are
  3x3 with at least 128 channels: the GroupNorm statistics come from a two-pass Triton
  reduction, one kernel applies the GroupNorm affine and SiLU with the BF16 roundings of the
  eager path and writes the INT8 grid, the convolution runs as a W8A8 implicit GEMM
  (``triton_conv_int8``), and ``conv2`` adds the (1x1-shortcut) residual in its epilogue;
* ``Upsample2D`` (nearest 2x, then a 3x3 convolution) with the INT8 phase convolution, which
  never materializes the upsampled map;
* with ``extras=True``, ``conv_norm_out`` + ``conv_act`` with one GroupNorm+SiLU kernel and the
  mid-block attention with ``VaeAttentionProcessor``: one Q|K|V GEMM and
  ``materialized_attention`` (head width 512 has no flash or cuDNN SDPA kernel; the
  memory-efficient fallback is several times slower).

Weights are symmetric INT8 per output channel; activations have one absmax scale per position.
The INT8 paths change decoded values (about 53 dB PSNR against an FP32 decode of 1024 px tiles,
61 dB for the BF16 decoder). Downsampling, ``conv_in``/``conv_out`` and narrower convolutions
stay BF16. Returns an ``Installation`` with ``restore()``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from orbitquant.runtime._patches import Installation, begin, cached, previous_forward

_MARKER = "_orbitquant_autoencoder_kl_int8"
_INT8_MIN_CHANNELS = 128


def _conv_ok(conv) -> bool:
    return (
        isinstance(conv, torch.nn.Conv2d)
        and tuple(conv.kernel_size) == (3, 3)
        and tuple(conv.padding) == (1, 1)
        and tuple(conv.stride) == (1, 1)
        and tuple(conv.dilation) == (1, 1)
        and conv.groups == 1
        and conv.in_channels >= _INT8_MIN_CHANNELS
        and conv.out_channels >= _INT8_MIN_CHANNELS
    )


def _resnet_eligible(m) -> bool:
    return (
        m.upsample is None
        and m.downsample is None
        and m.time_emb_proj is None
        and m.output_scale_factor == 1.0
        and isinstance(m.norm1, torch.nn.GroupNorm)
        and isinstance(m.norm2, torch.nn.GroupNorm)
        and isinstance(m.nonlinearity, torch.nn.SiLU)
        and _conv_ok(m.conv1)
        and _conv_ok(m.conv2)
    )


def _upsample_eligible(m) -> bool:
    return (
        getattr(m, "use_conv", False)
        and not getattr(m, "use_conv_transpose", False)
        and getattr(m, "interpolate", True)
        and getattr(m, "norm", None) is None
        and isinstance(getattr(m, "conv", None), torch.nn.Conv2d)
        and tuple(m.conv.kernel_size) == (3, 3)
        and tuple(m.conv.padding) == (1, 1)
        and tuple(m.conv.stride) == (1, 1)
        and m.conv.groups == 1
    )


def _eligible(x) -> bool:
    return x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 4 and not torch.is_grad_enabled()


def _channels_last(x):
    from orbitquant.kernels.triton_conv_int8 import rows_layout

    return x if rows_layout(x) else x.contiguous(memory_format=torch.channels_last)


def _int8_weight(conv):
    from orbitquant.kernels.triton_conv_int8 import conv_weight_int8

    def build():
        wq, sw = conv_weight_int8(conv.weight.data)
        bias = conv.bias.data.float().contiguous() if conv.bias is not None else None
        return wq, sw, bias

    return cached(conv, conv.weight.device, build)


def _frames(out5):
    """(1, C, N, H, W) channels_last_3d -> (N, C, H, W) channels_last view."""
    return out5[0].transpose(0, 1)


def _video(x4):
    """(N, C, H, W) channels_last -> (1, C, N, H, W) channels_last_3d view."""
    return x4.transpose(0, 1)[None]


def _resnet_forward(self, input_tensor, temb=None, *args, **kwargs):
    if temb is not None or not _eligible(input_tensor):
        return previous_forward(self)(input_tensor, temb, *args, **kwargs)
    from orbitquant.kernels.triton_conv_int8 import conv_int8
    from orbitquant.kernels.triton_vae import group_norm_int8

    x = _channels_last(input_tensor)
    n, _, h, w = x.shape
    q, s, dims = group_norm_int8(x, self.norm1)
    wq, sw, b = _int8_weight(self.conv1)
    hidden = _frames(conv_int8(q, s, dims, wq, sw, b, (n, h, w), kernel=(1, 3, 3)))
    q, s, dims = group_norm_int8(hidden, self.norm2)
    residual = self.conv_shortcut(x) if self.conv_shortcut is not None else x
    wq, sw, b = _int8_weight(self.conv2)
    out = conv_int8(
        q,
        s,
        dims,
        wq,
        sw,
        b,
        (n, h, w),
        kernel=(1, 3, 3),
        residual=_video(_channels_last(residual)),
    )
    return _frames(out)


def _upsample_weights(self):
    from orbitquant.kernels.triton_conv_int8 import phase_weight_int8, phase_weights

    conv = self.conv

    def build():
        wq, sw = phase_weight_int8(phase_weights(conv.weight.data.float()))
        bias = conv.bias.data.float().contiguous() if conv.bias is not None else None
        return wq, sw, bias

    return cached(self, conv.weight.device, build)


def _upsample_forward(self, hidden_states, output_size=None, *args, **kwargs):
    if output_size is not None or not _eligible(hidden_states):
        return previous_forward(self)(hidden_states, output_size, *args, **kwargs)
    from orbitquant.kernels.triton_conv_int8 import phase_upsample_int8

    wq, sw, bias = _upsample_weights(self)
    return phase_upsample_int8(hidden_states, wq, sw, bias)


class GroupNormSiLU(torch.nn.Module):
    """``conv_norm_out`` followed by SiLU as one kernel (``conv_act`` becomes ``Identity``)."""

    def __init__(self, norm: torch.nn.GroupNorm):
        super().__init__()
        self.norm = norm

    def forward(self, x):
        if not _eligible(x):
            return F.silu(self.norm(x))
        from orbitquant.kernels.triton_vae import group_norm_bf16

        return group_norm_bf16(x, self.norm, silu=True)


class VaeAttentionProcessor:
    """``AttnProcessor2_0`` for one-head VAE self-attention on a 4D map: fused GroupNorm, one
    Q|K|V GEMM and ``materialized_attention``. Other calls use the processor it replaced."""

    def __init__(self, fallback):
        self.fallback = fallback

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        *args,
        **kwargs,
    ):
        if (
            encoder_hidden_states is not None
            or attention_mask is not None
            or attn.spatial_norm is not None
            or attn.heads != 1
            or attn.norm_q is not None
            or attn.norm_k is not None
            or attn.group_norm is None
            or not _eligible(hidden_states)
        ):
            return self.fallback(
                attn, hidden_states, encoder_hidden_states, attention_mask, temb, *args, **kwargs
            )
        from orbitquant.kernels.triton_vae import group_norm_bf16, materialized_attention

        residual = hidden_states
        n, c, h, w = hidden_states.shape
        normed = group_norm_bf16(hidden_states, attn.group_norm)
        rows = normed.permute(0, 2, 3, 1).reshape(n, h * w, c)

        def build():
            weight = torch.cat([attn.to_q.weight, attn.to_k.weight, attn.to_v.weight])
            biases = [attn.to_q.bias, attn.to_k.bias, attn.to_v.bias]
            bias = torch.cat(biases) if all(b is not None for b in biases) else None
            return weight.contiguous(), bias

        qkv = F.linear(rows, *cached(attn, attn.to_q.weight.device, build))
        out = torch.empty((n, h * w, c), dtype=torch.bfloat16, device=rows.device)
        for i in range(n):
            q, k, v = qkv[i].split(c, dim=-1)
            out[i] = materialized_attention(q, k, v.contiguous(), attn.scale)
        out = attn.to_out[0](out).view(n, h, w, c).permute(0, 3, 1, 2)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


def install_autoencoder_kl_int8(
    vae, *, encoder: bool = True, decoder: bool = True, upsample: bool = True, extras: bool = True
) -> Installation:
    """INT8 resnet-block convolutions (and phase upsampling, the fused output norm and the
    materialized mid-block attention) in the encoder and/or decoder of a Diffusers
    ``AutoencoderKL``. Install before CPU offload hooks."""
    installation = begin(vae, _MARKER)
    scopes = ([vae.encoder] if encoder else []) + ([vae.decoder] if decoder else [])
    for scope in scopes:
        for m in scope.modules():
            name = type(m).__name__
            if name == "ResnetBlock2D" and _resnet_eligible(m):
                installation.patch_forward(m, _resnet_forward, "resnet_blocks")
                installation.count("int8_convolutions", 2)
            elif name == "Upsample2D" and upsample and _upsample_eligible(m):
                installation.patch_forward(m, _upsample_forward, "phase_upsamples")
            elif name == "Attention" and extras and hasattr(m, "processor"):
                original = m.processor
                m.set_processor(VaeAttentionProcessor(original))
                installation.count("attention")
                installation.on_restore(lambda m=m, original=original: m.set_processor(original))
        if (
            extras
            and isinstance(getattr(scope, "conv_norm_out", None), torch.nn.GroupNorm)
            and isinstance(getattr(scope, "conv_act", None), torch.nn.SiLU)
        ):
            installation.set(
                scope, "conv_norm_out", GroupNormSiLU(scope.conv_norm_out), "output_norms"
            )
            installation.set(scope, "conv_act", torch.nn.Identity())
    return installation
