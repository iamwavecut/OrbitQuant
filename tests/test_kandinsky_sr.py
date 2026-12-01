import math
import types

import pytest
import torch
import torch.nn.functional as F
from torch import nn

pytest.importorskip("triton")
from orbitquant.fused.families import (  # noqa: E402
    adapter_for_class,
    adapter_for_family,
    kandinsky_sr,
)
from orbitquant.kernels import available_backends  # noqa: E402
from orbitquant.kernels import triton_conv_int8 as conv  # noqa: E402
from orbitquant.runtime import kandinsky6_sr  # noqa: E402


def _require_cuda():
    if not torch.cuda.is_available() or not available_backends()["triton_cuda"]:
        pytest.skip("CUDA/Triton backend is not available")


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_family_is_registered_for_both_transformers():
    assert adapter_for_family("kandinsky_sr") is kandinsky_sr
    assert adapter_for_class("KandinskyImageSRBakedTransformer3DModel") is kandinsky_sr
    assert adapter_for_class("Kandinsky6SRTransformer3DModel") is kandinsky_sr


def test_block_kind_follows_the_transformer_class():
    for name, kind in (
        ("KandinskyImageSRBakedTransformer3DModel", "isr"),
        ("Kandinsky6SRTransformer3DModel", "vsr"),
    ):
        model = type(name, (nn.Module,), {})()
        model.visual_transformer_blocks = nn.ModuleList([nn.Module() for _ in range(2)])
        assert kandinsky_sr.blocks(model) == [
            (f"visual_transformer_blocks.{i}", kind) for i in (0, 1)
        ]


def test_groups_name_the_feed_forward_of_each_kind():
    isr, vsr = kandinsky_sr.groups("isr", None), kandinsky_sr.groups("vsr", None)
    assert list(isr) == list(vsr) == ["qkv", "attn_out", "ff_in", "ff_out"]
    assert [s.path for s in isr["qkv"].sources] == [
        "self_attention.to_query",
        "self_attention.to_key",
        "self_attention.to_value",
    ]
    assert isr["ff_in"].sources[0].path == "feed_forward.in_layer"
    assert isr["ff_out"].sources[0].path == "feed_forward.out_layer"
    assert vsr["ff_in"].sources[0].path == "feed_forward.net.0.proj"
    assert vsr["ff_out"].sources[0].path == "feed_forward.net.2"


def _nabla_reference(q, k, sta, thr, block=64):
    """Diffusers ``nabla_block_mask`` (transformer_kandinsky6_sr) up to the BlockMask."""
    b, h, s, d = q.shape
    qa = q.reshape(b, h, s // block, block, d).mean(-2)
    ka = k.reshape(b, h, s // block, block, d).mean(-2).transpose(-2, -1)
    attn_map = torch.softmax((qa @ ka) / math.sqrt(d), dim=-1)
    vals, inds = attn_map.sort(-1)
    mask = (vals.cumsum_(-1) >= 1 - thr).int().gather(-1, inds.argsort(-1))
    return torch.logical_or(mask, sta)


@pytest.mark.parametrize("threshold", [0.1, 0.5, 0.9])
def test_nabla_selection_matches_the_diffusers_block_mask(threshold):
    torch.manual_seed(0)
    seq, heads, dim = 64 * 12, 3, 16
    query = torch.randn(1, seq, heads, dim)
    key = torch.randn(1, seq, heads, dim) * 2
    sta = torch.rand(heads, seq // 64, seq // 64) < 0.2
    count, index = kandinsky_sr.nabla_selection(query, key, sta, threshold)
    expected = _nabla_reference(query.transpose(1, 2), key.transpose(1, 2), sta, threshold)[0]
    assert torch.equal(count, expected.sum(-1).to(torch.int32))
    selected = torch.zeros_like(expected)
    for h in range(heads):
        for i in range(seq // 64):
            selected[h, i, index[h, i, : count[h, i]].long()] = True
    assert torch.equal(selected, expected)


def test_phase_weights_reproduce_a_convolution_of_the_nearest_upsampled_map():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 7, 6, dtype=torch.float64)
    w3 = torch.randn(4, 5, 3, 3, dtype=torch.float64)
    expected = F.conv2d(F.interpolate(x, scale_factor=2, mode="nearest"), w3, padding=1)
    wp = conv.phase_weights(w3)  # (phase, tap, Cout, Cin)
    xp = F.pad(x, (1, 1, 1, 1))
    out = torch.empty_like(expected)
    for p in range(4):
        py, px = divmod(p, 2)
        kernel = wp[p].view(2, 2, 4, 5).permute(2, 3, 0, 1)
        out[:, :, py::2, px::2] = F.conv2d(xp[:, :, py : py + 8, px : px + 7], kernel)
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("first", [True, False])
def test_gather_index_places_latent_values_as_nearest_interpolation(first):
    low, out = (3, 4, 5), (9, 8, 10)
    values = torch.arange(math.prod(low), dtype=torch.float32).view(1, 1, *low)
    if first:
        rest = F.interpolate(values[:, :, 1:], size=(out[0] - 1, *out[1:]), mode="nearest")
        first_frame = F.interpolate(values[:, :, :1], size=(1, *out[1:]), mode="nearest")
        expected = torch.cat([first_frame, rest], dim=2)
    else:
        expected = F.interpolate(values, size=out, mode="nearest")
    index = kandinsky6_sr.gather_index(low, out, first, "cpu")
    assert torch.equal(values.reshape(-1)[index.long()], expected.reshape(-1))


def test_conv_weight_int8_lays_out_taps_by_input_channel():
    torch.manual_seed(0)
    weight = torch.randn(6, 4, 3, 3, 3)
    wq, sw = conv.conv_weight_int8(weight)
    assert wq.shape == (27, 4, 6) and wq.dtype == torch.int8 and sw.shape == (6,)
    restored = (wq.float() * sw).reshape(3, 3, 3, 4, 6).permute(4, 3, 0, 1, 2)
    assert (restored - weight).abs().max() <= sw.max() / 2 + 1e-6
    wq2, _ = conv.conv_weight_int8(weight[:, :, 0])
    assert wq2.shape == (9, 4, 6)


# ----------------------------------------------------------------------------------------- CUDA
@pytest.mark.parametrize("kernel", [(3, 3, 3), (1, 3, 3)])
def test_int8_convolution_tracks_fp32(kernel):
    _require_cuda()
    from orbitquant.kernels.triton_vae import channel_rms_norm_int8

    torch.manual_seed(0)
    c, t, h, w = 128, 3, 12, 20
    kt = kernel[0]
    x = (torch.randn(1, c, t, h, w, device="cuda") * 2).to(torch.bfloat16)
    weight = torch.randn(160, c, *kernel, device="cuda") / math.sqrt(c * kt * 9)
    bias = torch.randn(160, device="cuda") * 0.1
    residual = torch.randn(1, 160, t, h, w, device="cuda", dtype=torch.bfloat16)
    gamma = torch.ones(c, device="cuda")
    q, s, dims, _ = channel_rms_norm_int8(x, gamma, 1.0, silu=False, time_pad=kt - 1)
    wq, sw = conv.conv_weight_int8(weight)
    out = conv.conv_int8(q, s, dims, wq, sw, bias, (t, h, w), kernel=kernel, residual=residual)
    normed = x.float() / x.float().norm(dim=1, keepdim=True)
    padded = torch.cat([normed[:, :, :1].expand(-1, -1, kt - 1, -1, -1), normed], dim=2)
    expected = F.conv3d(padded, weight, bias, padding=(0, 1, 1)) + residual.float()
    assert out.is_contiguous(memory_format=torch.channels_last_3d)
    assert _rel(out, expected) < 0.02


@pytest.mark.parametrize("rank", [4, 5])
def test_int8_phase_upsampling_tracks_fp32(rank):
    _require_cuda()
    torch.manual_seed(0)
    c, cout, h, w = 128, 144, 10, 14
    x = torch.randn(2 if rank == 4 else 1, c, *((h, w) if rank == 4 else (3, h, w)), device="cuda")
    x = x.to(torch.bfloat16)
    w3 = torch.randn(cout, c, 3, 3, device="cuda") / math.sqrt(9 * c)
    bias = torch.randn(cout, device="cuda") * 0.1
    wq, sw = conv.phase_weight_int8(conv.phase_weights(w3))
    out = conv.phase_upsample_int8(x, wq, sw, bias)
    frames = x.float() if rank == 4 else x.float()[0].transpose(0, 1)
    up = F.conv2d(F.interpolate(frames, scale_factor=2, mode="nearest"), w3, bias, padding=1)
    expected = up if rank == 4 else up.transpose(0, 1)[None]
    assert out.shape == expected.shape
    assert _rel(out, expected) < 0.02


@pytest.mark.parametrize("layout", ["contiguous", "channels_last"])
def test_channel_rms_norm_matches_the_eager_bf16_chain(layout):
    _require_cuda()
    from orbitquant.kernels.triton_vae import channel_rms_norm

    torch.manual_seed(0)
    c = 96
    x = (torch.randn(1, c, 3, 8, 10, device="cuda") * 3).to(torch.bfloat16)
    if layout == "channels_last":
        x = x.contiguous(memory_format=torch.channels_last_3d)
    gamma = (torch.rand(c, 1, 1, 1, device="cuda") + 0.5).to(torch.bfloat16)
    y = torch.randn(1, c, 2, 4, 5, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(1, c, 2, 4, 5, device="cuda", dtype=torch.bfloat16)
    index = kandinsky6_sr.gather_index((2, 4, 5), (3, 8, 10), True, "cuda")
    out = channel_rms_norm(x, gamma, c**0.5, y, b, silu=True, index=index)
    n = F.normalize(x.float(), dim=1).to(torch.bfloat16) * c**0.5 * gamma
    yu = y.reshape(1, c, -1)[:, :, index.long()].view_as(x)
    bu = b.reshape(1, c, -1)[:, :, index.long()].view_as(x)
    expected = F.silu(n * yu + bu)
    assert (out.float() - expected.float()).abs().max() <= 0.04 * expected.float().abs().max()
    assert _rel(out, expected) < 4e-3


def test_group_norm_kernels_match_pytorch():
    _require_cuda()
    from orbitquant.kernels.triton_vae import group_norm_bf16, group_norm_stats

    torch.manual_seed(0)
    norm = nn.GroupNorm(32, 256, eps=1e-6).cuda()
    with torch.no_grad():
        norm.weight.normal_(1, 0.2)
        norm.bias.normal_(0, 0.2)
    norm = norm.to(torch.bfloat16)
    x = (torch.randn(2, 256, 24, 40, device="cuda") * 2 + 0.5).to(torch.bfloat16)
    x = x.contiguous(memory_format=torch.channels_last)
    mean, _ = group_norm_stats(x, 32, 1e-6)
    torch.testing.assert_close(
        mean, x.float().reshape(2, 32, -1).mean(-1).flatten(), atol=1e-5, rtol=0
    )
    with torch.no_grad():
        expected = F.silu(norm(x))
    assert _rel(group_norm_bf16(x, norm, silu=True), expected) < 4e-3


def test_group_norm_statistics_are_the_same_in_every_run():
    _require_cuda()
    from orbitquant.kernels.triton_vae import group_norm_stats

    torch.manual_seed(0)
    x = (torch.randn(1, 128, 512, 512, device="cuda") * 3 + 1).to(torch.bfloat16)
    x = x.contiguous(memory_format=torch.channels_last)
    first = group_norm_stats(x, 32, 1e-6)
    for _ in range(4):
        for a, b in zip(first, group_norm_stats(x, 32, 1e-6), strict=True):
            assert torch.equal(a, b)


def test_materialized_attention_matches_sdpa():
    _require_cuda()
    from orbitquant.kernels.triton_vae import materialized_attention

    torch.manual_seed(0)
    q, k, v = (torch.randn(1500, 512, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    out = materialized_attention(q, k, v, 512**-0.5, chunk=512)
    expected = F.scaled_dot_product_attention(q.float()[None], k.float()[None], v.float()[None])[0]
    assert _rel(out, expected) < 1e-2


def test_int8_block_sparse_attention_matches_the_masked_reference():
    _require_cuda()
    from orbitquant.kernels.triton_sparse_attention import int8_block_sparse_attention_with_triton

    torch.manual_seed(0)
    seq, heads, dim = 64 * 8, 2, 64
    q, k, v = (
        torch.randn(1, seq, heads, dim, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    )
    sta = torch.eye(8, dtype=torch.bool, device="cuda").expand(heads, 8, 8)
    count, index = kandinsky_sr.nabla_selection(q, k, sta, 0.5)
    out = int8_block_sparse_attention_with_triton(q, k, v, count, index)
    blocks = torch.zeros(heads, 8, 8, dtype=torch.bool, device="cuda")
    for h in range(heads):
        for i in range(8):
            blocks[h, i, index[h, i, : count[h, i]].long()] = True
    mask = blocks.repeat_interleave(64, 1).repeat_interleave(64, 2)
    expected = F.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.float().transpose(1, 2),
        attn_mask=mask,
    ).transpose(1, 2)
    assert _rel(out, expected) < 2e-2


def _diffusers_module(name):
    return pytest.importorskip(name, reason="needs a Diffusers version with this model")


def test_autoencoder_kl_int8_resnet_and_upsample_track_bf16():
    _require_cuda()
    resnet_mod = _diffusers_module("diffusers.models.resnet")
    upsampling = _diffusers_module("diffusers.models.upsampling")
    from orbitquant.runtime.autoencoder_kl import install_autoencoder_kl_int8

    torch.manual_seed(0)
    root = nn.Module()
    root.encoder = nn.Sequential(
        resnet_mod.ResnetBlock2D(in_channels=256, out_channels=128, temb_channels=None, eps=1e-6),
        upsampling.Upsample2D(128, use_conv=True, out_channels=128),
    )
    root.decoder = nn.Sequential()
    with torch.no_grad():
        for m in root.modules():
            if isinstance(m, nn.GroupNorm):
                m.weight.normal_(1, 0.2)
                m.bias.normal_(0, 0.2)
    root = root.cuda().to(torch.bfloat16).eval()
    x = (torch.randn(1, 256, 32, 48, device="cuda") * 2).to(torch.bfloat16)
    resnet, upsample = root.encoder
    with torch.inference_mode():
        root.float()
        expected = upsample(resnet(x.float(), None))
        root.to(torch.bfloat16)
        installation = install_autoencoder_kl_int8(root)
        out = upsample(resnet(x, None))
    assert installation.counts == {"resnet_blocks": 1, "int8_convolutions": 2, "phase_upsamples": 1}
    assert _rel(out, expected) < 0.03
    installation.restore()
    assert "forward" not in root.encoder[0].__dict__


def _vsr_upsample():
    vae = _diffusers_module("diffusers.models.autoencoders.autoencoder_kandinsky6_sr")
    return vae.Kandinsky6SRUpsample


def test_kandinsky6_sr_phase_upsample_tracks_the_fp32_module():
    _require_cuda()
    upsample_cls = _vsr_upsample()
    from orbitquant.runtime.kandinsky6_sr import install_kandinsky6_sr_vae

    torch.manual_seed(0)
    c = 128
    root = nn.Module()
    root.decoder = nn.Sequential(upsample_cls(c, compress_time=False))
    with torch.no_grad():
        for p in root.parameters():
            p.normal_(0, (1 / (9 * c)) ** 0.5)
    root = root.cuda().eval()
    x = torch.randn(1, c, 3, 12, 16, device="cuda")
    with torch.inference_mode():
        expected = root.decoder[0](x, {})
        root.to(torch.bfloat16)
        installation = install_kandinsky6_sr_vae(root)
        out = root.decoder[0](x.to(torch.bfloat16), {})
    assert installation.counts["phase_upsamples"] == 1
    assert _rel(out, expected) < 0.02
    installation.restore()


def test_installation_refuses_a_second_install_and_restores():
    from orbitquant.runtime._patches import begin

    module = nn.Linear(2, 2)
    installation = begin(module, "_orbitquant_test")
    with pytest.raises(RuntimeError):
        begin(module, "_orbitquant_test")
    installation.patch_forward(module, lambda self, x: x * 0, "linears")
    assert torch.equal(module(torch.ones(1, 2)), torch.zeros(1, 2))
    installation.restore()
    assert "forward" not in module.__dict__
    assert begin(module, "_orbitquant_test") is not None


def _quantize_groups(block, kind):
    from orbitquant import OrbitQuantConfig
    from orbitquant.fused.groups import _resolve
    from orbitquant.layers import OrbitQuantLinear

    config = OrbitQuantConfig(activation_bits=8)
    for spec in kandinsky_sr.groups(kind, block).values():
        for source in spec.sources:
            parent_path, _, child = source.path.rpartition(".")
            parent = _resolve(block, parent_path)
            linear = _resolve(block, source.path)
            q = OrbitQuantLinear.from_linear(linear, config=config, module_name=source.path)
            if child.isdigit():
                parent[int(child)] = q
            else:
                setattr(parent, child, q)
    return config


def test_fused_vsr_block_tracks_the_eager_block():
    _require_cuda()
    transformer = _diffusers_module("diffusers.models.transformers.transformer_kandinsky6_sr")
    from orbitquant.fused.groups import PackedGroup
    from orbitquant.fused.install import _attach
    from orbitquant.fused.runtime import FusedRuntime

    torch.manual_seed(0)
    dim, time_dim, heads, blocks = 256, 64, 4, 8
    block = transformer.Kandinsky6SRTransformerBlock(dim, time_dim, 2 * dim, dim // heads)
    with torch.no_grad():
        for name, p in block.named_parameters():
            if "weight" in name and p.dim() == 2:
                p.copy_(torch.randn_like(p) / p.shape[1] ** 0.5)
            elif "norm" in name:
                p.copy_(torch.rand_like(p) * 0.5 + 0.75)
            else:
                p.copy_(torch.randn_like(p) * 0.05)
    block = block.cuda().to(torch.bfloat16).eval()
    config = _quantize_groups(block, "vsr")
    model = nn.Module()
    model.visual_transformer_blocks = nn.ModuleList([block])
    seq = 64 * blocks
    x = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16)
    temb = torch.randn(1, time_dim, device="cuda", dtype=torch.bfloat16)
    angles = torch.rand(seq, dim // heads // 2, device="cuda") * 6.28
    cos, sin = angles.cos(), angles.sin()
    rope = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
    rope = rope[None, :, None]  # [1, S, 1, D/2, 2, 2]
    sta = torch.eye(blocks, dtype=torch.bool, device="cuda")[None].expand(heads, -1, -1)
    params = {"sta_mask": sta, "threshold": 0.5}
    with torch.no_grad():
        expected = block(x, temb, rope, params)
    runtime = FusedRuntime.from_config(config, attention="int8")
    modules = nn.ModuleDict(
        {
            name: PackedGroup.from_sources(block, list(spec.sources), activation_bits=8)
            for name, spec in kandinsky_sr.groups("vsr", block).items()
        }
    )
    kandinsky_sr.prepare(block, "vsr")
    _attach(model, block, kandinsky_sr, "vsr", modules, runtime)
    with torch.no_grad():
        out = block(x, temb, rope, params)
    assert out.shape == expected.shape
    update, reference = (out - x).float().flatten(), (expected - x).float().flatten()
    assert F.cosine_similarity(update, reference, dim=0) > 0.98


def test_vsr_resnet_flags_skip_narrow_convolutions():
    causal = types.SimpleNamespace(time_stride=1, conv=nn.Conv3d(64, 128, 3))
    assert not kandinsky6_sr._int8_conv_eligible(causal)
    causal.conv = nn.Conv3d(128, 128, 3)
    assert kandinsky6_sr._int8_conv_eligible(causal)
