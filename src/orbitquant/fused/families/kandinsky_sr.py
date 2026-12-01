"""Kandinsky super-resolution DiT blocks: ImageSR 2.0 (baked Kandinsky 5 blocks) and 6.0 VSR.

Both are text-free AdaLN blocks: LayerNorm (no affine) with shift/scale modulation, self-attention
with per-head Q/K RMSNorm and interleaved 3D rotary embedding, and a GELU (erf) feed-forward,
each with a gated residual. In the fused form the LayerNorm and modulation run in the
activation-quantization prologue, Q|K|V is one GEMM, Q/K RMSNorm and the rotary embedding are
one kernel, the feed-forward input GEMM applies GELU in its epilogue, and both output
projections add their gated residual in the GEMM epilogue. Modulation and gates stay FP32.

* ``isr`` blocks (``KandinskyImageSRBakedBlock``) read their modulation from the baked per-timestep
  table and add the baked zero-text cross-attention bias after the attention residual. Attention
  is dense over the 64x64 token tile.
* ``vsr`` blocks (``Kandinsky6SRTransformerBlock``) compute their modulation from the timestep
  embedding. Attention is NABLA block-sparse: the block selection is computed from the Q/K block
  means exactly as the original processor does; the selected blocks run through INT8 block-sparse
  attention (runtime ``attention="int8"``) or BF16 flex attention (any other backend).

The blocks see one sample (one tile) at a time.
"""

from __future__ import annotations

import math

import torch

from orbitquant.fused.families import int8_attention_allowed, specs
from orbitquant.kernels import triton_activation as act
from orbitquant.kernels import triton_int8_gemm as gemm

FAMILY = "kandinsky_sr"
MODEL_CLASSES = ("KandinskyImageSRBakedTransformer3DModel", "Kandinsky6SRTransformer3DModel")
LN_EPS = 1e-5
NABLA_BLOCK = 64


def blocks(model):
    kind = "isr" if type(model).__name__ == "KandinskyImageSRBakedTransformer3DModel" else "vsr"
    return [
        (f"visual_transformer_blocks.{i}", kind)
        for i in range(len(model.visual_transformer_blocks))
    ]


def groups(kind, block):
    ff_in, ff_out = (
        ("feed_forward.in_layer", "feed_forward.out_layer")
        if kind == "isr"
        else ("feed_forward.net.0.proj", "feed_forward.net.2")
    )
    return specs(
        qkv=["self_attention.to_query", "self_attention.to_key", "self_attention.to_value"],
        attn_out=["self_attention.out_layer"],
        ff_in=[ff_in],
        ff_out=[ff_out],
    )


def prepare(block, kind):
    attn = block.self_attention
    block.oq_int8_attention = int8_attention_allowed(attn.query_norm.weight, attn.key_norm.weight)
    eps = attn.query_norm.eps
    block.oq_qk_eps = float(torch.finfo(torch.float32).eps if eps is None else eps)


def forward(kind):
    return _isr_block if kind == "isr" else _vsr_block


def _rope_tables(runtime, rope):
    """Kandinsky ``[..., S, 1, D/2, 2, 2]`` rotation matrices as per-channel ``[S, D]`` cos and sin
    for interleaved pairs; cached per rope tensor (one per transformer call)."""
    cached = runtime.__dict__.get("kandinsky_sr_rope")
    if cached is not None and cached[0] is rope:
        return cached[1], cached[2]
    pairs = rope.reshape(-1, rope.shape[-3], 2, 2).float()
    cos = pairs[..., 0, 0].repeat_interleave(2, dim=-1).contiguous()
    sin = pairs[..., 1, 0].repeat_interleave(2, dim=-1).contiguous()
    runtime.__dict__["kandinsky_sr_rope"] = (rope, cos, sin)
    return cos, sin


def _attention_inputs(self, runtime, fused, h, shift, scale, rope):
    seq, dim = h.shape
    attn = self.self_attention
    source = runtime.input(
        h,
        dim,
        norm=act.NORM_LAYER,
        mod=act.MOD_SHIFT_SCALE,
        mod_scale=scale,
        mod_shift=shift,
        rms_eps=LN_EPS,
    )
    qkv = runtime.linear(fused.qkv, source)
    heads = attn.num_heads
    head_dim = dim // heads
    cos, sin = _rope_tables(runtime, rope)
    query = torch.empty((1, seq, heads, head_dim), device=h.device, dtype=torch.bfloat16)
    key = torch.empty_like(query)
    for src, weight, out in (
        (qkv[:, :dim], attn.query_norm.weight, query),
        (qkv[:, dim : 2 * dim], attn.key_norm.weight, key),
    ):
        act.qk_norm_rope_with_triton(
            src,
            heads,
            head_dim,
            weight,
            cos,
            sin,
            self.oq_qk_eps,
            weight_mode=act.QK_WEIGHT_TORCH,
            style=act.ROPE_INTERLEAVED,
            out=out,
        )
    value = qkv[:, 2 * dim :].unflatten(-1, (heads, head_dim))[None]
    return query, key, value


def _feed_forward(runtime, fused, h, shift, scale, gate):
    dim = h.shape[1]
    source = runtime.input(
        h,
        dim,
        norm=act.NORM_LAYER,
        mod=act.MOD_SHIFT_SCALE,
        mod_scale=scale,
        mod_shift=shift,
        rms_eps=LN_EPS,
    )
    mid = runtime.linear(fused.ff_in, source, epilogue=gemm.EPILOGUE_GELU_ERF)
    runtime.linear(
        fused.ff_out,
        runtime.input(mid, mid.shape[1]),
        epilogue=gemm.EPILOGUE_RESIDUAL_GATE,
        residual=h,
        gate=gate,
        out=h,
    )


def _isr_block(self, visual_embed, time_embed, rope, sparse_params, timestep_indices):
    if visual_embed.shape[0] != 1:
        raise NotImplementedError("fused ImageSR blocks run one tile at a time")
    runtime, fused = self.oq_runtime, self.oq_fused
    if self.visual_modulation_table is None:
        attention, _, feed_forward = self.visual_modulation(time_embed).float().chunk(3, dim=-1)
        modulation = torch.cat((attention, feed_forward), dim=-1)[0]
    else:
        modulation = self.visual_modulation_table.index_select(0, timestep_indices)[0].float()
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (
        m.contiguous() for m in modulation.chunk(6)
    )
    h = visual_embed[0].to(torch.bfloat16).clone()
    seq, dim = h.shape
    query, key, value = _attention_inputs(self, runtime, fused, h, shift_a, scale_a, rope)
    attention = runtime.attention(query, key, value, int8_allowed=self.oq_int8_attention)
    runtime.linear(
        fused.attn_out,
        runtime.input(attention.reshape(seq, dim), dim),
        epilogue=gemm.EPILOGUE_RESIDUAL_GATE,
        residual=h,
        gate=gate_a,
        out=h,
    )
    h.add_(self.xattn_bias_table.index_select(0, timestep_indices)[0])
    _feed_forward(runtime, fused, h, shift_f, scale_f, gate_f)
    return h[None]


# ---------------------------------------------------------------- NABLA block-sparse attention
def nabla_selection(query, key, sta, threshold):
    """The NABLA block selection of ``[1, S, H, D]`` query/key: ``(kv_count [H, S/64],
    kv_index [H, S/64, S/64])`` with the selected blocks first, computed as Diffusers'
    ``nabla_block_mask`` (block means, softmax, top-CDF, OR with the sliding-tile prior)."""
    _, seq, heads, dim = query.shape
    blocks = seq // NABLA_BLOCK
    qa = query[0].reshape(blocks, NABLA_BLOCK, heads, dim).mean(1).transpose(0, 1)
    ka = key[0].reshape(blocks, NABLA_BLOCK, heads, dim).mean(1).permute(1, 2, 0)
    attn_map = torch.softmax((qa @ ka) / math.sqrt(dim), dim=-1)
    vals, inds = attn_map.sort(-1)
    # Scattering by the sort permutation equals Diffusers' gather by its inverse (argsort),
    # without a second sort.
    selected = vals.cumsum_(-1) >= 1 - threshold
    mask = torch.zeros_like(selected).scatter_(-1, inds, selected)
    mask = torch.logical_or(mask, sta)
    kv_count = mask.sum(-1).to(torch.int32)
    kv_index = mask.argsort(dim=-1, descending=True).to(torch.int32)
    return kv_count, kv_index


_FLEX = {}


def _flex(query, key, value, kv_count, kv_index):
    from torch.nn.attention.flex_attention import BlockMask, flex_attention

    if "fn" not in _FLEX:
        _FLEX["fn"] = torch.compile(flex_attention, dynamic=False)
    count, index = kv_count[None], kv_index[None]
    mask = BlockMask.from_kv_blocks(
        torch.zeros_like(count), index, count, index, BLOCK_SIZE=NABLA_BLOCK, mask_mod=None
    )
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    out = _FLEX["fn"](q, k, v, block_mask=mask, kernel_options={"BLOCK_M": NABLA_BLOCK})
    return out.transpose(1, 2)


def _vsr_block(self, hidden_states, temb, rotary_emb, sparse_params):
    if hidden_states.shape[0] != 1:
        raise NotImplementedError("fused Kandinsky 6 SR blocks run one tile at a time")
    from orbitquant.kernels.triton_sparse_attention import int8_block_sparse_attention_with_triton

    runtime, fused = self.oq_runtime, self.oq_fused
    modulation = self.visual_modulation(temb).float()[0]
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (
        m.contiguous() for m in modulation.chunk(6)
    )
    h = hidden_states[0].to(torch.bfloat16).clone()
    seq, dim = h.shape
    query, key, value = _attention_inputs(self, runtime, fused, h, shift_a, scale_a, rotary_emb)
    kv_count, kv_index = nabla_selection(
        query, key, sparse_params["sta_mask"], sparse_params["threshold"]
    )
    if runtime.attention_backend == "int8" and self.oq_int8_attention:
        attention = int8_block_sparse_attention_with_triton(query, key, value, kv_count, kv_index)
    else:
        attention = _flex(query, key, value, kv_count, kv_index)
    runtime.linear(
        fused.attn_out,
        runtime.input(attention.reshape(seq, dim), dim),
        epilogue=gemm.EPILOGUE_RESIDUAL_GATE,
        residual=h,
        gate=gate_a,
        out=h,
    )
    _feed_forward(runtime, fused, h, shift_f, scale_f, gate_f)
    return h[None]
