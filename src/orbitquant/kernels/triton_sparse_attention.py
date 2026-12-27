"""Block-sparse non-causal attention with INT8 Q.K^T and FP16-accumulated P.V (Triton).

The arithmetic is the SageAttention (v1) scheme of ``triton_attention``; the key loop visits only
the key blocks a query block selects. The selection comes as two tensors: ``kv_count[h, i]``
key blocks for query block ``i`` of head ``h``, listed in ``kv_index[h, i, :kv_count[h, i]]``.
Query and key blocks are ``BLOCK`` (64) tokens, the granularity of NABLA block masks (Kandinsky 5
and 6 sparse attention). Every listed block is attended in full.
"""

from __future__ import annotations

import math

import torch

from orbitquant.kernels.triton_attention import (
    LOG2E,
    _attention_tile,
    _quantize_blocks,
    _scaled_fp16_values,
)
from orbitquant.kernels.triton_cuda import _load_triton
from orbitquant.kernels.triton_int8_gemm import autotune

triton, tl = _load_triton()

BLOCK = 64


@triton.jit
def _sparse_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    q_scale_ptr,
    k_scale_ptr,
    v_scale_ptr,
    o_ptr,
    count_ptr,
    index_ptr,
    q_blocks,
    kv_blocks,
    max_listed,
    stride_qr,
    stride_qh,
    stride_kr,
    stride_kh,
    stride_vr,
    stride_vh,
    stride_or,
    stride_oh,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    head = tl.program_id(1)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    q_rows = offs_m[:, None].to(tl.int64) * stride_qr + head * stride_qh
    q = tl.load(q_ptr + q_rows + offs_d[None, :])
    q_scale = tl.load(q_scale_ptr + head * q_blocks + start_m)
    k_scales = k_scale_ptr + head * kv_blocks
    k_base = k_ptr + offs_n[None, :].to(tl.int64) * stride_kr + head * stride_kh + offs_d[:, None]
    v_base = v_ptr + offs_n[:, None].to(tl.int64) * stride_vr + head * stride_vh + offs_d[None, :]
    row = head.to(tl.int64) * q_blocks + start_m
    count = tl.load(count_ptr + row)
    listed = index_ptr + row * max_listed
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for i in range(0, count):
        block = tl.load(listed + i).to(tl.int64)
        qk_scale = q_scale * tl.load(k_scales + block)
        acc, l_i, m_i = _attention_tile(
            acc,
            l_i,
            m_i,
            q,
            qk_scale,
            k_base + block * BLOCK_N * stride_kr,
            v_base + block * BLOCK_N * stride_vr,
            BLOCK_N,
            False,
            BLOCK_N,
        )
    out = acc / l_i[:, None] * tl.load(v_scale_ptr + head)
    o_rows = offs_m[:, None].to(tl.int64) * stride_or + head * stride_oh
    tl.store(o_ptr + o_rows + offs_d[None, :], out.to(o_ptr.dtype.element_ty))


_sparse_attention = autotune(
    [triton.Config({}, num_warps=w, num_stages=s) for w in (2, 4, 8) for s in (2, 3, 4)],
    ["D", "BLOCK_M"],
)(_sparse_attention_kernel)


def int8_block_sparse_attention_with_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_count: torch.Tensor,
    kv_index: torch.Tensor,
    *,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """``softmax(q k^T * sm_scale) v`` over the listed key blocks of every query block.

    ``query``/``key``/``value``: ``[1, S, H, D]`` (``S`` a multiple of 64, ``D`` a power of two,
    last dim contiguous). ``kv_count``: ``[H, S / 64]`` int32; ``kv_index``: ``[H, S / 64, L]``
    int32 with the selected key blocks first. Returns ``[1, S, H, D]`` in the query dtype.
    """
    if query.dim() != 4 or query.shape[0] != 1:
        raise ValueError("expected [1, tokens, heads, head_dim] tensors")
    q, k, v = query[0], key[0], value[0]
    seq, heads, dim = q.shape
    if seq % BLOCK or k.shape[0] != seq or k.shape[1] != heads:
        raise ValueError("block-sparse attention needs self-attention over a multiple of 64 tokens")
    if dim & (dim - 1) or q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("head_dim must be a power of two and contiguous")
    blocks = seq // BLOCK
    kv_count = kv_count.reshape(heads, blocks).to(torch.int32).contiguous()
    kv_index = kv_index.reshape(heads, blocks, -1).to(torch.int32).contiguous()
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(dim)
    q_codes, q_scales = _quantize_blocks(q, BLOCK, sm_scale * LOG2E)
    k_codes, k_scales = _quantize_blocks(k, BLOCK, 1.0, k.mean(dim=0, dtype=torch.float32))
    v16, v_scales = _scaled_fp16_values(v)
    out = torch.empty((1, seq, heads, dim), device=q.device, dtype=query.dtype)
    o = out[0]
    _sparse_attention[(blocks, heads)](
        q_codes,
        k_codes,
        v16,
        q_scales,
        k_scales,
        v_scales,
        o,
        kv_count,
        kv_index,
        blocks,
        blocks,
        kv_index.shape[-1],
        q_codes.stride(0),
        q_codes.stride(1),
        k_codes.stride(0),
        k_codes.stride(1),
        v16.stride(0),
        v16.stride(1),
        o.stride(0),
        o.stride(1),
        D=dim,
        BLOCK_M=BLOCK,
        BLOCK_N=BLOCK,
        enable_fp_fusion=True,
    )
    return out
