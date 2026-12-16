"""Fused (flash-style) attention forward in Triton.

QK^T, scaling, causal masking, online softmax and PV are fused into a single
kernel: the [S, S] score matrix never touches HBM, which is the main memory
saving over the eager matmul -> softmax -> matmul pipeline.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


def _configs():
    cfgs = []
    for bm in (64, 128):
        for bn in (32, 64):
            for warps in (4, 8):
                for stages in (2, 3):
                    cfgs.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=warps, num_stages=stages))
    return cfgs


@triton.autotune(configs=_configs(), key=["N_CTX", "HEAD_DIM", "CAUSAL"])
@triton.jit
def _attn_fwd(
    Q, K, V, O, qk_scale,
    sqz, sqh, sqm, sqd,
    skz, skh, skn, skd,
    svz, svh, svn, svd,
    soz, soh, som, sod,
    H, N_CTX,
    HEAD_DIM: tl.constexpr, CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = (off_hz // H).to(tl.int64)
    off_h = (off_hz % H).to(tl.int64)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = Q + off_z * sqz + off_h * sqh
    k_base = K + off_z * skz + off_h * skh
    v_base = V + off_z * svz + off_h * svh

    q = tl.load(q_base + offs_m[:, None] * sqm + offs_d[None, :] * sqd, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Causal: key blocks strictly after this query block are skipped entirely.
    hi = tl.minimum((start_m + 1) * BLOCK_M, N_CTX) if CAUSAL else N_CTX
    for start_n in range(0, hi, BLOCK_N):
        cols = start_n + offs_n
        k = tl.load(k_base + cols[None, :] * skn + offs_d[:, None] * skd, mask=cols[None, :] < N_CTX, other=0.0)
        s = tl.dot(q, k) * qk_scale  # log2 domain
        valid = cols[None, :] < N_CTX
        if CAUSAL:
            valid = valid & (offs_m[:, None] >= cols[None, :])
        s = tl.where(valid, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v = tl.load(v_base + cols[:, None] * svn + offs_d[None, :] * svd, mask=cols[:, None] < N_CTX, other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_base = O + off_z * soz + off_h * soh
    tl.store(o_base + offs_m[:, None] * som + offs_d[None, :] * sod, acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False, sm_scale: float | None = None):
    """q, k, v: [B, H, S, D] fp16/bf16, D in {16, 32, 64, 128}."""
    B, H, S, D = q.shape
    assert k.shape == v.shape == q.shape, "self-attention shapes only"
    assert D in (16, 32, 64, 128), f"unsupported head dim {D}"
    sm_scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(D)
    o = torch.empty_like(q)
    grid = lambda meta: (triton.cdiv(S, meta["BLOCK_M"]), B * H)
    _attn_fwd[grid](
        q, k, v, o, sm_scale * _LOG2E,
        *q.stride(), *k.stride(), *v.stride(), *o.stride(),
        H, S,
        HEAD_DIM=D, CAUSAL=causal,
    )
    return o
