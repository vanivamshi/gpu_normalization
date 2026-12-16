"""Eager PyTorch baselines. These are what the fused kernels are measured against."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def layernorm(x, weight, bias, eps: float = 1e-5):
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def fused_add_rmsnorm(x, residual, weight, eps: float = 1e-6):
    """Typical eager pre-norm block (LLaMA-style RMSNorm), ~6 kernel launches."""
    h = x + residual
    hf = h.float()
    hf = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)
    return (hf * weight.float()).to(x.dtype), h


def attention(q, k, v, causal: bool = False, sm_scale: float | None = None):
    """Unfused eager attention: matmul -> scale -> mask -> softmax -> matmul."""
    sm_scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(q.shape[-1])
    s = torch.matmul(q, k.transpose(-2, -1)) * sm_scale
    if causal:
        S = q.shape[-2]
        mask = torch.ones(S, S, dtype=torch.bool, device=q.device).triu(1)
        s = s.masked_fill(mask, float("-inf"))
    p = torch.softmax(s.float(), dim=-1).to(q.dtype)
    return torch.matmul(p, v)


def attention_cuda_softmax(q, k, v, causal: bool = False, sm_scale: float | None = None):
    """cuBLAS matmuls around the fused CUDA scale+mask+softmax kernel."""
    from .cuda_ext import scaled_masked_softmax

    sm_scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(q.shape[-1])
    s = torch.matmul(q, k.transpose(-2, -1))
    p = scaled_masked_softmax(s, sm_scale, causal)
    return torch.matmul(p, v)


def sdpa(q, k, v, causal: bool = False, sm_scale: float | None = None):
    """PyTorch's own fused attention (FlashAttention-2 backend) - the hard ceiling."""
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sm_scale)
