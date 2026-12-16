"""Triton LayerNorm and fused residual-add + RMSNorm.

One program per row; the whole row lives in registers (BLOCK_N = next pow2 of
N), so each element is read from and written to HBM exactly once.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _launch_cfg(N: int, elem_size: int):
    BLOCK_N = triton.next_power_of_2(N)
    if BLOCK_N * elem_size > 64 * 1024:
        raise ValueError(f"row of {N} elements does not fit the single-pass kernel")
    num_warps = min(max(BLOCK_N // 256, 1), 16)
    return BLOCK_N, num_warps


@triton.jit
def _layernorm_fwd(X, W, B, Y, stride_x, stride_y, N, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    d = tl.where(mask, x - mean, 0.0)
    var = tl.sum(d * d, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask).to(tl.float32)
    b = tl.load(B + cols, mask=mask).to(tl.float32)
    y = d * rstd * w + b
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _add_rmsnorm_fwd(X, R, W, Y, RO, stride, N, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    off = row * stride + cols
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + off, mask=mask, other=0.0).to(tl.float32)
    # Round the sum to the storage dtype so semantics match eager PyTorch.
    h = (x + r).to(RO.dtype.element_ty)
    tl.store(RO + off, h, mask=mask)
    hf = h.to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(hf * hf, axis=0) / N + eps)
    w = tl.load(W + cols, mask=mask).to(tl.float32)
    tl.store(Y + off, (hf * rstd * w).to(Y.dtype.element_ty), mask=mask)


def layernorm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5):
    N = x.shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    y = torch.empty_like(x2)
    BLOCK_N, num_warps = _launch_cfg(N, x.element_size())
    _layernorm_fwd[(x2.shape[0],)](
        x2, weight, bias, y, x2.stride(0), y.stride(0), N, eps, BLOCK_N=BLOCK_N, num_warps=num_warps
    )
    return y.view_as(x)


def fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    """Returns (rmsnorm(x + residual) * weight, x + residual)."""
    N = x.shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    r2 = residual.reshape(-1, N).contiguous()
    y = torch.empty_like(x2)
    ro = torch.empty_like(x2)
    BLOCK_N, num_warps = _launch_cfg(N, x.element_size())
    _add_rmsnorm_fwd[(x2.shape[0],)](
        x2, r2, weight, y, ro, x2.stride(0), N, eps, BLOCK_N=BLOCK_N, num_warps=num_warps
    )
    return y.view_as(x), ro.view_as(x)
