"""Run one kernel a few times so Nsight Compute can capture it.

Each target runs `--iters` times inside an NVTX range named after the target,
so ncu can filter with --nvtx --nvtx-include "<target>/". Use ncu_profile.sh.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpu_norm import cuda_ext, reference, triton_kernels  # noqa: E402

D = torch.float16


def norm_inputs(M=16384, N=4096):
    x = torch.randn(M, N, device="cuda", dtype=D)
    return x, torch.randn_like(x), torch.randn(N, device="cuda", dtype=D), torch.randn(N, device="cuda", dtype=D)


def attn_inputs(B=2, H=16, S=2048, Dh=64):
    return [torch.randn(B, H, S, Dh, device="cuda", dtype=D) for _ in range(3)]


def targets():
    x, r, w, b = norm_inputs()
    q, k, v = attn_inputs()
    return {
        "layernorm_eager": lambda: reference.layernorm(x, w, b),
        "layernorm_cuda": lambda: cuda_ext.layernorm(x, w, b),
        "layernorm_triton": lambda: triton_kernels.layernorm(x, w, b),
        "add_rmsnorm_eager": lambda: reference.fused_add_rmsnorm(x, r, w),
        "add_rmsnorm_cuda": lambda: cuda_ext.fused_add_rmsnorm(x, r, w),
        "add_rmsnorm_triton": lambda: triton_kernels.fused_add_rmsnorm(x, r, w),
        "attention_eager": lambda: reference.attention(q, k, v, True),
        "attention_cuda_softmax": lambda: reference.attention_cuda_softmax(q, k, v, True),
        "attention_triton": lambda: triton_kernels.flash_attention(q, k, v, True),
        "attention_sdpa": lambda: reference.sdpa(q, k, v, True),
    }


def main():
    t = targets()
    p = argparse.ArgumentParser()
    p.add_argument("target", choices=sorted(t))
    p.add_argument("--iters", type=int, default=3)
    a = p.parse_args()
    fn = t[a.target]
    for _ in range(3):  # warm up: JIT build, Triton autotune, cuBLAS heuristics
        fn()
    torch.cuda.synchronize()
    for _ in range(a.iters):
        torch.cuda.nvtx.range_push(a.target)
        fn()
        torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
