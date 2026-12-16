"""JIT-builds and loads the CUDA extension in csrc/ (cached in build/)."""

from __future__ import annotations

import os
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
_ext = None


def get_ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
        build_dir = _ROOT / "build"
        build_dir.mkdir(exist_ok=True)
        _ext = load(
            name="gpu_norm_cuda",
            sources=[str(_ROOT / "csrc" / "kernels.cu")],
            extra_include_paths=[str(_ROOT / "csrc")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
            build_directory=str(build_dir),
            verbose=bool(os.environ.get("GPU_NORM_VERBOSE_BUILD")),
        )
    return _ext


def layernorm(x, weight, bias, eps: float = 1e-5):
    return get_ext().layernorm(x.contiguous(), weight.contiguous(), bias.contiguous(), eps)


def fused_add_rmsnorm(x, residual, weight, eps: float = 1e-6):
    """Returns (rmsnorm(x + residual) * weight, x + residual)."""
    y, res_out = get_ext().fused_add_rmsnorm(x.contiguous(), residual.contiguous(), weight.contiguous(), eps)
    return y, res_out


def scaled_masked_softmax(scores, scale: float, causal: bool = False):
    return get_ext().scaled_masked_softmax(scores.contiguous(), scale, causal)
