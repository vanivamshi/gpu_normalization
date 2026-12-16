import pytest
import torch

from gpu_norm import cuda_ext, reference, triton_kernels

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DTYPES = [torch.float16, torch.bfloat16, torch.float32]
# 1000/4097 exercise the non-vectorized fallback path; 8192 the large-row path.
NORM_SHAPES = [(1, 64), (7, 1000), (128, 768), (64, 4096), (33, 4097), (16, 8192)]


def tol(dtype):
    return {torch.float16: 2e-3, torch.bfloat16: 1.6e-2, torch.float32: 1e-5}[dtype]


def make(shape, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(shape, device="cuda", dtype=dtype, generator=g)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", NORM_SHAPES)
@pytest.mark.parametrize("impl", ["cuda", "triton"])
def test_layernorm(impl, shape, dtype):
    x = make(shape, dtype) * 3 + 1.5  # non-zero mean stresses the variance pass
    w, b = make(shape[-1:], dtype, 1), make(shape[-1:], dtype, 2)
    fn = cuda_ext.layernorm if impl == "cuda" else triton_kernels.layernorm
    ref = reference.layernorm(x.float(), w.float(), b.float())
    torch.testing.assert_close(fn(x, w, b).float(), ref, atol=tol(dtype) * 4, rtol=tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", NORM_SHAPES)
@pytest.mark.parametrize("impl", ["cuda", "triton"])
def test_fused_add_rmsnorm(impl, shape, dtype):
    x, r, w = make(shape, dtype), make(shape, dtype, 1), make(shape[-1:], dtype, 2)
    fn = cuda_ext.fused_add_rmsnorm if impl == "cuda" else triton_kernels.fused_add_rmsnorm
    y, h = fn(x, r, w)
    y_ref, h_ref = reference.fused_add_rmsnorm(x, r, w)
    torch.testing.assert_close(h, h_ref, atol=0, rtol=0)
    torch.testing.assert_close(y.float(), y_ref.float(), atol=tol(dtype) * 4, rtol=tol(dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", [(2, 4, 128, 64), (1, 8, 1024, 64), (2, 2, 300, 128), (1, 2, 77, 32)])
def test_cuda_softmax_attention(shape, causal, dtype):
    q, k, v = (make(shape, dtype, s) for s in range(3))
    out = reference.attention_cuda_softmax(q, k, v, causal)
    ref = reference.attention(q.float(), k.float(), v.float(), causal)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", [(2, 4, 128, 64), (1, 8, 1024, 64), (2, 2, 300, 128), (1, 2, 77, 32)])
def test_triton_flash_attention(shape, causal, dtype):
    q, k, v = (make(shape, dtype, s) for s in range(3))
    out = triton_kernels.flash_attention(q, k, v, causal)
    ref = reference.attention(q.float(), k.float(), v.float(), causal)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
