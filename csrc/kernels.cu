// Fused normalization / softmax kernels.
//
// Design (all three kernels share it):
//   * one thread block per row; the row is read from HBM exactly once with
//     128-bit vectorized loads and parked in shared memory (native dtype),
//   * all statistics are accumulated in fp32 with warp-shuffle reductions,
//   * the output is written exactly once with 128-bit stores.
// Memory traffic is therefore the theoretical minimum for each op, which is
// where the speedup over multi-kernel eager PyTorch comes from.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "common.cuh"

namespace {

constexpr int kMaxThreads = 512;

// ---------------------------------------------------------------------------
// LayerNorm:  y = (x - mean) * rstd * w + b      (two-pass variance, fp32)
// ---------------------------------------------------------------------------
template <typename T, int VEC>
__global__ void layernorm_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                 const T* __restrict__ b, T* __restrict__ y, int N,
                                 float eps) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  using P = Pack<T, VEC>;
  P* cache = reinterpret_cast<P*>(smem_raw);

  const size_t row = blockIdx.x;
  const int nv = N / VEC;
  const P* xr = reinterpret_cast<const P*>(x + row * N);

  float sum = 0.f;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P p = xr[i];
    cache[i] = p;
#pragma unroll
    for (int k = 0; k < VEC; ++k) sum += static_cast<float>(p.v[k]);
  }
  const float mean = block_sum(sum) / N;

  float sq = 0.f;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P p = cache[i];
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      float d = static_cast<float>(p.v[k]) - mean;
      sq += d * d;
    }
  }
  const float rstd = rsqrtf(block_sum(sq) / N + eps);

  const P* wr = reinterpret_cast<const P*>(w);
  const P* br = reinterpret_cast<const P*>(b);
  P* yr = reinterpret_cast<P*>(y + row * N);
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P p = cache[i], pw = wr[i], pb = br[i], o;
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      float v = (static_cast<float>(p.v[k]) - mean) * rstd;
      o.v[k] = static_cast<T>(v * static_cast<float>(pw.v[k]) + static_cast<float>(pb.v[k]));
    }
    yr[i] = o;
  }
}

// ---------------------------------------------------------------------------
// Fused residual-add + RMSNorm (pre-norm transformer block):
//   h = x + residual            -> written to residual_out
//   y = h * rsqrt(mean(h^2) + eps) * w
// Eager PyTorch launches ~6 kernels for this; here it is one pass.
// ---------------------------------------------------------------------------
template <typename T, int VEC>
__global__ void fused_add_rmsnorm_kernel(const T* __restrict__ x, const T* __restrict__ res,
                                         const T* __restrict__ w, T* __restrict__ y,
                                         T* __restrict__ res_out, int N, float eps) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  using P = Pack<T, VEC>;
  P* cache = reinterpret_cast<P*>(smem_raw);

  const size_t row = blockIdx.x;
  const int nv = N / VEC;
  const P* xr = reinterpret_cast<const P*>(x + row * N);
  const P* rr = reinterpret_cast<const P*>(res + row * N);
  P* ror = reinterpret_cast<P*>(res_out + row * N);

  float sq = 0.f;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P a = xr[i], r = rr[i], h;
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      // Round to T so the normalized value matches what eager would see.
      h.v[k] = static_cast<T>(static_cast<float>(a.v[k]) + static_cast<float>(r.v[k]));
      float hf = static_cast<float>(h.v[k]);
      sq += hf * hf;
    }
    cache[i] = h;
    ror[i] = h;
  }
  const float rstd = rsqrtf(block_sum(sq) / N + eps);

  const P* wr = reinterpret_cast<const P*>(w);
  P* yr = reinterpret_cast<P*>(y + row * N);
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P h = cache[i], pw = wr[i], o;
#pragma unroll
    for (int k = 0; k < VEC; ++k)
      o.v[k] = static_cast<T>(static_cast<float>(h.v[k]) * rstd * static_cast<float>(pw.v[k]));
    yr[i] = o;
  }
}

// ---------------------------------------------------------------------------
// Fused scale + causal-mask + softmax over attention scores [rows, Sk].
// Row r corresponds to query index (r % Sq). Causal mask is top-left aligned
// (key j visible iff j <= q), matching F.scaled_dot_product_attention.
// ---------------------------------------------------------------------------
template <typename T, int VEC>
__global__ void scaled_masked_softmax_kernel(const T* __restrict__ x, T* __restrict__ y,
                                             int Sq, int Sk, float scale, bool causal) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  using P = Pack<T, VEC>;
  P* cache = reinterpret_cast<P*>(smem_raw);

  const size_t row = blockIdx.x;
  const int q = static_cast<int>(row % Sq);
  const int limit = causal ? q : Sk - 1;  // last visible key index
  const int nv = Sk / VEC;
  const P* xr = reinterpret_cast<const P*>(x + row * Sk);

  float mx = -FLT_MAX;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P p = xr[i];
    cache[i] = p;
#pragma unroll
    for (int k = 0; k < VEC; ++k)
      if (i * VEC + k <= limit) mx = fmaxf(mx, static_cast<float>(p.v[k]) * scale);
  }
  mx = block_max(mx);

  float sum = 0.f;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P p = cache[i];
#pragma unroll
    for (int k = 0; k < VEC; ++k)
      if (i * VEC + k <= limit) sum += __expf(static_cast<float>(p.v[k]) * scale - mx);
  }
  const float inv = 1.f / block_sum(sum);

  P* yr = reinterpret_cast<P*>(y + row * Sk);
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P p = cache[i], o;
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      float e = (i * VEC + k <= limit) ? __expf(static_cast<float>(p.v[k]) * scale - mx) * inv : 0.f;
      o.v[k] = static_cast<T>(e);
    }
    yr[i] = o;
  }
}

// ---------------------------------------------------------------------------
// Host-side launch helpers
// ---------------------------------------------------------------------------
bool is_aligned16(const torch::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

int pick_threads(int nv) {
  int t = ((nv + 31) / 32) * 32;
  return std::max(32, std::min(kMaxThreads, t));
}

template <typename K>
void set_smem(K kernel, size_t smem) {
  if (smem > 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem)));
  }
}

void check_input(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// Calls body.template operator()<VEC>() with VEC = 16 / sizeof(T) when every
// pointer is 16-byte aligned and N is a multiple of it, otherwise VEC = 1.
#define LAUNCH_VEC(T, N, ALIGNED, ...)                         \
  do {                                                         \
    constexpr int kVec = 16 / sizeof(T);                       \
    if ((ALIGNED) && (N) % kVec == 0) {                        \
      constexpr int VEC = kVec;                                \
      __VA_ARGS__();                                           \
    } else {                                                   \
      constexpr int VEC = 1;                                   \
      __VA_ARGS__();                                           \
    }                                                          \
  } while (0)

}  // namespace

torch::Tensor layernorm(torch::Tensor x, torch::Tensor w, torch::Tensor b, double eps) {
  check_input(x, "x"); check_input(w, "weight"); check_input(b, "bias");
  const int N = x.size(-1);
  TORCH_CHECK(w.numel() == N && b.numel() == N, "weight/bias must have shape [N]");
  TORCH_CHECK(w.scalar_type() == x.scalar_type() && b.scalar_type() == x.scalar_type(),
              "dtype mismatch");
  const int64_t rows = x.numel() / N;
  auto y = torch::empty_like(x);
  if (rows == 0) return y;
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool aligned = is_aligned16(x) && is_aligned16(w) && is_aligned16(b) && is_aligned16(y);

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "layernorm", [&] {
    LAUNCH_VEC(scalar_t, N, aligned, [&] {
      const size_t smem = static_cast<size_t>(N) * sizeof(scalar_t);
      auto kernel = layernorm_kernel<scalar_t, VEC>;
      set_smem(kernel, smem);
      kernel<<<rows, pick_threads(N / VEC), smem, stream>>>(
          x.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
          y.data_ptr<scalar_t>(), N, static_cast<float>(eps));
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

std::vector<torch::Tensor> fused_add_rmsnorm(torch::Tensor x, torch::Tensor residual,
                                             torch::Tensor w, double eps) {
  check_input(x, "x"); check_input(residual, "residual"); check_input(w, "weight");
  TORCH_CHECK(x.sizes() == residual.sizes(), "x and residual must have the same shape");
  const int N = x.size(-1);
  TORCH_CHECK(w.numel() == N, "weight must have shape [N]");
  TORCH_CHECK(w.scalar_type() == x.scalar_type() && residual.scalar_type() == x.scalar_type(),
              "dtype mismatch");
  const int64_t rows = x.numel() / N;
  auto y = torch::empty_like(x);
  auto res_out = torch::empty_like(x);
  if (rows == 0) return {y, res_out};
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool aligned = is_aligned16(x) && is_aligned16(residual) && is_aligned16(w) &&
                       is_aligned16(y) && is_aligned16(res_out);

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "fused_add_rmsnorm", [&] {
    LAUNCH_VEC(scalar_t, N, aligned, [&] {
      const size_t smem = static_cast<size_t>(N) * sizeof(scalar_t);
      auto kernel = fused_add_rmsnorm_kernel<scalar_t, VEC>;
      set_smem(kernel, smem);
      kernel<<<rows, pick_threads(N / VEC), smem, stream>>>(
          x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(),
          y.data_ptr<scalar_t>(), res_out.data_ptr<scalar_t>(), N, static_cast<float>(eps));
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, res_out};
}

torch::Tensor scaled_masked_softmax(torch::Tensor scores, double scale, bool causal) {
  check_input(scores, "scores");
  TORCH_CHECK(scores.dim() >= 2, "scores must be [..., Sq, Sk]");
  const int Sk = scores.size(-1);
  const int Sq = scores.size(-2);
  const int64_t rows = scores.numel() / Sk;
  auto y = torch::empty_like(scores);
  if (rows == 0) return y;
  const c10::cuda::CUDAGuard guard(scores.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool aligned = is_aligned16(scores) && is_aligned16(y);

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, scores.scalar_type(), "scaled_masked_softmax", [&] {
    LAUNCH_VEC(scalar_t, Sk, aligned, [&] {
      const size_t smem = static_cast<size_t>(Sk) * sizeof(scalar_t);
      auto kernel = scaled_masked_softmax_kernel<scalar_t, VEC>;
      set_smem(kernel, smem);
      kernel<<<rows, pick_threads(Sk / VEC), smem, stream>>>(
          scores.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), Sq, Sk,
          static_cast<float>(scale), causal);
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("layernorm", &layernorm, "Fused LayerNorm (CUDA)");
  m.def("fused_add_rmsnorm", &fused_add_rmsnorm, "Fused residual add + RMSNorm (CUDA)");
  m.def("scaled_masked_softmax", &scaled_masked_softmax, "Fused scale + causal mask + softmax (CUDA)");
}
