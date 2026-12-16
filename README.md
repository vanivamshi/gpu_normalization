# gpu_normalization

Fused attention and normalization kernels written in **CUDA** and **Triton**, set up for
profiling with **Nsight Compute**. The goal was a **≥ 1.5x speedup** over eager PyTorch,
reached through **kernel fusion** and **memory-traffic optimization**.

Measured on an NVIDIA A40 in fp16 against eager PyTorch:

| Kernel | Speedup | Target met? |
|---|---:|:---:|
| Residual add + RMSNorm (CUDA and Triton) | **5.7 – 5.9x** | ✅ all shapes |
| Attention with a fused CUDA softmax | **3.2 – 4.4x** | ✅ all shapes |
| Flash attention (Triton) | **9 – 37x** | ✅ all shapes |
| LayerNorm (CUDA and Triton) | 1.03 – 1.50x | ⚠️ large shapes only (see [Results](#5-results)) |
| A whole transformer block (norm, QKV projection, attention) | **3.9x** CUDA, **14.7x** Triton | ✅ |

---

## Contents

1. [Background: why GPU code is slow](#1-background-why-gpu-code-is-slow)
2. [What we built](#2-what-we-built)
3. [How each kernel works](#3-how-each-kernel-works)
4. [How we checked correctness](#4-how-we-checked-correctness)
5. [Results](#5-results)
6. [Profiling: proof that fusion happened](#6-profiling-proof-that-fusion-happened)
7. [Running it yourself](#7-running-it-yourself)
8. [Project layout](#8-project-layout)
9. [Limitations and next steps](#9-limitations-and-next-steps)
10. [Glossary](#10-glossary)

---

## 1. Background: why GPU code is slow

### The GPU usually waits on memory, not math

| A40 capability | Roughly |
|---|---|
| fp16 tensor-core math | ~150 trillion operations/second |
| Memory bandwidth (HBM ↔ chip) | ~700 GB/s on paper, **~556 GB/s** measured with a plain copy |

The chip can compute far faster than it can fetch data. Operations like normalization or
softmax do only a few math operations per byte. For them, **run time ≈ bytes moved ÷ memory
bandwidth**. These are called **memory-bound** kernels. To speed them up, **move fewer bytes**.

### The memory hierarchy

```
registers      fastest, private to each thread
shared memory  ~100 KB per SM, shared within a thread block
L2 cache       6 MB
HBM (VRAM)     46 GB, slowest: every trip here costs time
```

The rule is to load data from HBM **once**, do all the work while it sits in registers or
shared memory, and write the result **once**.

### Why eager PyTorch wastes bandwidth

In eager mode, every PyTorch operation is a separate GPU kernel. Each kernel reads its inputs
from HBM and writes its output back, and the next kernel reads that output again. Take this
RMSNorm code:

```python
h  = x + residual                                    # kernel: read x, r  → write h
hf = h.float()                                       # kernel: read h     → write hf
hf = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)  # pow, mean, add, rsqrt, mul: 5 more kernels
out = (hf * weight.float()).to(x.dtype)              # more kernels
```

That is **10 kernel launches**, with the data travelling through HBM about 10 times.
The math is trivial; nearly all of the time is spent moving memory.

### The fix: kernel fusion

**Fusion** means writing one kernel that does all of those steps on data that is already
on-chip:

```
eager:  x,r → [add] → HBM → [cast] → HBM → [pow] → HBM → [mean] → HBM → … → y
fused:  x,r → [ one kernel: add, square, mean, rsqrt, scale, all on-chip ] → y
```

That idea is the whole project. Everything else is a technique for making the single kernel
run as fast as the hardware allows.

---

## 2. What we built

| Kernel | CUDA | Triton | Replaces |
|---|:---:|:---:|---|
| **LayerNorm** | ✓ | ✓ | `F.layer_norm` |
| **Residual add + RMSNorm** | ✓ | ✓ | the 10-kernel eager code above (used in LLaMA-style models) |
| **Scale + causal mask + softmax** | ✓ | | the scale → mask → fp32 softmax → cast chain inside attention |
| **Flash attention (forward pass)** | | ✓ | the whole `softmax(QKᵀ·scale + mask) · V` |

**Why both CUDA and Triton?**
- **CUDA** (C++) gives full manual control over threads, shared memory and vector loads.
  It's more code, but nothing is hidden.
- **Triton** (Python) works on whole blocks of data, and its compiler handles the low-level
  details. It's much shorter.

Writing the same kernel both ways lets you compare. In this project the Triton norms matched
the hand-written CUDA ones to within 1%.

---

## 3. How each kernel works

### 3.1 Normalization kernels (LayerNorm, add + RMSNorm) — [csrc/kernels.cu](csrc/kernels.cu), [gpu_norm/triton_kernels/norms.py](gpu_norm/triton_kernels/norms.py)

Each row of the input (one token's hidden vector, for example 4096 numbers) is handled by
**one thread block** in CUDA or **one program** in Triton.

```
Step 1  load the row from HBM once  →  keep it in shared memory (CUDA) or registers (Triton)
Step 2  reduce: sum (LayerNorm mean) or sum of squares (RMSNorm)          ← on-chip
Step 3  reduce again: variance (LayerNorm only)                            ← on-chip
Step 4  normalize, multiply by weight, add bias, write to HBM once
```

The techniques involved:

| Technique | What it does | Where in the code |
|---|---|---|
| **Fusion** | All steps in one kernel, so HBM is touched once per element | the whole kernel |
| **128-bit vectorized loads** | One instruction loads 8 fp16 values (16 bytes) instead of 1 | `Pack<T, VEC>` in [csrc/common.cuh](csrc/common.cuh) |
| **Fallback path** | If data isn't 16-byte aligned (e.g. row length 4097), use `VEC=1` | `LAUNCH_VEC` macro |
| **Warp-shuffle reductions** | 32 threads add their values by swapping registers directly, without memory | `warp_sum`, `block_sum` |
| **fp32 accumulation** | Data stays fp16 in memory, but sums are done in fp32 for accuracy | `static_cast<float>` |
| **Two-pass variance** | Computes `Σ(x−mean)²` instead of the unstable `E[x²]−mean²`; free, because the row is already on-chip | LayerNorm pass 2 |
| **Matching eager rounding** | `x + residual` is rounded to fp16 before normalizing, exactly as eager does | `fused_add_rmsnorm_kernel` |

The fused add + RMSNorm reads `x` and `residual` once, then writes `y` and `residual_out` once.
That is the minimum possible traffic: 4 bytes moved per element per fp16 tensor
involved, instead of about 10 HBM round-trips.

### 3.2 Fused softmax for attention — [csrc/kernels.cu](csrc/kernels.cu)

Standard attention computes `S = QKᵀ` with a matrix multiply, then `P = softmax(S·scale + mask)`,
then `O = P·V` with another matrix multiply. We kept PyTorch's matrix multiplies (cuBLAS is
already excellent at those) and replaced everything between them with one kernel:

```
row of S → [scale → apply causal mask → max → exp → sum → divide] → row of P
```

Eager PyTorch runs about 6 kernels for this part, including converting to fp32 and back.
Ours runs one. Attention speedup: **3.2 – 4.4x**.

### 3.3 Flash attention — [gpu_norm/triton_kernels/attention.py](gpu_norm/triton_kernels/attention.py)

The fused softmax still writes the full `S` matrix (sequence × sequence, per head) to HBM.
At sequence length 4096 and 16 heads that is 512 MB, written and read back.

Flash attention never stores `S`. It processes attention in tiles:

```
for each tile of 64-128 query rows (one program):
    keep Q tile on-chip
    for each tile of 32-64 keys:
        s = Q · Kᵀ            (tensor cores, on-chip)
        apply scale and causal mask
        update running max and running sum   ← "online softmax"
        acc += softmax-weights · V
    write the output tile once
```

The trick is the **online softmax**. You normally need the whole row to know its max and sum.
Here a running max and running sum are kept instead, and the partial result is rescaled
whenever a larger max shows up. Other details:

- **Causal skipping:** key tiles that are entirely in the "future" are never loaded. That
  saves about half the work for causal attention.
- **`exp2` with `log2(e)` folded into the scale:** a cheaper exponential instruction.
- **Autotuning:** Triton tries 16 tile-size, warp and pipeline-stage combinations and keeps
  the fastest one for each shape.

Result: **9 – 37x** over eager attention. It runs at **0.89 – 1.19x** the speed of PyTorch's
own fused attention (`scaled_dot_product_attention`, the FlashAttention-2 backend), so it is
roughly on par with an industrial implementation.

---

## 4. How we checked correctness

[tests/test_correctness.py](tests/test_correctness.py) has **104 tests, all passing**. Every
kernel is compared against an fp32 PyTorch reference across:

- **dtypes:** fp16, bf16 and fp32
- **shapes:** tiny (1×64), typical (4096×768), large (16×8192), and awkward sizes
  (1000, 4097) that force the non-vectorized fallback path
- **attention:** causal and non-causal; head dims 32, 64 and 128; sequence lengths that are not
  multiples of the tile size (77, 300)

The `residual_out` of add + RMSNorm must match eager **bit for bit**, and it does.

---

## 5. Results

Full tables: [results/benchmarks.md](results/benchmarks.md) and [results/benchmarks.csv](results/benchmarks.csv).
Timing uses `triton.testing.do_bench`: the median over many runs, with the L2 cache flushed
between runs.

### Normalization (fp16)

| Shape (rows × hidden) | add+RMSNorm CUDA | add+RMSNorm Triton | LayerNorm CUDA | LayerNorm Triton |
|---|---:|---:|---:|---:|
| 4096 × 768 | 5.79x | 5.90x | 1.03x | 1.04x |
| 4096 × 4096 | 5.80x | 5.81x | 1.43x | 1.43x |
| 16384 × 4096 | 5.75x | 5.76x | 1.48x | 1.48x |
| 8192 × 8192 | 5.70x | 5.68x | 1.50x | 1.49x |
| 32768 × 1024 | 5.76x | 5.77x | 1.24x | 1.25x |

**The norm kernels are at the hardware limit.** They move data at **~560 GB/s**. A plain
`y.copy_(x)`, which does no math at all, reaches **556 GB/s** on this GPU. A kernel cannot move
memory faster than a copy, so these kernels cannot get faster. This ceiling is called the
**roofline**.

**Why LayerNorm stays below 1.5x on small shapes.** PyTorch's `F.layer_norm` is already one
fused kernel, so there are no redundant HBM trips to remove. Our gain over it comes only from
better bandwidth use: about 380 GB/s for PyTorch versus about 560 GB/s for ours. On small
inputs like 4096×768 (about 12 MB), the fixed cost of launching a kernel dominates and both
versions take about 27 µs.

### Attention (fp16, causal, batch × heads × sequence × head_dim)

| Shape | Eager | CUDA softmax | Triton flash | PyTorch SDPA (reference) |
|---|---:|---:|---:|---:|
| 4×16×1024×64 | 4.46 ms | 1.09 ms (4.1x) | **0.135 ms (33x)** | 0.160 ms |
| 2×16×2048×64 | 9.05 ms | 2.09 ms (4.3x) | **0.248 ms (37x)** | 0.247 ms |
| 2×16×2048×128 | 9.17 ms | 2.20 ms (4.2x) | **0.467 ms (20x)** | 0.416 ms |
| 1×16×4096×64 | 17.9 ms | 4.11 ms (4.4x) | **0.477 ms (38x)** | 0.446 ms |
| 1×16×4096×128 | 18.2 ms | 4.38 ms (4.2x) | **0.880 ms (21x)** | 0.800 ms |

> **Caveat:** our eager baseline computes softmax in fp32, as Hugging Face-style models
> usually do. That adds conversion traffic and makes eager slower, which inflates the
> speedups vs eager. The fairest comparison for flash attention is the SDPA column, where
> we are roughly even.

### End-to-end: one transformer block

The block is residual add + RMSNorm, then the QKV projection, then causal attention, with
batch 2, sequence 2048, 16 heads and fp16:

| Block | Time | Speedup | Max difference vs eager |
|---|---:|---:|---:|
| Eager PyTorch | 9.78 ms | 1.0x | — |
| CUDA kernels (add + RMSNorm, fused softmax) | 2.50 ms | **3.9x** | 9.8e-4 |
| Triton kernels (add + RMSNorm, flash attention) | 0.66 ms | **14.7x** | 2.0e-3 |

Differences around 1e-3 are normal fp16 rounding.

---

## 6. Profiling: proof that fusion happened

[profiling/kernel_breakdown.py](profiling/kernel_breakdown.py) uses `torch.profiler` to count the
GPU kernels each version launches. Inputs are 16384×4096 for the norms and 2×16×2048×64
(causal) for attention:

| Operation | Eager | Ours |
|---|---|---|
| add + RMSNorm | **10 kernels**, 5473 µs | **1 kernel**, 952 µs |
| Attention | **10 kernels**, 9040 µs | **1 kernel** (Triton flash), 242 µs |
| Attention, CUDA path | **10 kernels**, 9040 µs | **3 kernels** (2 matmuls + fused softmax), 2079 µs |
| LayerNorm | 1 kernel, 700 µs | 1 kernel, 472 µs |

### Nsight Compute

[profiling/ncu_profile.sh](profiling/ncu_profile.sh) records a full Nsight Compute report for one
kernel. That report shows the per-kernel detail: memory throughput as a % of peak, occupancy,
warp stalls, and source-line hotspots (the CUDA code is built with `-lineinfo` for this).

```bash
profiling/ncu_profile.sh add_rmsnorm_cuda      # writes profiling/reports/add_rmsnorm_cuda.ncu-rep
profiling/ncu_profile.sh --summary             # duration and DRAM throughput for all norm kernels
ncu-ui profiling/reports/add_rmsnorm_cuda.ncu-rep
```

The metrics to check:
- `dram__throughput.avg.pct_of_peak_sustained_elapsed`: the norm kernels should be near peak
- for attention, tensor-core utilization and shared-memory bank conflicts

> **Not run yet.** In the container where this was built, ncu failed with `ERR_NVGPUCTRPERM`:
> GPU performance counters are locked to admin users. To allow access, run as root, set
> the driver option `NVreg_RestrictProfilingOnAdminUsers=0`, or start Docker with
> `--cap-add=SYS_ADMIN`. `kernel_breakdown.py` above works without these permissions.

---

## 7. Running it yourself

Requirements: an NVIDIA GPU, the CUDA toolkit (`nvcc`), and Python with PyTorch and Triton.

```bash
pip install -r requirements.txt

python -m pytest tests -q                    # 104 correctness tests
                                             # (the first run compiles the CUDA code, ~1 min)
python benchmarks/run_benchmarks.py          # all benchmarks → results/benchmarks.md
python benchmarks/run_benchmarks.py --only norm
python profiling/kernel_breakdown.py add_rmsnorm_eager add_rmsnorm_cuda
```

Using the kernels from your own code:

```python
from gpu_norm import cuda_ext, triton_kernels

y, residual_out = cuda_ext.fused_add_rmsnorm(x, residual, weight)   # or triton_kernels.*
y = triton_kernels.layernorm(x, weight, bias)
o = triton_kernels.flash_attention(q, k, v, causal=True)            # q, k, v: [B, H, S, D]
```

---

## 8. Project layout

```
gpu_normalization/
├── csrc/
│   ├── common.cuh            vector packs (Pack<T,N>), warp and block reductions
│   └── kernels.cu            CUDA: layernorm, fused_add_rmsnorm, scaled_masked_softmax
├── gpu_norm/
│   ├── cuda_ext.py           compiles csrc/ on first use (cached in build/)
│   ├── triton_kernels/
│   │   ├── norms.py          Triton layernorm + fused_add_rmsnorm
│   │   └── attention.py      Triton flash attention (forward)
│   └── reference.py          eager PyTorch baselines + PyTorch SDPA reference
├── tests/test_correctness.py 104 correctness tests
├── benchmarks/run_benchmarks.py
├── profiling/
│   ├── profile_target.py     runs a single kernel for profilers
│   ├── ncu_profile.sh        Nsight Compute wrapper
│   └── kernel_breakdown.py   torch.profiler kernel counts and timing
└── results/                  benchmark output (markdown + csv)
```

---

## 9. Limitations and next steps

**Current limitations**
- Forward pass only, so these kernels can't be used for training yet.
- Flash attention supports self-attention with head dims 16, 32, 64 or 128, and no padding masks.
- A norm row must fit on-chip: up to about 24K elements in fp16 for CUDA and 32K for Triton.
- No Nsight Compute reports have been recorded yet (see the permissions note above).

**Next steps**
- Backward kernels: LayerNorm/RMSNorm gradients, and flash attention backward
- A native CUDA flash attention using tensor-core `mma.sync` and async copies (`cp.async`)
- LayerNorm for small shapes: several rows per block to spread out the launch cost
- RMSNorm fused with fp8/int8 quantization of its output

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **HBM** | The GPU's main memory (VRAM). Large but slow compared with on-chip memory. |
| **Kernel** | A function that runs on the GPU. Every eager PyTorch operation launches at least one. |
| **Kernel fusion** | Combining several operations into one kernel so intermediate results never go to HBM. |
| **Memory-bound** | Speed is limited by bytes moved, not math. Norms and softmax are memory-bound. |
| **Compute-bound** | Speed is limited by math throughput. Large matrix multiplies are compute-bound. |
| **Roofline** | The hardware's maximum speed for a kernel. Once you reach it, you're done. |
| **Thread block / SM** | A group of threads that share fast shared memory; it runs on one streaming multiprocessor (SM). |
| **Warp** | 32 threads that execute together and can exchange registers with shuffle instructions. |
| **Vectorized load** | Loading 16 bytes with one instruction instead of 2 bytes with each of eight. |
| **Online softmax** | Computing softmax tile by tile with a running max and sum, so the full row never needs to be stored. |
| **Tensor cores** | Specialized matrix-multiply units, about 8x faster than regular cores for fp16. |
| **Autotuning** | Trying several kernel configurations and keeping the fastest one for each input shape. |
