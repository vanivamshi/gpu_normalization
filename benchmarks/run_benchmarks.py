"""Benchmark fused kernels against eager PyTorch and write results/.

    python benchmarks/run_benchmarks.py            # everything
    python benchmarks/run_benchmarks.py --only norm
    python benchmarks/run_benchmarks.py --only attn

Timing uses triton.testing.do_bench (median over many runs, L2 flushed
between runs). Speedup is reported against the eager PyTorch baseline; the
project target is >= 1.5x.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import triton

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gpu_norm import cuda_ext, reference, triton_kernels  # noqa: E402

TARGET = 1.5
DTYPE = torch.float16


def bench(fn) -> float:
    return triton.testing.do_bench(fn, warmup=25, rep=100, return_mode="median")


def gbps(nbytes: int, ms: float) -> float:
    return nbytes / (ms * 1e-3) / 1e9


def bench_norms(rows_out):
    shapes = [(4096, 768), (4096, 4096), (16384, 4096), (8192, 8192), (32768, 1024)]
    for M, N in shapes:
        x = torch.randn(M, N, device="cuda", dtype=DTYPE)
        r = torch.randn_like(x)
        w = torch.randn(N, device="cuda", dtype=DTYPE)
        b = torch.randn(N, device="cuda", dtype=DTYPE)
        es = x.element_size()

        # LayerNorm: read x, write y (weights negligible).
        ln_bytes = 2 * M * N * es
        base = bench(lambda: reference.layernorm(x, w, b))
        for impl, fn in [("cuda", cuda_ext.layernorm), ("triton", triton_kernels.layernorm)]:
            ms = bench(lambda: fn(x, w, b))
            rows_out.append(dict(op="layernorm", shape=f"{M}x{N}", impl=impl, baseline="F.layer_norm",
                                 base_ms=base, ms=ms, speedup=base / ms, gbps=gbps(ln_bytes, ms)))

        # Add + RMSNorm: read x, r; write y, h.
        rms_bytes = 4 * M * N * es
        base = bench(lambda: reference.fused_add_rmsnorm(x, r, w))
        for impl, fn in [("cuda", cuda_ext.fused_add_rmsnorm), ("triton", triton_kernels.fused_add_rmsnorm)]:
            ms = bench(lambda: fn(x, r, w))
            rows_out.append(dict(op="add_rmsnorm", shape=f"{M}x{N}", impl=impl, baseline="eager",
                                 base_ms=base, ms=ms, speedup=base / ms, gbps=gbps(rms_bytes, ms)))


def bench_attention(rows_out):
    shapes = [(4, 16, 1024, 64), (2, 16, 2048, 64), (2, 16, 2048, 128), (1, 16, 4096, 64), (1, 16, 4096, 128)]
    for causal in (False, True):
        for B, H, S, D in shapes:
            q, k, v = (torch.randn(B, H, S, D, device="cuda", dtype=DTYPE) for _ in range(3))
            flops = 4 * B * H * S * S * D * (0.5 if causal else 1.0)
            base = bench(lambda: reference.attention(q, k, v, causal))
            impls = [
                ("cuda_softmax", lambda: reference.attention_cuda_softmax(q, k, v, causal)),
                ("triton_flash", lambda: triton_kernels.flash_attention(q, k, v, causal)),
                ("torch_sdpa (ref)", lambda: reference.sdpa(q, k, v, causal)),
            ]
            for impl, fn in impls:
                ms = bench(fn)
                rows_out.append(dict(op="attention" + ("_causal" if causal else ""), shape=f"{B}x{H}x{S}x{D}",
                                     impl=impl, baseline="eager", base_ms=base, ms=ms, speedup=base / ms,
                                     tflops=flops / (ms * 1e-3) / 1e12))


def write_results(rows):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    keys = ["op", "shape", "impl", "baseline", "base_ms", "ms", "speedup", "gbps", "tflops"]
    with open(out / "benchmarks.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})

    dev = torch.cuda.get_device_name()
    lines = [f"# Benchmark results ({dev}, fp16)", "",
             f"Speedup is vs. the eager PyTorch baseline; target >= {TARGET}x.", "",
             "| op | shape | impl | baseline ms | kernel ms | speedup | throughput | target |",
             "|---|---|---|---:|---:|---:|---:|:---:|"]
    for r in rows:
        thr = f"{r['gbps']:.0f} GB/s" if "gbps" in r else f"{r['tflops']:.1f} TFLOP/s"
        ok = "" if "ref" in r["impl"] else ("yes" if r["speedup"] >= TARGET else "no")
        lines.append(f"| {r['op']} | {r['shape']} | {r['impl']} | {r['base_ms']:.3f} | {r['ms']:.3f} | "
                     f"{r['speedup']:.2f}x | {thr} | {ok} |")
    (out / "benchmarks.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["norm", "attn"])
    args = p.parse_args()
    torch.manual_seed(0)
    rows = []
    if args.only in (None, "norm"):
        bench_norms(rows)
    if args.only in (None, "attn"):
        bench_attention(rows)
    write_results(rows)


if __name__ == "__main__":
    main()
