"""Per-kernel breakdown via torch.profiler (no performance-counter permissions needed).

Shows the fusion directly: how many kernels each implementation launches and
where the GPU time goes.

    python profiling/kernel_breakdown.py add_rmsnorm_eager add_rmsnorm_cuda
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_target import targets  # noqa: E402

ITERS = 10


def main():
    t = targets()
    names = sys.argv[1:] or sorted(t)
    for name in names:
        fn = t[name]
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(ITERS):
                fn()
            torch.cuda.synchronize()
        kernels = [e for e in prof.key_averages() if e.device_type.name == "CUDA" and e.count > 0]
        total_us = sum(e.device_time_total for e in kernels) / ITERS
        launches = sum(e.count for e in kernels) / ITERS
        print(f"\n== {name}: {launches:.0f} kernel launches, {total_us:.1f} us GPU time per call")
        for e in sorted(kernels, key=lambda e: -e.device_time_total):
            print(f"   {e.device_time_total / ITERS:9.1f} us  x{e.count // ITERS:<3} {e.key[:90]}")


if __name__ == "__main__":
    main()
