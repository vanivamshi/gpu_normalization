#!/usr/bin/env bash
# Profile one target with Nsight Compute.
#
#   profiling/ncu_profile.sh add_rmsnorm_cuda            # full report -> profiling/reports/
#   SET=basic profiling/ncu_profile.sh attention_triton  # lighter metric set
#   profiling/ncu_profile.sh --summary                   # DRAM throughput table for all norm targets
#
# Open .ncu-rep files with `ncu-ui`, or print them with `ncu --import <file> --page details`.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p profiling/reports

if [[ "${1:-}" == "--summary" ]]; then
  for t in layernorm_eager layernorm_cuda layernorm_triton add_rmsnorm_eager add_rmsnorm_cuda add_rmsnorm_triton; do
    echo "== $t"
    ncu --nvtx --nvtx-include "$t/" --launch-count 12 \
        --metrics gpu__time_duration.sum,dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed \
        --print-summary per-kernel \
        python profiling/profile_target.py "$t" --iters 1
  done
  exit 0
fi

target="${1:?usage: ncu_profile.sh <target>|--summary}"
ncu --set "${SET:-full}" --import-source yes \
    --nvtx --nvtx-include "$target/" \
    -f -o "profiling/reports/$target" \
    python profiling/profile_target.py "$target" --iters 1
echo "wrote profiling/reports/$target.ncu-rep"
