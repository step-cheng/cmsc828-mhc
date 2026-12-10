#!/bin/bash
# Stage 1 of the final sweep (called by <gpu>_tune.sbatch, from the repo root):
#   1. block-size search of the fused backward kernels at the base shape (M = B*T = 16384, C = 4096);
#      output, chosen configs and tuning wall time -> $OUT/tune_bwd.{txt,json}
#   2. correctness of every layer at every hidden size of the sweep, with the tuned configs active
#      (output + every gradient vs the fp32 reference) -> $OUT/tests.txt
# A failure in either stops the sweep (it is submitted with --dependency=afterok).
set -euo pipefail
OUT="$1"
mkdir -p "$OUT"
source /fs/nexus-scratch/scheng03/miniconda3/etc/profile.d/conda.sh
conda activate mhc
module load cuda/13.1.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
unset MHC_TUNED_CONFIGS  # tune against the built-in defaults
source scripts/sbatch/lock.sh
if ! take_lock "$OUT" tune; then echo "# tuning already taken by another copy of this job; exiting"; exit 3; fi

echo "# $(date -Is) job ${SLURM_JOB_ID:-} on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
start=$(date +%s)
python scripts/tune_fused_kernels.py --M 16384 --n 4 --C 4096 \
    --kernels post_bwd_gf pre_bwd_reduce pre_bwd_dx --json "$OUT/tune_bwd.json" > "$OUT/tune_bwd.txt" 2>&1
echo "# tuning done in $(( $(date +%s) - start )) s"

export MHC_TUNED_CONFIGS="$OUT/tune_bwd.json"
: > "$OUT/tests.txt"
for C in 1024 2560 4096 5120 7168; do
    echo "== hidden $C" >> "$OUT/tests.txt"
    python tests/test_layers.py --n 4 --hidden "$C" --seq 128 --batch 2 \
        --impls manual triton tilelang triton_fused >> "$OUT/tests.txt" 2>&1
done
python tests/test_no_cycles.py >> "$OUT/tests.txt" 2>&1
echo "# tests passed; total $(( $(date +%s) - start )) s"
