#!/bin/bash
# Stage 1 of the final sweep (called by <gpu>_tune.sbatch, from the repo root): block-size search of
# the fused backward kernels at the base shape (M = B*T = 16384, C = 4096); output, chosen configs and
# tuning wall time -> $OUT/tune_bwd.{txt,json}. Skipped if tune_bwd.json already exists.
# The sweep starts once this succeeds; the correctness tests (run_tests.sh) run after the sweep.
set -euo pipefail
OUT="$1"
mkdir -p "$OUT"
source /fs/nexus-scratch/scheng03/miniconda3/etc/profile.d/conda.sh
conda activate mhc
module load cuda/13.1.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
unset MHC_TUNED_CONFIGS  # tune against the built-in defaults
if [ -s "$OUT/tune_bwd.json" ]; then echo "# $OUT/tune_bwd.json exists; not re-tuning"; exit 0; fi
source scripts/sbatch/lock.sh
if ! take_lock "$OUT" tune; then echo "# tuning already taken by another copy of this job; exiting"; exit 3; fi

echo "# $(date -Is) job ${SLURM_JOB_ID:-} on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
start=$(date +%s)
python scripts/tune_fused_kernels.py --M 16384 --n 4 --C 4096 \
    --kernels post_bwd_gf pre_bwd_reduce pre_bwd_dx --json "$OUT/tune_bwd.json" > "$OUT/tune_bwd.txt" 2>&1
echo "# tuning done in $(( $(date +%s) - start )) s"

echo "# total $(( $(date +%s) - start )) s"
