#!/bin/bash
# Stage 2 of the final sweep (called by <gpu>_sweep.sbatch, from the repo root): one array task per
# sweep around the base config B=4, T=4096, C=4096, n=4, L=1. Rows go to $OUT/sweep_<name>.jsonl;
# --resume skips rows a preempted / requeued run already wrote.
set -euo pipefail
OUT="$1"
SWEEPS=(batch seq hidden layers)
NAME="${SWEEPS[${SLURM_ARRAY_TASK_ID:-0}]}"
source /fs/nexus-scratch/scheng03/miniconda3/etc/profile.d/conda.sh
conda activate mhc
module load cuda/13.1.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
export MHC_TUNED_CONFIGS="$OUT/tune_bwd.json"  # backward block sizes tuned on this GPU type (stage 1)
source scripts/sbatch/lock.sh
if ! take_lock "$OUT" "sweep_$NAME"; then echo "# $NAME sweep already taken by another copy of this job; exiting"; exit 0; fi

echo "# $(date -Is) job ${SLURM_JOB_ID:-} task ${SLURM_ARRAY_TASK_ID:-} ($NAME) on $(hostname)"
python bench_layers.py --impls no_mhc manual triton tilelang triton_fused \
    --base 4 4096 4096 4 1 --sweep "$NAME" \
    --values batch=1,2,4,8,16 seq=1024,2048,4096,16384 hidden=1024,2560,4096,5120,7168 layers=1,4,8 \
    --kernels --resume --out "$OUT/sweep_$NAME.jsonl"
echo "# $(date -Is) done"
