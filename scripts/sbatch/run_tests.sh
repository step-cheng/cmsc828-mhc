#!/bin/bash
# Stage 3 of the final sweep (called by <gpu>_tests.sbatch after the sweep; never blocks it): output and
# every gradient of each layer vs the fp32 reference at every hidden size of the sweep, with the tuned
# backward configs active -> $OUT/tests.txt. The scalar alpha gradients get a 1.2e-1 limit here: with
# only 256 tokens their bf16 summation error alone reaches ~0.05-0.11 for every implementation (TE and
# TileKernels included) at C = 2560, and flips between runs.
set -uo pipefail
OUT="$1"
source /fs/nexus-scratch/scheng03/miniconda3/etc/profile.d/conda.sh
conda activate mhc
module load cuda/13.1.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
export MHC_TUNED_CONFIGS="$OUT/tune_bwd.json"
source scripts/sbatch/lock.sh
if ! take_lock "$OUT" tests; then echo "# tests already taken by another copy of this job; exiting"; exit 0; fi
echo "# $(date -Is) job ${SLURM_JOB_ID:-} on $(hostname)" | tee "$OUT/tests.txt"
status=0
for C in 1024 2560 4096 5120 7168; do
    echo "== hidden $C" >> "$OUT/tests.txt"
    python tests/test_layers.py --n 4 --hidden "$C" --seq 128 --batch 2 --alpha-tol 1.2e-1 \
        --impls manual triton tilelang triton_fused >> "$OUT/tests.txt" 2>&1 || status=1
done
python tests/test_no_cycles.py >> "$OUT/tests.txt" 2>&1 || status=1
echo "# $(date -Is) done, status $status" | tee -a "$OUT/tests.txt"
exit $status
