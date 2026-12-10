#!/bin/bash
# Submit the final sweep for one GPU type: tuning + correctness first, then the 4-task sweep array,
# which starts only once tuning succeeded.
#   scripts/sbatch/submit.sh h200   every stage queued twice, on csd-h200-cml (csd-sarahwie) AND on
#                                   cml-scavenger's H200s; the first copy to start runs it (lock.sh),
#                                   the other exits at once
#   scripts/sbatch/submit.sh h100   cml-scavenger H100-SXM only (csd-sarahwie has no H100 nodes)
# Results: results/final_sweep/<gpu>/{tune_bwd.txt,tune_bwd.json,tests.txt,sweep_*.jsonl,logs/}
# To redo a stage, delete results/final_sweep/<gpu>/locks/<stage> first.
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU="${1:?usage: submit.sh h200|h100}"
mkdir -p "results/final_sweep/$GPU/logs"
SCAV=(--partition=cml-scavenger --account=cml-scavenger --qos=cml-scavenger --requeue --open-mode=append)

if [ "$GPU" = h200 ]; then
    t1=$(sbatch --parsable scripts/sbatch/h200_tune.sbatch)
    t2=$(sbatch --parsable "${SCAV[@]}" --gres=gpu:h200-sxm:1 scripts/sbatch/h200_tune.sbatch)
    dep="afterok:$t1?afterok:$t2"  # either copy's tuning succeeding (the losing copy exits non-zero)
    s1=$(sbatch --parsable --dependency="$dep" scripts/sbatch/h200_sweep.sbatch)
    s2=$(sbatch --parsable --dependency="$dep" "${SCAV[@]}" --gres=gpu:h200-sxm:1 scripts/sbatch/h200_sweep.sbatch)
    echo "h200: tune $t1 (csd) / $t2 (cml-scavenger); sweep arrays $s1 (csd) / $s2 (cml-scavenger)"
else
    t=$(sbatch --parsable "scripts/sbatch/${GPU}_tune.sbatch")
    s=$(sbatch --parsable --dependency="afterok:$t" "scripts/sbatch/${GPU}_sweep.sbatch")
    echo "$GPU: tune job $t, sweep array $s (starts after $t succeeds)"
fi
