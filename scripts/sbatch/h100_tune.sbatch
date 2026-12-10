#!/bin/bash
#SBATCH --job-name=mhc-h100-tune
#SBATCH --partition=cml-scavenger
#SBATCH --account=cml-scavenger
#SBATCH --qos=cml-scavenger
#SBATCH --gres=gpu:h100-sxm:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=results/final_sweep/h100/logs/tune_%j.out
# Preemptible (scavenger): requeued automatically; tuning simply restarts.
# Submit with scripts/sbatch/submit.sh h100 (from the repo root).
cd "$SLURM_SUBMIT_DIR"
bash scripts/sbatch/run_tune.sh results/final_sweep/h100
