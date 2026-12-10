#!/bin/bash
#SBATCH --job-name=mhc-h200-tests
#SBATCH --partition=csd-h200-cml
#SBATCH --account=csd-sarahwie
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=results/final_sweep/h200/logs/tests_%j.out
# Submit with scripts/sbatch/submit.sh h200 (from the repo root).
cd "$SLURM_SUBMIT_DIR"
bash scripts/sbatch/run_tests.sh results/final_sweep/h200
