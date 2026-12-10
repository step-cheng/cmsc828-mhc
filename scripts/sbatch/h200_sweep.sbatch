#!/bin/bash
#SBATCH --job-name=mhc-h200-sweep
#SBATCH --partition=csd-h200-cml
#SBATCH --account=csd-sarahwie
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=results/final_sweep/h200/logs/sweep_%A_%a.out
# Array task 0..3 = batch / seq / hidden / layers sweep. Submit with scripts/sbatch/submit.sh h200.
cd "$SLURM_SUBMIT_DIR"
bash scripts/sbatch/run_sweep.sh results/final_sweep/h200
