#!/bin/bash
#SBATCH --job-name=mhc-h100-tests
#SBATCH --partition=cml-scavenger
#SBATCH --account=cml-scavenger
#SBATCH --qos=cml-scavenger
#SBATCH --gres=gpu:h100-sxm:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --requeue
#SBATCH --output=results/final_sweep/h100/logs/tests_%j.out
# Correctness check, run after the sweep; its result does not gate anything.
# Submit with scripts/sbatch/submit.sh h100 (from the repo root).
cd "$SLURM_SUBMIT_DIR"
bash scripts/sbatch/run_tests.sh results/final_sweep/h100
