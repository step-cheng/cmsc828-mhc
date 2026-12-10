#!/bin/bash
#SBATCH --job-name=mhc-h100-sweep
#SBATCH --partition=cml-scavenger
#SBATCH --account=cml-scavenger
#SBATCH --qos=cml-scavenger
#SBATCH --gres=gpu:h100-sxm:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/final_sweep/h100/logs/sweep_%A_%a.out
# Array task 0..3 = batch / seq / hidden / layers sweep. Preemptible: requeued automatically, and
# bench_layers.py --resume skips rows already written. Submit with scripts/sbatch/submit.sh h100.
cd "$SLURM_SUBMIT_DIR"
bash scripts/sbatch/run_sweep.sh results/final_sweep/h100
