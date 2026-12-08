#!/bin/bash
# Run a command on one H200 through SLURM with the mhc conda env, e.g.
#   scripts/gpu.sh python tests/test_layers.py
# Override with SLURM_PARTITION / SLURM_ACCOUNT / SLURM_QOS / GPU_TIME.
set -e
cd "$(dirname "$0")/.."
exec srun --partition="${SLURM_PARTITION:-csd-h200-cml}" --account="${SLURM_ACCOUNT:-csd-sarahwie}" \
    --qos="${SLURM_QOS:-high}" --gres=gpu:1 --cpus-per-task=8 --mem=64G --time="${GPU_TIME:-00:30:00}" \
    bash -c 'source /fs/nexus-scratch/scheng03/miniconda3/etc/profile.d/conda.sh && conda activate mhc \
             && { module load cuda/13.1.1 2>/dev/null || true; }; export PYTHONNOUSERSITE=1; "$@"' _ "$@"
