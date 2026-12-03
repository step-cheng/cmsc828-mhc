#!/bin/bash

# we need access to the cuda module to run the kernels

module load cuda/13.1.1
conda activate mhc
export PYTHONNOUSERSITE=1