#!/bin/bash
#SBATCH --job-name=primary_tests
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
# Pre-specified primary tests (Holm) and the same contrasts per train/test split.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
python primary_tests.py
