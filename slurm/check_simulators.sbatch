#!/bin/bash
#SBATCH --job-name=sim_check
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

# Run from the repo root:  sbatch slurm/check_simulators.sbatch
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
python tests/check_simulators.py
