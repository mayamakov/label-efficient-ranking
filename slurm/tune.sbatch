#!/bin/bash
#SBATCH --job-name=tune
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

# Pre-specified hyper-parameter tuning (rev_models.GRID) on validation patients inside the training half
# (tune seed 1001: 350 tuning-train / 150 validation). Test half untouched. Then pick configs.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python run_experiment.py --seeds 42 --strategies systematic random --budgets 100 400 1000 \
    --models ranknet xgb logistic_regression --priors off on --grid --tune-seed 1001 --no-risk-only \
    --out results/tune
python tune_select.py results/tune/*_val1001.csv --out reports
