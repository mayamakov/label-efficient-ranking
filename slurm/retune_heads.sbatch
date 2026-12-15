#!/bin/bash
#SBATCH --job-name=retune_heads
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

# Re-tuning after adding RankNet head variants (rev_models.GRID): resumes results/tune (only new configs run),
# re-selects configs, then evaluates the selected configs on the test half (seed 42, smoke grid).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python run_experiment.py --seeds 42 --strategies systematic random --budgets 100 400 1000 \
    --models ranknet xgb logistic_regression --priors off on --grid --tune-seed 1001 --no-risk-only \
    --out results/tune
python tune_select.py results/tune/*_val1001.csv --out reports
python run_experiment.py --seeds 42 --strategies systematic random --budgets 100 400 1000 \
    --models ranknet xgb logistic_regression --priors off on --configs reports/tuned_configs.json \
    --out results/smoke_tuned_v2
