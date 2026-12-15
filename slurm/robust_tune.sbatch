#!/bin/bash
#SBATCH --job-name=robust_tune
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out

# Final tuning (pre-specified), separately for each train/test split: one configuration per model x budget, chosen on
# 150 validation patients inside that split's own training half (350 tuning patients; --tune-seed 1001), by the mean
# of pairwise Accuracy and NDCG@20 averaged equally over six conditions = {rule-based 1-5, utility-based 6-10,
# controlled complexity 100/150/200} x {no noise, margin-dependent noise t0.1}; priors off. The test half of a split
# is never used for selection. Then the test evaluation (3 splits x 3 seeds).
#  - Split 42: a first round over the full grid (tune.sbatch, retune_heads.sbatch) selected the RankNet head without
#    layer normalization for every budget; this final round is restricted to that head (+ the submitted config).
#  - Splits 1 and 2: one round over the full grid (all three RankNet heads).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SIMS="1 2 3 4 5 6 7 8 9 10 100 150 200"
python run_experiment.py --split-seed 42 --seeds 42 --strategies systematic random --budgets 100 400 1000 \
    --simulators $SIMS --models ranknet xgb logistic_regression --priors off --noise 0.0 t0.1 \
    --grid --grid-match '^(submitted|lr_|xgb_)|headnoln' --tune-seed 1001 --no-risk-only --out results/tune_robust
python tune_select.py results/tune_robust/*_split42_val1001.csv --out reports --json-name tuned_configs_split42.json \
    --summary-name tuning_summary_split42.csv --keep-from reports/tuned_configs.json
for SPLIT in 1 2; do
  python run_experiment.py --split-seed $SPLIT --seeds 42 --strategies systematic random --budgets 100 400 1000 \
      --simulators $SIMS --models ranknet xgb logistic_regression --priors off --noise 0.0 t0.1 \
      --grid --tune-seed 1001 --no-risk-only --out results/tune_robust
  python tune_select.py results/tune_robust/*_split${SPLIT}_val1001.csv --out reports \
      --json-name tuned_configs_split${SPLIT}.json --summary-name tuning_summary_split${SPLIT}.csv
done
for SPLIT in 42 1 2; do
  python run_experiment.py --split-seed $SPLIT --seeds 0 1 2 --strategies systematic random --budgets 100 400 1000 2000 \
      --simulators 1 2 3 4 5 6 7 8 9 10 100 125 150 175 200 --models ranknet xgb logistic_regression --priors off \
      --noise 0.0 0.1 t0.1 --configs 'reports/tuned_configs_split{split}.json' --no-risk-only --out results/robust_eval
done
python analyze_models.py results/robust_eval/*.csv --extra noise --out reports/model_comparison_robust.csv > logs/robust_analysis.txt
python analyze_models.py results/robust_eval/*.csv --extra simulator noise --out reports/model_comparison_robust_by_sim.csv > /dev/null
