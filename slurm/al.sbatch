#!/bin/bash
#SBATCH --job-name=al
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

# Active learning with the final model configurations (priors off), separately for each train/test split:
# 1) validation: every heuristic x mode x model on the split's own tuning half (seed 1001), budgets to 800
# 2) al_select.py picks one variant per model for that split (never the random control)
#    -> reports/al_selected_split<S>.json, reports/al_validation_summary_split<S>.csv
# 3) test: selected variant + random-AL control, 3 seeds, budgets 100..1000 in rounds of 100
# The job was run twice: before and after the coverage-aware diversity rule was added to rev_al.py (the selections
# of the first run are kept in reports/al_selected_split<S>_before_diversity.json). The secondary analysis with
# Top-of-List in every split uses the Top-of-List test runs of the first run and, for RankNet in split 1:
#   python rev_al.py --split-seed 1 --seeds 0 1 2 --models ranknet --heuristics topk --modes 7030 \
#       --simulators $SIMS --noise 0.0 t0.1 --max-budget 1000 --out results/al_test
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SIMS="1 2 3 4 5 6 7 8 9 10 100 150 200"
for SPLIT in 42 1 2; do
  python rev_al.py --split-seed $SPLIT --tune-seed 1001 --seeds 0 --simulators $SIMS --noise 0.0 t0.1 --max-budget 800 \
      --out results/al_val
  python al_select.py results/al_val/*_split${SPLIT}_val1001.csv --out-json reports/al_selected_split${SPLIT}.json \
      --out-summary reports/al_validation_summary_split${SPLIT}.csv
  for M in ranknet xgb logistic_regression; do
    STRAT=$(python -c "import json; print(json.load(open('reports/al_selected_split${SPLIT}.json'))['$M'])")
    H=$(echo $STRAT | cut -d_ -f2); MODE=$(echo $STRAT | cut -d_ -f3)
    python rev_al.py --split-seed $SPLIT --seeds 0 1 2 --models $M --heuristics $H random --modes $MODE \
        --simulators $SIMS --noise 0.0 t0.1 --max-budget 1000 --out results/al_test
  done
done
