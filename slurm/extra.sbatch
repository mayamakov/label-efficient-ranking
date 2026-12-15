#!/bin/bash
#SBATCH --job-name=extra
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out

# Binary vs confidence-weighted labels, linear models on engineered / oracle features, captured utility, and
# exposure-cap sensitivity of active learning. Reference cohort, priors off.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SIMS="1 2 3 4 5 6 7 8 9 10 100 125 150 175 200"
for SPLIT in 42 1 2; do
  python run_experiment.py --split-seed $SPLIT --seeds 0 1 2 --strategies systematic random --budgets 100 400 1000 2000 \
      --simulators $SIMS --models ranknet xgb logistic_regression lr_eng lr_oracle --priors off --conf on off \
      --configs 'reports/tuned_configs_split{split}.json' --no-risk-only --out results/extra
done
for M in ranknet xgb logistic_regression; do
  STRAT=$(python -c "import json; print(json.load(open(\"reports/al_selected_split42.json\"))[\"$M\"])")
  H=$(echo $STRAT | cut -d_ -f2); MODE=$(echo $STRAT | cut -d_ -f3)
  python rev_al.py --split-seed 42 --seeds 0 1 2 --models $M --heuristics $H --modes $MODE --simulators 1 2 3 4 5 6 7 8 9 10 100 150 200 \
      --max-budget 1000 --out results/al_extra
  python rev_al.py --split-seed 42 --seeds 0 1 2 --models $M --heuristics $H --modes $MODE --simulators 1 2 3 4 5 6 7 8 9 10 100 150 200 \
      --max-budget 1000 --cap-round 4 --cap-total 12 --tag _caps4x12 --out results/al_extra
done
