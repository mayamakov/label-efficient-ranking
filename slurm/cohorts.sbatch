#!/bin/bash
#SBATCH --job-name=cohorts
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

# Replication on 8 generated cohorts (rev_cohort.py; rho = age-risk coupling: 1 x4, 0.5 x2, 0 x2).
# Configs and AL variants fixed from the reference cohort (no re-tuning). Priors off.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SIMS="1 2 3 4 5 6 7 8 9 10 100 150 200"
for C in data/cohorts/*.csv; do
  python run_experiment.py --cohort $C --split-seed 42 --seeds 0 1 --strategies systematic random --budgets 100 400 1000 \
      --simulators $SIMS --models ranknet xgb logistic_regression --priors off --noise 0.0 t0.1 \
      --configs reports/tuned_configs_split42.json --no-risk-only --out results/cohorts_fixed
  for M in ranknet xgb logistic_regression; do
    STRAT=$(python -c "import json; print(json.load(open(\"reports/al_selected_split42.json\"))[\"$M\"])")
    H=$(echo $STRAT | cut -d_ -f2); MODE=$(echo $STRAT | cut -d_ -f3)
    python rev_al.py --cohort $C --split-seed 42 --seeds 0 --models $M --heuristics $H random --modes $MODE \
        --simulators $SIMS --noise 0.0 --max-budget 1000 --out results/cohorts_al
  done
done
