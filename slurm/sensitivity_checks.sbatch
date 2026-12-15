#!/bin/bash
#SBATCH --job-name=sens_checks
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

# 1) Primary contrasts with independent cohorts as units (cohort_tests.py; uses stored results only).
# 2) Reference-ranking sensitivity: the primary fixed-sampling and active-learning test runs are repeated with
#    --ref-eligible, which adds ranking metrics against Copeland scores computed among eligible patients only.
# 3) Binary versus confidence-weighted labels under margin-dependent noise (t0.1), same design as extra.sbatch.
# Reference cohort, priors off, configurations and active-learning rules as selected per split.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python cohort_tests.py > logs/cohort_tests.txt
SIMS="1 2 3 4 5 6 7 8 9 10"
for SPLIT in 42 1 2; do
  python run_experiment.py --split-seed $SPLIT --seeds 0 1 2 --strategies systematic random --budgets 100 400 1000 2000 \
      --simulators $SIMS --models ranknet xgb logistic_regression --priors off --noise 0.0 \
      --configs 'reports/tuned_configs_split{split}.json' --no-risk-only --ref-eligible --out results/ref_elig_fixed
  for M in ranknet xgb logistic_regression; do
    STRAT=$(python -c "import json; print(json.load(open('reports/al_selected_split${SPLIT}.json'))['$M'])")
    H=$(echo $STRAT | cut -d_ -f2); MODE=$(echo $STRAT | cut -d_ -f3)
    python rev_al.py --split-seed $SPLIT --seeds 0 1 2 --models $M --heuristics $H --modes $MODE \
        --simulators $SIMS --noise 0.0 --max-budget 1000 --ref-eligible --out results/ref_elig_al
  done
  python run_experiment.py --split-seed $SPLIT --seeds 0 1 2 --strategies systematic random --budgets 100 400 1000 2000 \
      --simulators $SIMS --models ranknet xgb logistic_regression --priors off --conf on off --noise t0.1 \
      --configs 'reports/tuned_configs_split{split}.json' --no-risk-only --out results/extra_noise
done
python sensitivity_checks.py > logs/sensitivity_checks.txt
echo "[all done]"
