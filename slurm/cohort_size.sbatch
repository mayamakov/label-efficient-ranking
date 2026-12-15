#!/bin/bash
#SBATCH --job-name=cohort_size
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

# Cohort-size sensitivity: 2 cohorts of 2,000 patients (rho = 1, generator seeds 11, 12), 50/50 split,
# same configs and AL variants as the reference cohort (no re-tuning), priors off, no noise.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SIMS="1 2 3 4 5 6 7 8 9 10 100 150 200"
for S in 11 12; do
  C=data/cohorts_n2000/n2000_rho1_seed$S.csv
  [ -f $C ] || python rev_cohort.py --rho 1 --seed $S --n 2000 --out $C
  python run_experiment.py --cohort $C --split-seed 42 --seeds 0 1 --strategies systematic random --budgets 100 400 1000 2000 \
      --simulators $SIMS --models ranknet xgb logistic_regression --priors off --noise 0.0 \
      --configs reports/tuned_configs_split42.json --no-risk-only --out results/cohort_size_fixed
  for M in ranknet xgb logistic_regression; do
    STRAT=$(python -c "import json; print(json.load(open(\"reports/al_selected_split42.json\"))[\"$M\"])")
    H=$(echo $STRAT | cut -d_ -f2); MODE=$(echo $STRAT | cut -d_ -f3)
    python rev_al.py --cohort $C --split-seed 42 --seeds 0 --models $M --heuristics $H random --modes $MODE \
        --simulators $SIMS --noise 0.0 --max-budget 1000 --out results/cohort_size_al
  done
done
