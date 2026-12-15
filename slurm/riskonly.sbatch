#!/bin/bash
#SBATCH --job-name=riskonly
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Risk-only reference ranking (patients ordered by the risk proxy) on the test half of each split, Simulators 1-10.
# It does not depend on pair sampling or on a model; one small logistic-regression run is included only because
# run_experiment.py evaluates the risk-only ranking alongside the trained models. Used by make_figures.py (Fig. 2).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for SPLIT in 42 1 2; do
  python run_experiment.py --split-seed $SPLIT --seeds 0 --strategies random --budgets 100 \
      --simulators 1 2 3 4 5 6 7 8 9 10 --models logistic_regression --priors off \
      --configs 'reports/tuned_configs_split{split}.json' --out results/riskonly
done
