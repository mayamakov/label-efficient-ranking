#!/bin/bash
#SBATCH --job-name=priors
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Secondary analysis (Table S16): training sets augmented with the 2,500 rule-derived prior pairs.
# Arm 1 uses the configurations selected without prior pairs for each split (--config-block off), so that only the
# training data differ from the primary analysis (results/robust_eval: same splits, seeds, samplers and budgets).
# Arm 2 uses the configurations selected with prior pairs in the first tuning round (--config-block on); these
# exist for split 42 only, so this arm is evaluated on split 42 (3 seeds).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for SPLIT in 42 1 2; do
  python run_experiment.py --split-seed $SPLIT --seeds 0 1 2 --strategies systematic random --budgets 100 400 1000 \
      --simulators 1 2 3 4 5 6 7 8 9 10 --models ranknet xgb logistic_regression --priors on --noise 0.0 \
      --configs 'reports/tuned_configs_split{split}.json' --config-block off --no-risk-only --out results/priors_on
done
python run_experiment.py --split-seed 42 --seeds 0 1 2 --strategies systematic random --budgets 100 400 1000 \
    --simulators 1 2 3 4 5 6 7 8 9 10 --models ranknet xgb logistic_regression --priors on --noise 0.0 \
    --configs reports/tuned_configs_split42.json --config-block on --no-risk-only --out results/priors_on_tunedon
