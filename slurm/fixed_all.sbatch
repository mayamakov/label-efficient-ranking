#!/bin/bash
#SBATCH --job-name=fixed_all
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
# Fig 2 / Table S12: the five fixed samplers other than systematic and semi-random, evaluated with the final
# models (kmeans, outlier, conflict, hamming, graph_chain). Same design as robust_eval (configurations selected per split,
# 3 splits x 3 seeds, priors off), Simulators 1-10, no noise. systematic/random come from results/robust_eval.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for SPLIT in 42 1 2; do
  python run_experiment.py --split-seed $SPLIT --seeds 0 1 2 --strategies kmeans outlier conflict hamming graph_chain \
      --budgets 100 400 1000 2000 --simulators 1 2 3 4 5 6 7 8 9 10 --models ranknet xgb logistic_regression \
      --priors off --noise 0.0 --configs 'reports/tuned_configs_split{split}.json' --no-risk-only --out results/fixed_all
done
