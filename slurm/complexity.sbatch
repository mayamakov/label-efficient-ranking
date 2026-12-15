#!/bin/bash
#SBATCH --job-name=complexity
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out

# Controlled-complexity family (rev_complex.py, w = 0..1) x label noise (none, uniform 0.1/0.2,
# confidence-dependent Thurstone t0.1/t0.2) x budgets 100-2000; priors off; tuned configs; 3 splits x 3 seeds.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate maya_env
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for SPLIT in 42 1 2; do
  python run_experiment.py --split-seed $SPLIT --seeds 0 1 2 --strategies systematic random --budgets 100 400 1000 2000 \
      --simulators 100 125 150 175 200 --models ranknet xgb logistic_regression --priors off \
      --noise 0.0 0.1 0.2 t0.1 t0.2 --configs 'reports/tuned_configs_split{split}.json' --no-risk-only --out results/complexity
done
python analyze_models.py results/complexity/*.csv --extra simulator noise --out reports/model_comparison_complexity.csv > logs/complexity_analysis.txt
