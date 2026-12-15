# Label-efficient patient prioritization from pairwise preferences

Code and data for the article *“Label-Efficient Patient Prioritization from Pairwise Preferences: A Simulation-Based
Evaluation of Learning-to-Rank and Active-Learning Strategies”* (Computer Methods and Programs in Biomedicine Update).

The study is a controlled simulation. A synthetic cohort of 1,000 adults (age, a 10-year cardiovascular-risk proxy and
binary care-gap indicators) is labeled by clinician-inspired preference simulators that compare two patients and return
the preferred one with a confidence of 1–5. Learning-to-rank models (RankNet, XGBoost with a pairwise objective, and a
Bradley–Terry/logistic model) are trained on a limited number of labeled pairs, chosen by fixed sampling or by active
learning, and evaluated against the complete reference ranking that each simulator induces on held-out patients.

No real patient data and no labels from real clinicians are used. The three LLM raters of the robustness analysis
(Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5) labeled pairs of synthetic patients; their answers are included.

## Contents

| Path | What it is |
|---|---|
| `synthetic_data (7).xlsx` | The synthetic cohort (1,000 patients). The file name is kept because it appears in result file names. |
| `rec_lists.xlsx` | Recommendation taxonomy (codes, names, clinical groups). |
| `data/cohorts/`, `data/cohorts_n2000/` | Ten additional cohorts generated with `rev_cohort.py` (eight of 1,000 and two of 2,000 patients). |
| `data/claude_labels/` | Pairs labeled by the LLM raters and their answers (see *LLM raters* below). |
| `doctor_heuristics.py` | Preference simulators 1–10 (1–5 rule-based, 6–10 utility-based) and their patient-level utilities. |
| `code2flow.py`, `flow_labels.py` | Draw the flowcharts of Simulators 1–5 in Supplementary Material 1: the structure is read from `doctor_heuristics.py`, the plain-language wording of each rule from `flow_labels.py` (requires Graphviz). |
| `rev_complex.py` | Controlled-complexity simulators (policy non-linearity w = 0–1; simulator ids 100–200). |
| `rev_data.py` | Cohort loading, train/test split, labels of all pairs, reference rankings, rule-derived prior pairs. |
| `rev_cohort.py` | Generator of the additional cohorts (Gaussian copula on age and risk). |
| `pairs_selection.py`, `pairs_choosing_methods.py` | The seven fixed pair samplers. |
| `ranknet.py`, `xgb.py`, `logistic_regression.py`, `rev_models.py` | Models, search grids and training. |
| `rev_metrics.py`, `metrics.py` | Evaluation metrics (pairwise Accuracy and AUC, NDCG@20, MAP@20, Precision@k, Kendall’s τ, RBO). |
| `run_experiment.py` | Fixed-sampling experiments: tuning on validation patients and test-set evaluation. |
| `rev_al.py` | Active-learning experiments (Top-of-List Margin Refinement, margin sampling, query-by-committee, coverage-aware diversity, random control). |
| `tune_select.py`, `al_select.py` | Selection of model configurations and of the active-learning rule on validation data. |
| `analyze_models.py`, `al_compare.py`, `primary_tests.py`, `extra_stats.py`, `capacity_summary.py`, `population_summary.py`, `paper_numbers.py` | Analyses that produce the tables and numbers of the article (see the map below). |
| `llm_labelling/label_claude.py`, `claude_labels_eval.py`, `claude_agreement.py` | LLM labeling and its evaluation. |
| `make_figures.py` | Figures 2–5 and Figure S1. |
| `make_fig1.py` | Figure 1 (study workflow). |
| `tests/check_simulators.py` | Order-consistency and transitivity checks of the simulators. |
| `slurm/` | The batch jobs that produced every result, with the exact command lines. |
| `reports/` | Aggregated results (CSV/JSON) as used in the article. |
| `figures/` | The figures of the article. |
| `config.py` | Shared settings (batch size and file names used by the original-submission code). |
| `legacy/` | Code of the original submission, kept for reference (see below). It is not used by the revised analyses. |

## Installation

Python 3.13 and the packages in `requirements.txt`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The experiments were run on a SLURM cluster with 32–64 CPU cores per job; `run_experiment.py` and `rev_al.py`
parallelize over CPU cores (`--jobs`, default: all available). Each job file in `slurm/` activates a conda environment
named `maya_env`; replace the two `conda` lines with your own environment. All commands are run from the repository root.
The experiment scripts share data with their worker processes through the `fork` start method of `multiprocessing`,
so they run on Linux (not on Windows, and on macOS only with the start method set to `fork`).

## Quick check

```bash
python tests/check_simulators.py      # all simulators: 0 order violations on all 499,500 pairs, cyclic-triad rates
python run_experiment.py --split-seed 42 --seeds 0 --strategies systematic --budgets 100 400 --simulators 1 6 \
    --models logistic_regression --priors off --configs reports/tuned_configs_split42.json --out results/quick
```

Note: the default `--configs submitted` of `run_experiment.py` reproduces the model configurations of the original
submission. All analyses of the revised article use the configurations selected in each split, `--configs 'reports/tuned_configs_split{split}.json'`
(the placeholder is replaced by the split seed), as in the job files.

## How each result of the article is produced

Results are written to `results/` (not included; about 2 GB) and summarized into `reports/`. The order below is the
order in which the jobs depend on each other. The scripts that compute the tests, tables and figures (steps 8, 9, 9b,
15, 17 and 18) read the per-run files in `results/`, so they can be run only after the experiments have been run; the
summaries they produced for the article are in `reports/` and `figures/`.

| Step | Job / command | Output | Used in the article |
|---|---|---|---|
| 1. Simulator checks | `slurm/check_simulators.sbatch`; cyclic triads counted directly by `python tests/check_triads.py` | `results/simulator_consistency.csv` (stored as `reports/simulator_consistency_v2.csv`), `reports/simulator_triads.csv` | Table S4 |
| 2. Additional cohorts | `python rev_cohort.py` (commands in `slurm/cohorts.sbatch`, `slurm/cohort_size.sbatch`) | `data/cohorts*/` | Methods 2.3, Table S3 |
| 3. Tuning, round 1 (all 96 RankNet configurations) | `slurm/tune.sbatch`, then `slurm/retune_heads.sbatch` | `reports/tuned_configs.json`, `reports/tuning_summary.csv` | Methods 2.7, Supplementary S4.5 |
| 4. Tuning within each split, and main test evaluation | `slurm/robust_tune.sbatch` | `reports/tuned_configs_split{42,1,2}.json`, `results/robust_eval/`, `reports/model_comparison_robust*.csv` | Tables S7 and S18; Results 3.1–3.2; Fig. 3 |
| 5. All seven fixed samplers | `slurm/fixed_all.sbatch` | `results/fixed_all/` | Fig. 2, Table S12 |
| 6. Risk-only baseline | `slurm/riskonly.sbatch` | `results/riskonly/` | Fig. 2, Results 3.1 |
| 7. Active learning (rule selected within each split) | `slurm/al.sbatch` | `reports/al_selected_split{42,1,2}.json`, `reports/al_validation_summary_split{42,1,2}.csv`, `results/al_test/` (`reports/al_selected_split{42,1,2}_before_diversity.json`: the selections before the coverage-aware diversity rule was added) | Table S8; Results 3.3 |
| 8. Active learning vs fixed sampling | `python al_compare.py --al results/al_test/*.csv --fixed results/robust_eval/*.csv` | `reports/al_vs_fixed.csv`, `reports/al_learning_curves.csv` | Results 3.3, Fig. 4 |
| 9. Primary tests | `python primary_tests.py` | `reports/primary_tests_holm.csv`, `reports/primary_tests_by_split.csv` | Table S15 |
| 9b. Primary contrasts with the additional cohorts as units | `python cohort_tests.py` (after step 13) | `reports/primary_tests_cohorts.csv`, `reports/primary_tests_cohorts_values.csv` | Methods 2.7, Results 3.1 and 3.3, Table S19 |
| 9c. Reference ranking among eligible patients only; binary labels under margin-dependent noise | `slurm/sensitivity_checks.sbatch`, `slurm/conf_noise_complexity.sbatch` (`run_experiment.py` and `rev_al.py` with `--ref-eligible`; `sensitivity_checks.py`) | `reports/reference_agreement.csv`, `reports/reference_sensitivity.csv`, `reports/conf_ablation_margin_noise.csv`, `reports/conf_ablation_margin_noise_complexity.csv` | Methods 2.6, Results 3.2, Section S2.5, Table S20 |
| 10. Label noise at 10% and 20% | `slurm/complexity.sbatch` | `reports/model_comparison_complexity.csv` | Results 3.2 |
| 11. Confidence ablation, engineered and oracle linear models, captured utility, exposure caps | `slurm/extra.sbatch` | `results/extra/`, `results/al_extra/` | Results 3.2–3.3, Table S11 |
| 12. Rule-derived prior pairs | `slurm/priors.sbatch` | `results/priors_on/`, `results/priors_on_tunedon/` | Table S16 |
| 13. Replication across cohorts | `slurm/cohorts.sbatch`, `slurm/cohort_size.sbatch` | `results/cohorts_*`, `results/cohort_size_*` | Results 3.5, Table S17 |
| 14. Descriptive statistics | `python extra_stats.py` | `reports/simulator_counterpart_agreement.csv`, `reports/comparison_graph_stats.csv` | Tables S5, S10 |
| 15. Outreach capacity, eligible vs all patients | `python capacity_summary.py`, `python population_summary.py` | `reports/capacity_precision.csv`, `reports/population_eligible_vs_all.csv` | Tables S13, S14 |
| 16. LLM raters | see below | `reports/claude_labels_*.csv` | Results 3.4, Fig. 5, Supplementary Material 1 (Sections S2.4 and S9) |
| 16b. XGBoost regularization (sensitivity) | `python xgb_regularization_check.py` | `reports/xgb_regularization_llm.csv`, `reports/xgb_regularization_simulators.csv` | Results 3.4, Supplementary Material 1 (Section S4.2) |
| 17. Tables and numbers | `python paper_numbers.py` | `reports/paper_numbers.json` | Tables 1–2, S11, S16, S17 and the numbers quoted in the text |
| 18. Figures | `python make_figures.py --out figures` | `figures/` | Figs. 2–5, Fig. S1 |
| 19. Workflow figure | `python make_fig1.py figures` | `figures/fig1.png`, `figures/fig1.pdf` | Fig. 1 |

### Design in brief

* **Replicates.** Three train/test splits (seeds 42, 1, 2; 500 + 500 patients) × three seeds (0, 1, 2) for pair
  sampling and model initialization. Metrics are first averaged over simulators within a replicate.
* **Selection on validation data only, within each split.** The training half of each split is divided into 350
  tuning and 150 validation patients (`--tune-seed 1001`). Model configurations and the active-learning rule are
  selected there, separately for each split (`selection.py`); the test half of a split is never used for selection.
  The additional cohorts use the selections of split 42.
* **Evaluation population.** Held-out patients with at least one active recommendation (primary); all held-out patients
  (secondary, columns `all_*`).
* **Prior pairs.** The original submission appended 2,500 rule-derived pairs to every training set. They are excluded
  from all primary analyses (`--priors off`) and evaluated separately (step 12).

## LLM raters

`data/claude_labels/pairs.json` holds the 1,500 training pairs and the 200 held-out pairs. The training pairs are those
drawn by the semi-random sampler on the training half of split 42 (`run_experiment.select_pairs("random", 1500, 42)`);
the held-out pairs, all within the test half of split 42, are the evaluation set of a companion study on the same
cohort; `cohort.json` holds the patient descriptions given to the raters. `llm_labelling/label_claude.py` sends the pairs
in batches of 25 to each model through the Claude Code command-line interface (prompt in Supplementary Material 1,
Section S9.1.2; default sampling settings) and writes one JSON line per batch. The answers used in the article are in
`data/claude_labels/<model>/` (`train`, three passes `test_r1`–`test_r3`, and `test_rev` with the order of the two
patients reversed). Re-running the labeling requires the Claude Code CLI (`CLAUDE_CLI` environment variable or `claude`
on the `PATH`); the answers will differ slightly because sampling cannot be fixed.

```bash
python claude_labels_eval.py   # model accuracy on the LLM labels, repeatability, order consistency
python claude_agreement.py     # agreement between raters
python claude_calibration.py   # repeatability and order consistency by stated confidence
```

## Original submission

`legacy/` contains the code of the original submission (notebooks and drivers for fixed sampling and active learning,
including the Optuna tuning). The revised analyses do not use
this code; the differences (revised simulators, metric definitions, model selection on validation data, removal of
the rule-derived prior pairs from the primary analyses) are described in the article and its supplements.

## License

The source code is released under the MIT License (`LICENSE`). The synthetic cohorts, the recommendation taxonomy,
the LLM raters' answers, the aggregated results in `reports/` and the figures are released under the Creative Commons
Attribution 4.0 International license (`LICENSE-DATA`). If you use them, please cite the article.

## Citation

Makov Assif M, Dagan M, Cohen S, McDermott M, Zemel R, Dagan N. Label-efficient patient prioritization from pairwise
preferences: a simulation-based evaluation of learning-to-rank and active-learning strategies. *Computer Methods and
Programs in Biomedicine Update*, article 100291. https://doi.org/10.1016/j.cmpbup.2026.100291
