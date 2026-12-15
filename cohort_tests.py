"""
The two primary contrasts with independent cohorts as the unit of analysis.

The nine replicates of the reference cohort (3 train/test splits x 3 seeds) share one cohort. Here each additional
cohort (rev_cohort.py; eight cohorts of 1,000 patients and two of 2,000) contributes one value per contrast:
the mean over Simulators 1-10 and over the seeds that were run on it. Model configurations and the active-learning
rule are those selected in split 42 of the reference cohort, so nothing was selected on these cohorts.
  C1  RankNet - logistic regression (fixed sampling: mean of systematic and random)
  C2  RankNet with the selected active-learning rule - RankNet with fixed systematic sampling (seeds in common)
  metrics: NDCG@20 and pairwise AUC (eligible patients); budgets 400 and 1,000.
Paired two-sided t-test and exact Wilcoxon signed-rank test over cohorts; Holm adjustment over the 8 tests.
Pairwise Accuracy (concordance, which does not depend on score margins) is added as a secondary, unadjusted
quantity.

Usage: python cohort_tests.py  -> reports/primary_tests_cohorts.csv, reports/primary_tests_cohorts_values.csv
"""
import glob, json
import numpy as np
import pandas as pd
from scipy import stats

from primary_tests import holm


def load(*patterns):
    d = pd.concat([pd.read_csv(f) for p in patterns for f in glob.glob(p)], ignore_index=True)
    d = d[d.error.isna() & (d.simulator <= 10)].copy()
    d["noise"] = d["noise"].astype(str)
    d = d[d.noise == "0.0"]
    for c, v in (("priors", "off"), ("conf", "on")):
        if c in d:
            d = d[d[c] == v]
    return d


def main():
    fx = load("results/cohorts_fixed/*.csv", "results/cohort_size_fixed/*.csv")
    al = load("results/cohorts_al/*.csv", "results/cohort_size_al/*.csv")
    rule = json.load(open("reports/al_selected_split42.json"))["ranknet"]
    al = al[(al.model == "ranknet") & (al.strategy == rule)]
    rows, vals = [], []
    for b in (400, 1000):
        for m in ("elig_ndcg20", "elig_auc", "elig_accuracy"):
            f = fx[fx.budget == b]
            rn = f[f.model == "ranknet"].groupby("cohort")[m].mean()
            lr = f[f.model == "logistic_regression"].groupby("cohort")[m].mean()
            a = al[al.budget == b].groupby(["cohort", "seed"])[m].mean()
            s = f[(f.model == "ranknet") & (f.strategy == "systematic")].groupby(["cohort", "seed"])[m].mean()
            c2 = (a - s).dropna().groupby(level="cohort").mean()
            for name, v in (("C1 RankNet - LR", (rn - lr).dropna()), ("C2 RankNet AL - fixed systematic", c2)):
                for cohort, x in v.items():
                    vals.append(dict(contrast=name, metric=m, budget=b, cohort=cohort, diff=x))
                for label, w in (("all 10 cohorts", v), ("8 cohorts of 1,000", v[~v.index.str.startswith("n2000")])):
                    t, p = stats.ttest_1samp(w.values, 0.0)
                    se = w.std(ddof=1) / np.sqrt(len(w)); tq = stats.t.ppf(0.975, len(w) - 1)
                    rows.append(dict(units=label, family="secondary" if m == "elig_accuracy" else "primary",
                                     contrast=name, metric=m, budget=b, n_cohorts=len(w),
                                     mean_diff=w.mean(), ci_lo=w.mean() - tq * se, ci_hi=w.mean() + tq * se,
                                     min_diff=w.min(), max_diff=w.max(), wins=int((w > 0).sum()), t=t, p_raw=p,
                                     p_wilcoxon=stats.wilcoxon(w.values).pvalue))
    r = pd.DataFrame(rows)
    r["p_holm"] = np.nan
    for label, g in r[r.family == "primary"].groupby("units"):
        r.loc[g.index, "p_holm"] = holm(g.p_raw.values)
        r.loc[g.index, "p_wilcoxon_holm"] = holm(g.p_wilcoxon.values)
    r = r.sort_values(["units", "contrast", "budget", "metric"]).round(5)
    r.to_csv("reports/primary_tests_cohorts.csv", index=False)
    pd.DataFrame(vals).round(5).to_csv("reports/primary_tests_cohorts_values.csv", index=False)
    pd.set_option("display.width", 250)
    print("active-learning rule (RankNet, selected in split 42 of the reference cohort):", rule)
    print(r.to_string(index=False))
    print(pd.DataFrame(vals).pivot_table(index="cohort", columns=["contrast", "budget", "metric"], values="diff").round(4).to_string())


if __name__ == "__main__":
    main()
