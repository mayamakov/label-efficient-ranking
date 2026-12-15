"""
Pre-specified primary hypothesis tests with Holm correction (pre-specified; Table S15).

Population: reference cohort, Simulators 1-10, priors off, no label noise, test half, 9 replicates
(3 train/test splits x 3 seeds). Unit = replicate (metrics averaged over the 10 simulators, and over the two
fixed samplers where applicable). Paired two-sided t-tests over replicates; Holm adjustment over the 8 tests.
  C1  RankNet - logistic regression (fixed sampling: mean of systematic and random)
  C2  RankNet with the active-learning rule selected on validation in each split - RankNet fixed systematic sampling
  metrics: NDCG@20 and pairwise AUC (eligible patients); budgets 400 and 1,000.
All other comparisons in the paper are secondary/descriptive (95% CIs, no adjustment).

The same contrasts are also written per train/test split (mean over the three seeds of a split), because seeds
within a split share patients and selections: reports/primary_tests_by_split.csv.

Usage: python primary_tests.py  -> reports/primary_tests_holm.csv, reports/primary_tests_by_split.csv
"""
import glob, json
import numpy as np
import pandas as pd
from scipy import stats

REP = ["split_seed", "seed"]


def holm(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    fx = pd.concat([pd.read_csv(f) for f in glob.glob("results/robust_eval/*.csv")])
    al = pd.concat([pd.read_csv(f) for f in glob.glob("results/al_test/*.csv")])
    import selection as SEL
    al = al[SEL.selected_mask(al)]
    for d in (fx, al):
        d["noise"] = d["noise"].astype(str)
    fx = fx[fx.error.isna() & (fx.simulator <= 10) & (fx.noise == "0.0")]
    al = al[al.error.isna() & (al.simulator <= 10) & (al.noise == "0.0")]
    rows, by_split = [], []
    for b in (400, 1000):
        for m in ("elig_ndcg20", "elig_auc"):
            f = fx[fx.budget == b]
            rn = f[f.model == "ranknet"].groupby(REP)[m].mean()
            lr = f[f.model == "logistic_regression"].groupby(REP)[m].mean()
            alr = al[(al.budget == b) & (al.model == "ranknet")].groupby(REP)[m].mean()
            sysr = f[(f.model == "ranknet") & (f.strategy == "systematic")].groupby(REP)[m].mean()
            for name, a, c in (("C1 RankNet - LR", rn, lr), ("C2 RankNet AL - fixed systematic", alr, sysr)):
                v = (a - c).dropna()
                for sp, x in v.groupby(level="split_seed"):
                    by_split.append(dict(contrast=name, metric=m, budget=b, split_seed=sp, n_seeds=len(x),
                                         mean_diff=x.mean(), min_diff=x.min(), max_diff=x.max()))
                t, p = stats.ttest_1samp(v.values, 0.0)
                se = v.std(ddof=1) / np.sqrt(len(v)); tq = stats.t.ppf(0.975, len(v) - 1)
                rows.append(dict(contrast=name, metric=m, budget=b, n_rep=len(v), mean_diff=v.mean(),
                                 ci_lo=v.mean() - tq * se, ci_hi=v.mean() + tq * se, wins=int((v > 0).sum()),
                                 t=t, p_raw=p))
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p_raw.values)
    r = r.round(5)
    r.to_csv("reports/primary_tests_holm.csv", index=False)
    bs = pd.DataFrame(by_split).round(5)
    bs.to_csv("reports/primary_tests_by_split.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.to_string(index=False))
    print(bs.to_string(index=False))


if __name__ == "__main__":
    main()
