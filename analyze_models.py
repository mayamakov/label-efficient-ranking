"""
Paired model comparison across replicates (split seed x model/sampling seed).

Unit of analysis = one replicate: each metric is first averaged over the 10 simulators (and, unless
--by-strategy, over the sampling strategies), so simulator counterparts (6-10 vs 1-5) are never treated as
independent. For every (priors, budget, metric) and model pair A-B we report the mean paired difference
over replicates, a t 95% CI, a percentile bootstrap 95% CI over replicates, and how many replicates A wins.
Also reported separately for tree (1-5) and formula (6-10) simulator families.

Usage: python analyze_models.py results/seeds/*.csv --out reports/model_comparison_seeds.csv
"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["elig_accuracy", "elig_auc", "elig_ndcg20", "elig_map20", "elig_p20", "elig_tau",
           "legacy_ndcg100", "legacy_map_multi", "legacy_rbo"]
CONTRASTS = [("ranknet", "logistic_regression"), ("ranknet", "xgb"), ("xgb", "logistic_regression")]


def summarize(d, group_extra=()):
    rep = ["cohort", "split_seed", "seed"]
    keys = ["priors", "budget", *group_extra]
    per = d.groupby(keys + rep + ["model"])[METRICS].mean().reset_index()
    rows = []
    rng = np.random.default_rng(0)
    for k, g in per.groupby(keys):
        models = sorted(g.model.unique())
        for m in METRICS:
            w = g.pivot_table(index=rep, columns="model", values=m)
            for mod in models:
                rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), metric=m, contrast=mod,
                                 mean=w[mod].mean(), n_rep=w[mod].notna().sum()))
            for a, b in CONTRASTS:
                if a not in w or b not in w:
                    continue
                x = (w[a] - w[b]).dropna().values
                n = len(x)
                if n < 2:
                    continue
                se = x.std(ddof=1) / np.sqrt(n)
                tq = stats.t.ppf(0.975, n - 1)
                bs = rng.choice(x, size=(5000, n), replace=True).mean(1)
                rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), metric=m, contrast=f"{a}-{b}",
                                 mean=x.mean(), t_lo=x.mean() - tq * se, t_hi=x.mean() + tq * se,
                                 boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5),
                                 a_wins=int((x > 0).sum()), n_rep=n))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default="reports/model_comparison_seeds.csv")
    ap.add_argument("--extra", nargs="*", default=[], help="extra grouping columns, e.g. noise")
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(f) for f in a.csv], ignore_index=True)
    d = d[(d.model != "risk_only") & d.error.isna()]
    d["family"] = np.select([d.simulator <= 5, d.simulator <= 10], ["tree", "formula"], "complexity")
    d["cohort_type"] = d["cohort"].astype(str).str.extract(r"(rho[0-9.]+)", expand=False).fillna("reference")
    d["noise"] = d["noise"].astype(str)
    out = pd.concat([summarize(d, tuple(a.extra)).assign(family="all"), summarize(d, (*a.extra, "family"))], ignore_index=True)
    out = out.round(4)
    out.to_csv(a.out, index=False)
    show = out[(out.family == "all") & out.contrast.str.startswith("ranknet-") &
               out.metric.isin(["elig_auc", "elig_ndcg20", "elig_p20", "elig_tau"])]
    pd.set_option("display.width", 250)
    print(show[["priors", "budget", *a.extra, "metric", "contrast", "mean", "t_lo", "t_hi", "a_wins", "n_rep"]].to_string(index=False))
    means = out[(out.family == "all") & ~out.contrast.str.contains("-") & out.metric.isin(["elig_auc", "elig_ndcg20"])]
    print(means.pivot_table(index=["priors", "budget", *a.extra, "metric"], columns="contrast", values="mean").round(3).to_string())


if __name__ == "__main__":
    main()
