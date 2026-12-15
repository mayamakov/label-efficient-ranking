"""Outreach-capacity sensitivity: Precision@10/20/50 on eligible test patients, Simulators 1-10, no noise,
means and 95% t-CI over the 9 replicates (3 splits x 3 seeds). Fixed: systematic and semi-random pooled,
plus systematic alone (as in Tables 1-2 and S13); AL: the rule selected on validation for each split (selection.py). Output: reports/capacity_precision.csv"""
import glob, json
import numpy as np, pandas as pd
from scipy import stats

REP = ["split_seed", "seed"]
def load(p):
    d = pd.concat([pd.read_csv(f) for f in glob.glob(p)], ignore_index=True)
    d = d[d.error.isna()].copy(); d["noise"] = d["noise"].astype(str); return d
def ci(v):
    v = np.asarray(v, float); m = v.mean(); h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return round(m, 4), round(m - h, 4), round(m + h, 4), len(v)

fx = load("results/robust_eval/*.csv"); fx = fx[(fx.simulator <= 10) & (fx.noise == "0.0")]
al = load("results/al_test/*.csv"); al = al[(al.simulator <= 10) & (al.noise == "0.0")]
import selection as SEL
al = al[SEL.selected_mask(al)]
rows = []
for mod in ["ranknet", "xgb", "logistic_regression"]:
    arms = {"fixed_pooled": fx[(fx.model == mod) & fx.strategy.isin(["systematic", "random"])],
            "fixed_systematic": fx[(fx.model == mod) & (fx.strategy == "systematic")],
            "al_selected": al[al.model == mod]}
    for arm, d in arms.items():
        for b in (400, 1000):
            g = d[d.budget == b].groupby(REP)[["elig_p10", "elig_p20", "elig_p50"]].mean()
            for m in g.columns:
                mu, lo, hi, n = ci(g[m]); rows.append(dict(model=mod, arm=arm, budget=b, metric=m, mean=mu, lo=lo, hi=hi, n_rep=n))
out = pd.DataFrame(rows); out.to_csv("reports/capacity_precision.csv", index=False)
print(out.pivot_table(index=["model", "arm", "budget"], columns="metric", values="mean").round(3).to_string())
