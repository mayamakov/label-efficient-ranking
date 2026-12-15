"""Eligible vs all held-out test patients (Table S14): AUC, NDCG@20 and Precision@20 for fixed sampling (systematic and
semi-random pooled) and the AL rule selected on validation; Simulators 1-10, no noise, 9 replicates.
Output: reports/population_eligible_vs_all.csv"""
import glob, json
import numpy as np, pandas as pd

REP = ["split_seed", "seed"]
def load(p):
    d = pd.concat([pd.read_csv(f) for f in glob.glob(p)], ignore_index=True)
    d = d[d.error.isna()].copy(); d["noise"] = d["noise"].astype(str); return d

fx = load("results/robust_eval/*.csv"); fx = fx[(fx.simulator <= 10) & (fx.noise == "0.0")]
al = load("results/al_test/*.csv"); al = al[(al.simulator <= 10) & (al.noise == "0.0")]
import selection as SEL
al = al[SEL.selected_mask(al)]
rows = []
for mod in ["ranknet", "xgb", "logistic_regression"]:
    for arm, d in (("fixed", fx[(fx.model == mod) & fx.strategy.isin(["systematic", "random"])]),
                   ("al_selected", al[al.model == mod])):
        for b in (400, 1000):
            g = d[d.budget == b].groupby(REP)
            r = dict(model=mod, arm=arm, budget=b, n_rep=g.ngroups)
            for pop in ("elig", "all"):
                for m in ("auc", "ndcg20", "p20"):
                    r[f"{pop}_{m}"] = round(g[f"{pop}_{m}"].mean().mean(), 4)
            rows.append(r)
out = pd.DataFrame(rows); out.to_csv("reports/population_eligible_vs_all.csv", index=False); print(out.to_string())
