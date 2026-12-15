"""
Active learning vs fixed sampling, paired by replicate (split seed x seed), simulator, noise, model and budget.

Inputs: AL test trajectories (results/al_test, rev_al.py) and fixed-sampling test runs with the same configs
(results/robust_eval, run_experiment.py --configs 'reports/tuned_configs_split{split}.json').
Contrasts per model, budget in {400, 1000} (100 = shared systematic warm start):
  AL(selected) - fixed systematic   AL(selected) - fixed random   AL(selected) - AL(random control)
Unit = replicate: metrics are first averaged over simulators within a family (tree 1-5, formula 6-10,
complexity 100/150/200; 'all' = 13 simulators), then t 95% CI over the 9 replicates; wins = replicates > 0.
Also writes the AL learning curves (mean over replicates and simulators, budgets 100..1000).

Usage: python al_compare.py --al results/al_test/*.csv --fixed results/robust_eval/*.csv
"""
import argparse, json
import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["elig_ndcg20", "elig_p20", "elig_map20", "elig_auc", "elig_accuracy", "elig_tau", "legacy_rbo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--al", nargs="+", required=True)
    ap.add_argument("--fixed", nargs="+", required=True)
    ap.add_argument("--out", default="reports/al_vs_fixed.csv")
    ap.add_argument("--curves", default="reports/al_learning_curves.csv")
    a = ap.parse_args()
    import selection as SEL
    al = pd.concat([pd.read_csv(f) for f in a.al], ignore_index=True)
    fx = pd.concat([pd.read_csv(f) for f in a.fixed], ignore_index=True)
    d = pd.concat([al, fx], ignore_index=True)
    d = d[d.error.isna() & (d.model != "risk_only")].copy()
    d["noise"] = d.noise.astype(str).replace({"0": "0.0"})
    d = d[d.noise.isin(set(al.noise.astype(str)))]
    d = d[d.simulator.isin(set(al.simulator))]
    d["family"] = np.select([d.simulator <= 5, d.simulator <= 10], ["tree", "formula"], "complexity")
    d["cohort_type"] = d["cohort"].astype(str).str.extract(r"(rho[0-9.]+)", expand=False).fillna("reference")
    d["arm"] = d.strategy
    d.loc[SEL.selected_mask(d), "arm"] = "AL_selected"
    d.loc[d.strategy == "al_random_pure", "arm"] = "AL_random"
    d.loc[d.strategy == "systematic", "arm"] = "fixed_systematic"
    d.loc[d.strategy == "random", "arm"] = "fixed_random"
    d = d[d.arm.isin(["AL_selected", "AL_random", "fixed_systematic", "fixed_random"])]

    curves = d[d.arm.str.startswith("AL")].groupby(["model", "arm", "noise", "family", "budget"])[METRICS].mean()
    curves.round(4).to_csv(a.curves)

    rows = []
    rep = ["cohort", "split_seed", "seed"]
    for fam in ["all", "tree", "formula", "complexity"]:
        x = d if fam == "all" else d[d.family == fam]
        per = x.groupby(["model", "noise", "budget", "arm"] + rep)[METRICS].mean().reset_index()
        for (m, nz, b), g in per.groupby(["model", "noise", "budget"]):
            if b not in (400, 1000):
                continue
            for met in METRICS:
                w = g.pivot_table(index=rep, columns="arm", values=met)
                for other in ["fixed_systematic", "fixed_random", "AL_random"]:
                    if "AL_selected" not in w or other not in w:
                        continue
                    v = (w["AL_selected"] - w[other]).dropna().values
                    if len(v) < 2:
                        continue
                    se = v.std(ddof=1) / np.sqrt(len(v)); tq = stats.t.ppf(0.975, len(v) - 1)
                    rows.append(dict(family=fam, model=m, strategy="selected per split", noise=nz, budget=b, metric=met,
                                     contrast=f"AL_selected-{other}", mean=v.mean(), t_lo=v.mean() - tq * se,
                                     t_hi=v.mean() + tq * se, wins=int((v > 0).sum()), n_rep=len(v),
                                     al_mean=w["AL_selected"].mean(), other_mean=w[other].mean()))
    r = pd.DataFrame(rows).round(4)
    r.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    show = r[(r.family == "all") & r.metric.isin(["elig_ndcg20", "elig_p20", "elig_auc", "elig_tau"])]
    show = show.assign(cell=show["mean"].map("{:+.3f}".format) + " (" + show.wins.astype(str) + ")")
    print(show.pivot_table(index=["model", "noise", "contrast"], columns=["metric", "budget"], values="cell",
                           aggfunc="first").to_string())


if __name__ == "__main__":
    main()
