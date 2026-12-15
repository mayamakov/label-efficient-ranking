"""
Pick one config per (model, priors, budget) from the validation runs of `run_experiment.py --grid --tune-seed S`.

Pre-specified criterion (fixed before looking at tuned test results):
    score = (elig_accuracy + elig_ndcg20) / 2 on the validation patients,
averaged first within each condition = (simulator family, noise), then equally across conditions
(families: tree 1-5, formula 6-10, complexity 100-200). With a single condition this is the plain mean
over simulators x strategies (first tuning round). Ties -> the config listed first in rev_models.GRID.

Writes
  <out>/<json-name>      {model: {priors: {budget: config}}}   (input to run_experiment.py --configs)
  <out>/<summary-name>   validation means of every metric for every config and condition
--keep-from J copies entries (model/priors) that the new runs do not cover from an existing JSON.

Usage: python tune_select.py results/tune/*_val*.csv --out reports
"""
import argparse, json, os
import numpy as np
import pandas as pd
import rev_models as RM

METRICS = ["elig_accuracy", "elig_auc", "elig_ndcg20", "elig_map20", "elig_p20", "elig_tau", "elig_rbo",
           "legacy_ndcg100", "legacy_map_multi", "legacy_rbo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--json-name", default="tuned_configs.json")
    ap.add_argument("--summary-name", default="tuning_summary.csv")
    ap.add_argument("--keep-from", default=None)
    ap.add_argument("--criterion", default="acc_ndcg20", choices=["acc_ndcg20", "elig_accuracy", "elig_ndcg20"])
    a = ap.parse_args()

    d = pd.concat([pd.read_csv(f) for f in a.csv], ignore_index=True)
    d = d[(d.model != "risk_only") & d.error.isna()].copy()
    d["acc_ndcg20"] = (d.elig_accuracy + d.elig_ndcg20) / 2
    d["family"] = np.select([d.simulator <= 5, d.simulator <= 10], ["tree", "formula"], "complexity")
    d["noise"] = d["noise"].astype(str)
    keys = ["model", "priors", "budget", "config"]
    cond = d.groupby(keys + ["family", "noise"])[METRICS + ["acc_ndcg20", "seconds"]].mean()
    cond["n_runs"] = d.groupby(keys + ["family", "noise"]).size()
    cond = cond.reset_index()
    s = cond.groupby(keys)[METRICS + ["acc_ndcg20", "seconds"]].mean()
    s["n_runs"] = cond.groupby(keys).n_runs.sum()
    s["n_conditions"] = cond.groupby(keys).size()
    s = s.reset_index()
    order = {m: {c: i for i, c in enumerate(RM.GRID[m])} for m in RM.GRID}
    s["grid_order"] = [order[m][c] for m, c in zip(s.model, s.config)]

    n_expected = s.groupby(["model", "priors", "budget"]).n_runs.transform("max")
    incomplete = s[s.n_runs < n_expected]
    if len(incomplete):
        print("[warn] configs with fewer runs than others (errors?):\n",
              incomplete[["model", "priors", "budget", "config", "n_runs"]].to_string())

    best = (s.sort_values([a.criterion, "grid_order"], ascending=[False, True])
             .groupby(["model", "priors", "budget"]).head(1))
    J = json.load(open(a.keep_from)) if a.keep_from else {}
    new = {}
    for r in best.itertuples():
        new.setdefault(r.model, {}).setdefault(r.priors, {})[str(int(r.budget))] = r.config
    for m in new:
        for p in new[m]:
            J.setdefault(m, {})[p] = new[m][p]
    os.makedirs(a.out, exist_ok=True)
    json.dump(J, open(os.path.join(a.out, a.json_name), "w"), indent=1, sort_keys=True)
    cond.round(4).to_csv(os.path.join(a.out, a.summary_name), index=False)

    sub = s[s.config == "submitted"].set_index(["model", "priors", "budget"])[a.criterion]
    show = best.set_index(["model", "priors", "budget"])[["config", a.criterion, "elig_accuracy", "elig_ndcg20", "n_conditions"]]
    show["submitted_" + a.criterion] = sub
    print(show.round(4).to_string())


if __name__ == "__main__":
    main()
