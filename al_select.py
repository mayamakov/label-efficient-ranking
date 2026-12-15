"""
Select one active-learning variant per model on VALIDATION trajectories (rev_al.py --tune-seed).

Pre-specified criterion: (elig_accuracy + elig_ndcg20) / 2, averaged over budgets {400, 800} (800 = largest
round reachable in the 350-patient tuning half under the exposure caps) and then equally
over conditions = (simulator family: tree 1-5, formula 6-10, complexity 100+) x noise. The AL control
('al_random_pure') is never selected. Writes reports/al_selected_split<S>.json {model: strategy} and
reports/al_validation_summary_split<S>.csv (every variant, every condition and budget).

Usage: python al_select.py results/al_val/*.csv
"""
import sys, json, argparse
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--budgets", type=int, nargs="+", default=[400, 800])
    ap.add_argument("--out-json", required=True, help="e.g. reports/al_selected_split42.json")
    ap.add_argument("--out-summary", required=True, help="e.g. reports/al_validation_summary_split42.csv")
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(f) for f in a.csv], ignore_index=True)
    d = d[d.error.isna()].copy()
    d["crit"] = (d.elig_accuracy + d.elig_ndcg20) / 2
    d["family"] = np.select([d.simulator <= 5, d.simulator <= 10], ["tree", "formula"], "complexity")
    d["noise"] = d.noise.astype(str)
    # A trajectory can stop a few pairs short of a target budget when the exposure caps exhaust the candidate pool
    # (e.g. 790-799 instead of 800 in the 350-patient tuning half): its last row at or below each target counts as
    # that target, so that every trajectory contributes at every target budget.
    key = ["model", "strategy", "simulator", "noise", "seed"]
    targets = sorted(a.budgets)
    for lo, hi in zip([0] + targets[:-1], targets):
        win = d[(d.budget > lo) & (d.budget <= hi)]
        last = win.groupby(key).budget.transform("max")
        idx = last[(win.budget == last) & (last < hi)].index
        if len(idx):
            print(f"[budget] {len(idx)} trajectories stopped at {sorted(set(d.loc[idx, 'budget']))} -> counted at {hi}")
        d.loc[idx, "budget"] = hi
    full = d.groupby(["model", "strategy", "family", "noise", "budget"])[["crit", "elig_accuracy", "elig_auc", "elig_ndcg20", "elig_p20"]].mean().reset_index()
    full.round(4).to_csv(a.out_summary, index=False)
    sel = d[d.budget.isin(a.budgets)]
    s = (sel.groupby(["model", "strategy", "family", "noise"]).crit.mean()
            .groupby(["model", "strategy"]).mean().reset_index())
    pd.set_option("display.width", 200)
    print(s.pivot(index="strategy", columns="model", values="crit").round(4).to_string())
    best = s[s.strategy != "al_random_pure"].sort_values("crit", ascending=False).groupby("model").head(1)
    J = {r.model: r.strategy for r in best.itertuples()}
    json.dump(J, open(a.out_json, "w"), indent=1, sort_keys=True)
    print("selected:", J)


if __name__ == "__main__":
    main()
