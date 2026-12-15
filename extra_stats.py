"""
Descriptive statistics of the simulators and of the comparison graph (reference cohort, split 42).

Table S5: agreement between each rule-based simulator k (1-5) and its utility-based counterpart k+5:
      share of pairs both simulators decide on which they prefer the same patient (all 499,500 pairs),
      and Kendall tau-b between their reference rankings of all 1,000 patients.
Table S10: for the fixed samplers (systematic, random; seeds 0-2) at 100/400/1000/2000 pairs: number of unique
      patients, share of eligible training patients covered, connected components of the comparison graph,
      share of patients in the largest component, mean and max labelled pairs per patient; plus the size of
      the admissible candidate pool.
Outputs: reports/simulator_counterpart_agreement.csv, reports/comparison_graph_stats.csv
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import rev_data as D
import run_experiment as RE


def components(edges):
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = pd.Series([find(x) for x in parent])
    return roots.nunique(), roots.value_counts().iloc[0] if len(roots) else 0


def main():
    df = D.load_cohort(os.path.join(ROOT, "synthetic_data (7).xlsx"))
    ids, W = D.simulator_labels(df, 4)
    P = D.patient_dicts(df)
    iu = np.triu_indices(len(ids), 1)
    rows = []
    for k in range(1, 6):
        a, b = W[k][iu], W[k + 5][iu]
        both = (a != 0) & (b != 0)
        ra = dict(D.reference_ranking(k, ids, ids, W[k], P))
        rb = dict(D.reference_ranking(k + 5, ids, ids, W[k + 5], P))
        tau = kendalltau([ra[p] for p in ids], [rb[p] for p in ids])[0]
        rows.append(dict(rule_sim=k, utility_sim=k + 5, pairs_both_decided=int(both.sum()),
                         same_direction=float((np.sign(a[both]) == np.sign(b[both])).mean()),
                         kendall_tau_reference_rankings=float(tau)))
    t = pd.DataFrame(rows).round(4)
    t.to_csv(os.path.join(ROOT, "reports", "simulator_counterpart_agreement.csv"), index=False)
    print(t.to_string(index=False))

    rows = []
    for split in (42, 1, 2):
        dtr, dte, dtrs, dtes, _ = D.split_and_scale(df, split)
        RE.G.update(df_train=dtr, df_train_s=dtrs, priors=D.prior_pairs(dtr, split))
        elig = int((dtr[D.REC_COLS].sum(1) > 0).sum())
        for strat in ("systematic", "random"):
            for seed in (0, 1, 2):
                for b in (100, 400, 1000, 2000):
                    pairs = [(int(x), int(y)) for x, y in RE.select_pairs(strat, b, seed)]
                    deg = pd.Series([p for e in pairs for p in e]).value_counts()
                    ncomp, big = components(pairs)
                    rows.append(dict(split_seed=split, strategy=strat, seed=seed, budget=b, n_pairs=len(pairs),
                                     unique_patients=len(deg), eligible_train=elig, coverage=len(deg) / elig,
                                     components=ncomp, largest_component_share=big / len(deg),
                                     mean_pairs_per_patient=deg.mean(), max_pairs_per_patient=int(deg.max())))
    g = pd.DataFrame(rows)
    g.round(4).to_csv(os.path.join(ROOT, "reports", "comparison_graph_stats.csv"), index=False)
    print(g.groupby(["strategy", "budget"])[["unique_patients", "coverage", "components", "largest_component_share",
                                            "mean_pairs_per_patient", "max_pairs_per_patient"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
