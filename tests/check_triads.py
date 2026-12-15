"""
Cyclic triads of the simulators, counted in two ways over the 1,000 patients of the reference cohort.

  strict   : triples (a, b, c) with a preferred to b, b to c and c to a (three decided pairs forming a cycle)
  half-win : C(n,3) - sum_i w_i (w_i - 1) / 2 with w_i = wins + 0.5 ties (tests/check_simulators.py, Table S4);
             equals the strict count when there are no ties, and is positive for a triple that contains tied
             pairs even when the decided pairs are transitive
The number of triples that contain at least one tied pair is given for comparison.

Usage: python tests/check_triads.py  -> reports/simulator_triads.csv
"""
import os, sys
from math import comb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rev_data as D


def main():
    df = D.load_cohort("synthetic_data (7).xlsx")
    ids, W = D.simulator_labels(df)
    n = len(ids)
    rows = []
    for k in sorted(W):
        A = (W[k] > 0).astype(np.float64)
        T = (W[k] == 0).astype(np.float64); np.fill_diagonal(T, 0)
        strict = round(float(np.trace(A @ A @ A)) / 3)
        w = A.sum(1) + 0.5 * T.sum(1)
        half = comb(n, 3) - float((w * (w - 1) / 2).sum())
        # triples with at least one tied pair, by inclusion-exclusion on the tie graph
        t_pairs = T.sum() / 2
        t_deg = T.sum(1)
        tri_tie = float(np.trace(T @ T @ T)) / 6
        two_tie = float((t_deg * (t_deg - 1) / 2).sum()) - 3 * tri_tie
        with_tie = t_pairs * (n - 2) - two_tie - 2 * tri_tie
        rows.append(dict(simulator=k, tied_pairs=int(t_pairs), strict_cyclic_triads=strict,
                         strict_pct=round(100 * strict / comb(n, 3), 5), halfwin_cyclic_triads=round(half, 1),
                         halfwin_pct=round(100 * half / comb(n, 3), 5), triples_with_a_tied_pair=int(round(with_tie))))
    r = pd.DataFrame(rows)
    r.to_csv("reports/simulator_triads.csv", index=False)
    print(r.to_string(index=False))


if __name__ == "__main__":
    main()
