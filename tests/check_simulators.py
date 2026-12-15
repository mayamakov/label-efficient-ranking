"""
Simulator consistency report (Table S4).

For every simulator and every unordered pair of patients in the cohort:
  * order reversal: f(A,B) and f(B,A) must name the same patient, or both be a tie
  * confidence must be identical in both orders
  * formula-based simulators (6-10): the pairwise decision must agree with the
    patient-level utility used to build the reference ranking
  * cyclic triads (intransitivity) of the decided-pair tournament
Writes results/simulator_consistency.csv and exits non-zero on any violation.

Usage:  python tests/check_simulators.py [cohort.xlsx]
"""
import os, sys, csv
from math import comb
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import doctor_heuristics as dh
import numpy as np
import pandas as pd


def load_patient_df(path, cap_risk_pct=99):
    """Same preprocessing as utils.load_patient_df (kept torch-free for this check)."""
    df = pd.read_excel(path)
    cap = float(np.percentile(df["risk"], cap_risk_pct))
    df["risk"] = df["risk"].clip(upper=cap)
    dh.calibrate_risk_scale(df["risk"])
    return df

recs = [f"rec{i}" for i in range(1, 22)]


def patients(df):
    P = {}
    for _, r in df.iterrows():
        rs = [c for c in recs if c in r and int(r[c]) == 1]
        P[int(r.patient_num)] = dict(age=float(r.age), risk=float(r.risk), recommendations=rs,
                                     rec_sum=len(rs),
                                     recommendations_num=[int(r[c]) if c in r else 0 for c in recs])
    return P


def check(k, P):
    f = getattr(dh, f"doctor_decision_tree_{k}")
    ids = sorted(P)
    c = Counter()
    wins = Counter()
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            d1, c1 = f(P[a], P[b])
            d2, c2 = f(P[b], P[a])
            t1, t2 = dh.is_tie(d1), dh.is_tie(d2)
            if t1 and t2:
                c["ties"] += 1
                wins[a] += 0.5; wins[b] += 0.5
            elif t1 != t2 or d1 == d2:
                c["order_violations"] += 1
            else:
                c["decided"] += 1
                wins[a if d1 == "Patient 1" else b] += 1
                if c1 != c2:
                    c["confidence_mismatch"] += 1
            if k >= 6:
                ua, ub = dh.utility_doctor(k, P[a]), dh.utility_doctor(k, P[b])
                expect = "Tie" if ua == ub else ("Patient 1" if ua > ub else "Patient 2")
                got = "Tie" if t1 else d1
                if got != expect:
                    c["utility_mismatch"] += 1
    n = len(ids)
    # cyclic triads in a tournament with half-points for ties (Kendall-Babington Smith, generalised)
    cyc = comb(n, 3) - sum(w * (w - 1) / 2 for w in wins.values())
    return dict(simulator=k, n_patients=n, n_pairs=comb(n, 2), decided=c["decided"], ties=c["ties"],
                order_violations=c["order_violations"], confidence_mismatch=c["confidence_mismatch"],
                utility_mismatch=c["utility_mismatch"] if k >= 6 else "",
                cyclic_triads=round(cyc, 1), cyclic_triads_pct=round(100 * cyc / comb(n, 3), 4))


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "synthetic_data (7).xlsx")
    df = load_patient_df(path)
    print(f"risk anchors P1={dh.RISK_P1:.2f} P99={dh.RISK_P99:.2f}")
    P = patients(df)
    from multiprocessing import Pool
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    with Pool(min(10, nproc)) as pool:
        rows = pool.starmap(check, [(k, P) for k in range(1, 11)])
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", "simulator_consistency.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    bad = 0
    for r in rows:
        print(r)
        bad += r["order_violations"] + r["confidence_mismatch"] + (r["utility_mismatch"] or 0)
    print(f"written {out}; violations total = {bad}")
    sys.exit(1 if bad else 0)
