"""
Cohort loading, simulator labels and reference rankings for the revision runner.

Labels for one cohort are stored as one signed-confidence matrix per simulator:
    W[k][i, j] = +c  if simulator k prefers patient i over j with confidence c (1..5)
               = -c  if it prefers j over i
               =  0  if it returns a tie (or i == j)
Rows/columns follow `ids` (sorted patient_num). The matrices are cached in cache/.
"""
import os, hashlib, pickle, random
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import doctor_heuristics as dh

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "cache")
REC_COLS = [f"rec{i}" for i in range(1, 22)]
FEATURE_COLS = ["age", "risk"] + REC_COLS
N_SIM = 10


# ----------------------------------------------------------------------------
# cohort
# ----------------------------------------------------------------------------
def load_cohort(path, cap_risk_pct=99):
    """Same preprocessing as utils.load_patient_df: cap risk at P99, calibrate simulator anchors."""
    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    for c in REC_COLS:
        if c not in df.columns:
            df[c] = 0
    df = df[["patient_num"] + FEATURE_COLS].copy()
    df["patient_num"] = df["patient_num"].astype(int)
    if cap_risk_pct is not None:
        df["risk"] = df["risk"].clip(upper=float(np.percentile(df["risk"], cap_risk_pct)))
    dh.calibrate_risk_scale(df["risk"])
    return df.sort_values("patient_num").reset_index(drop=True)


def cohort_hash(df):
    return hashlib.md5(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:10]


def split_and_scale(df, split_seed=42, test_size=0.5):
    """As utils.split_and_scale_data (50/50 by patient, scaler fitted on train), with a seed argument."""
    tr_ids, te_ids = train_test_split(df["patient_num"].unique(), test_size=test_size, random_state=split_seed)
    df_train = df[df["patient_num"].isin(tr_ids)]
    df_test = df[df["patient_num"].isin(te_ids)]
    sc = StandardScaler().fit(df_train[["age", "risk"]])
    out = []
    for d in (df_train, df_test, df):
        s = d.copy()
        s[["age", "risk"]] = sc.transform(d[["age", "risk"]])
        out.append(s)
    return df_train, df_test, out[0], out[1], out[2]


def patient_dicts(df):
    P = {}
    for r in df.itertuples(index=False):
        d = r._asdict()
        recs = [c for c in REC_COLS if int(d[c]) == 1]
        P[int(d["patient_num"])] = dict(age=float(d["age"]), risk=float(d["risk"]), recommendations=recs,
                                        rec_sum=len(recs), recommendations_num=[int(d[c]) for c in REC_COLS])
    return P


# ----------------------------------------------------------------------------
# simulator labels
# ----------------------------------------------------------------------------
def _label_one(args):
    k, ids, P, anchors = args
    dh.RISK_P1, dh.RISK_P99 = anchors
    f = getattr(dh, f"doctor_decision_tree_{k}")
    n = len(ids)
    W = np.zeros((n, n), dtype=np.int8)
    for i in range(n):
        pa = P[ids[i]]
        for j in range(i + 1, n):
            d, c = f(pa, P[ids[j]])
            if d == "Patient 1":
                W[i, j], W[j, i] = c, -c
            elif d == "Patient 2":
                W[i, j], W[j, i] = -c, c
    return k, W


def simulator_labels(df, n_jobs=None):
    """Returns (ids, {k: W_k}); cached per cohort content."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"labels_{cohort_hash(df)}.npz")
    ids = [int(x) for x in df["patient_num"]]
    if os.path.exists(path):
        z = np.load(path)
        return ids, {k: z[f"W{k}"] for k in range(1, N_SIM + 1)}
    P = patient_dicts(df)
    anchors = (dh.RISK_P1, dh.RISK_P99)
    n_jobs = n_jobs or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    with Pool(min(N_SIM, n_jobs)) as pool:
        res = dict(pool.map(_label_one, [(k, ids, P, anchors) for k in range(1, N_SIM + 1)]))
    np.savez_compressed(path, **{f"W{k}": res[k] for k in res})
    return ids, res


def reference_ranking(k, subset_ids, ids, W, P):
    """
    Reference ranking of `subset_ids` for simulator k, highest priority first.
    Same rule as create_ranking_data._reference_ranking:
      k >= 6: sort by the patient-level utility; k <= 5: Copeland (win 1, tie 0.5) within the subset;
      remaining ties by patient_num.
    Returns list of (patient_num, score).
    """
    subset_ids = sorted(int(x) for x in subset_ids)
    if k >= 6:
        keyed = [(p, dh.utility_doctor(k, P[p])) for p in subset_ids]
        keyed.sort(key=lambda x: (tuple(-v for v in x[1]), x[0]))
        n = len(keyed)
        return [(p, float(n - i)) for i, (p, _) in enumerate(keyed)]
    pos = {p: i for i, p in enumerate(ids)}
    idx = np.array([pos[p] for p in subset_ids])
    Ws = W[np.ix_(idx, idx)]
    score = (Ws > 0).sum(1) + 0.5 * ((Ws == 0).sum(1) - 1)
    order = sorted(zip(subset_ids, score.tolist()), key=lambda x: (-x[1], x[0]))
    return order


# ----------------------------------------------------------------------------
# rule-derived prior pairs of the original pipeline (initial_pairs.py)
# ----------------------------------------------------------------------------
def prior_pairs(df_train, seed=42):
    """
    Reproduces initial_pairs.get_initial_pairs for the training patients:
      aut  : <=2,000 'automatic' dominance pairs (weight 6/4; identical patients weight 1)
      recp : <=500 'has a recommendation > has none' pairs (weight 6)
      exclude: all such pairs (never offered to the samplers)
      graph  : graph over aut + recp (used by the graph/chain sampler)
    Cached per training set.
    """
    from pairs_choosing_methods import (identify_aut_ranked_pairs_all, identify_recs_priority_pairs_all, build_graph)
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"priors_{cohort_hash(df_train)}_{seed}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    aut_all = identify_aut_ranked_pairs_all(df_train, "age", "risk", REC_COLS, "patient_num")
    rec_all = identify_recs_priority_pairs_all(df_train, REC_COLS, "patient_num")
    rng = random.Random(seed)
    aut = rng.sample(aut_all, 2000) if len(aut_all) > 2000 else list(aut_all)
    recp = rng.sample(rec_all, 500) if len(rec_all) > 500 else list(rec_all)
    aut = [((int(a), int(b)), c) for (a, b), c in aut]
    recp = [((int(a), int(b)), c) for (a, b), c in recp]
    out = dict(aut=aut, recp=recp,
               exclude=[(int(a), int(b)) for (a, b), _ in list(rec_all) + list(aut_all)],
               graph=build_graph(aut + recp), n_aut_all=len(aut_all), n_rec_all=len(rec_all))
    pickle.dump(out, open(path, "wb"))
    return out
