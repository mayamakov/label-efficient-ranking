"""
Sensitivity of XGBoost to its fixed regularization (Results 3.4; Supplementary Material 1, Section S4.2).

In all analyses of the article XGBoost uses lambda 1.7, min_child_weight 3 and gamma 1.17 (rev_models.XGB_BASE);
depth, learning rate and number of rounds are selected on validation data. This script repeats two analyses with the
library defaults min_child_weight 1 and gamma 0, keeping the selected depth, learning rate and rounds of split 42:

  1) LLM raters: the 200 held-out pairs of each rater (as claude_labels_eval.py, first pass as reference)
     -> reports/xgb_regularization_llm.csv
  2) Simulators 1-10, split 42: random pairs among the eligible training patients (3 pair seeds), evaluated on the
     eligible held-out patients -> reports/xgb_regularization_simulators.csv
     (random pairs, not the samplers of the article: a rough check, not a replacement of the main results)

Usage: python xgb_regularization_check.py
"""
import os, sys, json, random
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import rev_data as D
import rev_models as RM
import rev_metrics as M
import doctor_heuristics as dh

DEFAULT_REG = dict(min_child_weight=1, gamma=0.0)
BASE = os.path.join(ROOT, "data", "claude_labels")


def read_pass(labeller, name):
    recs = sorted((json.loads(l) for l in open(os.path.join(BASE, labeller, f"{name}.jsonl"), encoding="utf-8")),
                  key=lambda r: r["batch"])
    out = []
    for r in recs:
        for i, (a, b) in enumerate(r["pairs"]):
            lab = r["labels"].get(str(i))
            if lab is not None:
                out.append(((a, b), a if lab[0] == "p1" else b, int(lab[1])))
    return out


def fit_xgb(cfg, pairs, df_s, reg=None):
    old = dict(RM.XGB_BASE)
    if reg:
        RM.XGB_BASE.update(reg)
    try:
        return RM.fit_score("xgb", cfg, pairs, df_s, df_s, 0, None)
    finally:
        RM.XGB_BASE.clear(); RM.XGB_BASE.update(old)


def main():
    df = D.load_cohort(os.path.join(ROOT, "synthetic_data (7).xlsx"))
    df_tr, df_te, _, _, df_s = D.split_and_scale(df, 42)
    picked = json.load(open(os.path.join(ROOT, "reports", "tuned_configs_split42.json")))["xgb"]["off"]
    picked["1500"] = picked["1000"]

    rows = []
    for lab in ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"):
        train = [((w, b if w == a else a), float(c)) for (a, b), w, c in read_pass(lab, "train")]
        ref = {frozenset(p): w for p, w, _ in read_pass(lab, "test_r1")}
        for budget in (100, 400, 1000, 1500):
            row = dict(rater=lab, pairs=budget, config=picked[str(budget)])
            for name, reg in (("article", None), ("default_regularization", DEFAULT_REG)):
                s = fit_xgb(picked[str(budget)], train[:budget], df_s, reg)
                d = np.array([s[w] - s[next(iter(fs - {w}))] for fs, w in ref.items()])
                row[f"accuracy_{name}"] = float((d > 0).mean())
                row[f"auc_{name}"] = float(roc_auc_score(np.r_[np.ones(d.size), np.zeros(d.size)], np.r_[d, -d]))
            rows.append(row)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(ROOT, "reports", "xgb_regularization_llm.csv"), index=False)

    P = D.patient_dicts(df)
    tr_ids = [int(p) for p in df_tr["patient_num"] if P[int(p)]["rec_sum"] > 0]
    te_all = sorted(int(p) for p in df_te["patient_num"])
    te_ids = [p for p in te_all if P[p]["rec_sum"] > 0]
    rows = []
    for k in range(1, 11):
        f = getattr(dh, f"doctor_decision_tree_{k}")
        n = len(te_all)
        W = np.zeros((n, n), dtype=np.int8)
        for i in range(n):
            for j in range(i + 1, n):
                dec, c = f(P[te_all[i]], P[te_all[j]])
                if dec == "Patient 1":
                    W[i, j], W[j, i] = c, -c
                elif dec == "Patient 2":
                    W[i, j], W[j, i] = -c, c
        gold = [p for p, _ in D.reference_ranking(k, te_all, te_all, W, P) if P[p]["rec_sum"] > 0]
        for seed in (0, 1, 2):
            rng = random.Random(1000 * k + seed)
            pairs = []
            while len(pairs) < 1000:
                a, b = rng.sample(tr_ids, 2)
                dec, c = f(P[a], P[b])
                if dec == "Patient 1":
                    pairs.append(((a, b), float(c)))
                elif dec == "Patient 2":
                    pairs.append(((b, a), float(c)))
            for budget in (100, 400, 1000):
                for name, reg in (("article", None), ("default_regularization", DEFAULT_REG)):
                    s = fit_xgb(picked[str(budget)], pairs[:budget], df_s, reg)
                    acc, auc, _ = M.pairwise_acc_auc(s, te_ids, te_all, W)
                    rk = M.ranking_metrics({p: s[p] for p in te_ids}, gold)
                    rows.append(dict(simulator=k, seed=seed, pairs=budget, regularization=name, accuracy=acc, auc=auc,
                                     ndcg20=rk["ndcg20"], p20=rk["p20"]))
    r = pd.DataFrame(rows)
    out = r.groupby(["pairs", "regularization"])[["accuracy", "auc", "ndcg20", "p20"]].mean().reset_index()
    out.round(4).to_csv(os.path.join(ROOT, "reports", "xgb_regularization_simulators.csv"), index=False)
    print(pd.read_csv(os.path.join(ROOT, "reports", "xgb_regularization_llm.csv")).to_string(index=False))
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
