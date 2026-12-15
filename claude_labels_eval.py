"""
Model comparison on Claude-generated pairwise labels (labelled with llm_labelling/label_claude.py through the
Claude Code CLI; default sampling, no temperature control).

Inputs: data/claude_labels/<model>/{train,test_r1,test_r2,test_r3,test_rev}.jsonl
  train   : 1,500 training pairs (random sampler, split 42, seed 0); budgets = first N labelled pairs (nested)
  test_r* : the 200 shared test pairs of the companion study, three independent runs; test_rev = reversed order
Outputs (aggregates only):
  reports/claude_labels_model_comparison.csv  model x labeller x budget: accuracy / AUC vs test_r1 and vs the
                                               majority of r1-r3 (seeds 0-2 averaged)
  reports/claude_labels_consistency.csv       repeatability (r1 vs r2, r1 vs r3, r2 vs r3), order consistency
                                               (r1 vs reversed), confidence distribution, missing answers
Usage: python claude_labels_eval.py
"""
import os, sys, json, glob
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import rev_data as D
import rev_models as RM
import run_experiment as RE

BASE = os.path.join(ROOT, "data", "claude_labels")
BUDGETS = (100, 400, 1000, 1500)
G = {}


def read_pass(labeller, name):
    """-> list in batch order of ((p1, p2), winner or None, conf or None)"""
    f = os.path.join(BASE, labeller, f"{name}.jsonl")
    if not os.path.exists(f):
        return []
    recs = sorted((json.loads(l) for l in open(f, encoding="utf-8")), key=lambda r: r["batch"])
    out = []
    for r in recs:
        for i, (a, b) in enumerate(r["pairs"]):
            lab = r["labels"].get(str(i))
            if lab is None:
                out.append(((a, b), None, None))
            else:
                d, c = lab
                out.append(((a, b), a if d == "p1" else b, int(c)))
    return out


def as_training(items):
    return [(((w, b if w == a else a)), float(c)) for (a, b), w, c in items if w is not None]


def winners(items):
    return {frozenset(p): w for p, w, _ in items if w is not None}


def pair_metrics(score, ref):
    d = np.array([score[w] - score[next(iter(fs - {w}))] for fs, w in ref.items()])
    return float((d > 0).mean()), float(roc_auc_score(np.r_[np.ones(d.size), np.zeros(d.size)], np.r_[d, -d]))


def run(task):
    lab, model, budget, seed = task
    train = G["train"][lab][:budget]
    cfg = G["pick"](model, "off", budget)
    s = RM.fit_score(model, cfg, train, G["df_s"], G["df_s"], seed, None)
    row = dict(labeller=lab, model=model, budget=budget, seed=seed, config=cfg, n_train=len(train))
    for refname, ref in G["refs"][lab].items():
        acc, auc = pair_metrics(s, ref)
        row[f"acc_{refname}"], row[f"auc_{refname}"] = acc, auc
    return row


def main():
    labellers = sorted(os.path.basename(d) for d in glob.glob(os.path.join(BASE, "claude-*")) if os.path.isdir(d))
    df = D.load_cohort(os.path.join(ROOT, "synthetic_data (7).xlsx"))
    _, _, _, _, df_s = D.split_and_scale(df, 42)
    G.update(df_s=df_s, pick=RE.load_configs(os.path.join(ROOT, "reports", "tuned_configs_split42.json")), train={}, refs={})
    cons = []
    for lab in labellers:
        tr = read_pass(lab, "train")
        G["train"][lab] = as_training(tr)
        r = {k: read_pass(lab, k) for k in ("test_r1", "test_r2", "test_r3", "test_rev")}
        w = {k: winners(v) for k, v in r.items()}
        maj = {}
        for fs in w["test_r1"]:
            votes = [w[k][fs] for k in ("test_r1", "test_r2", "test_r3") if fs in w[k]]
            if len(votes) == 3:
                maj[fs] = max(set(votes), key=votes.count)
        G["refs"][lab] = {"r1": w["test_r1"], "maj3": maj}
        def agree(x, y):
            common = set(w[x]) & set(w[y])
            return float(np.mean([w[x][fs] == w[y][fs] for fs in common])) if common else np.nan, len(common)
        confs = [c for _, wn, c in tr if c is not None]
        row = dict(labeller=lab, n_train_labelled=len(G["train"][lab]), n_train_missing=sum(x[1] is None for x in tr),
                   mean_conf=np.mean(confs) if confs else np.nan,
                   unanimous3=float(np.mean([len({w[k][fs] for k in ("test_r1", "test_r2", "test_r3")}) == 1
                                             for fs in maj])) if maj else np.nan)
        for x, y in (("test_r1", "test_r2"), ("test_r1", "test_r3"), ("test_r2", "test_r3"), ("test_r1", "test_rev")):
            row[f"agree_{x[5:]}_{y[5:]}"], row[f"n_{x[5:]}_{y[5:]}"] = agree(x, y)
        for c in range(1, 6):
            row[f"conf_{c}"] = confs.count(c) / max(1, len(confs))
        cons.append(row)
        print(f"[data] {lab}: train {len(G['train'][lab])}, test r1 {len(w['test_r1'])}, maj3 {len(maj)}", flush=True)
    cons = pd.DataFrame(cons)
    cons.round(4).to_csv(os.path.join(ROOT, "reports", "claude_labels_consistency.csv"), index=False)
    pd.set_option("display.width", 220)
    print(cons.round(3).to_string(index=False))

    tasks = [(l, m, b, s) for l in labellers for m in ("ranknet", "xgb", "logistic_regression")
             for b in BUDGETS if len(G["train"][l]) >= b * 0.95 for s in (0, 1, 2)]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        res = pd.DataFrame(pool.map(run, tasks, chunksize=1))
    mets = [c for c in res.columns if c.startswith(("acc_", "auc_"))]
    per = res.groupby(["labeller", "model", "budget"])[mets].mean().reset_index()
    per.round(4).to_csv(os.path.join(ROOT, "reports", "claude_labels_model_comparison.csv"), index=False)
    print(per.pivot_table(index=["labeller", "budget"], columns="model", values=["acc_r1", "acc_maj3"]).round(3).to_string())


if __name__ == "__main__":
    main()
