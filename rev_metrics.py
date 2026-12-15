"""
Evaluation metrics for the revision runner.

Pairwise metrics (vectorised, equal to metrics.pairwise_accuracy / metrics.calc_auc):
  accuracy = share of decided reference pairs whose preferred patient gets the strictly higher score
             (pairwise concordance; purely rank-based)
  auc      = the submitted definition (metrics.calc_auc): every reference pair contributes the score
             margin d = s(preferred) - s(other) as a positive and -d as a negative, and ROC-AUC is
             taken over all positives vs all negatives. This equals P(d_p + d_q > 0) over pairs of
             pairs, so it depends on the size of the margins, not only on their sign, and is
             therefore not the same as pairwise concordance.
Tied reference pairs are excluded.

Ranking metrics against the reference ranking (list of patient ids, best first):
  legacy_*  : exactly what the submitted manuscript reported
              (NDCG@100 with linear-rank relevance; mean of AP@k over k in {10,20,50,75,100,200};
               Kendall tau; RBO p=0.98) via metrics.evaluate_ranking_metrics_for_doctor
  p20       : |pred top-20 ∩ reference top-20| / 20   (= precision@20 = recall@20 = top-20 overlap)
  map20     : AP@20 with the reference top-20 as the relevant set
  ndcg20    : NDCG@20, relevance = 20 - rank for the reference top-20 (20..1), 0 otherwise
  ndcg20_lin: NDCG@20 with the legacy linear-rank relevance (N - rank), for comparison
  p10, p50  : as p20 for other outreach capacities
"""
import math
import numpy as np
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

from metrics import evaluate_ranking_metrics_for_doctor, average_precision_at_k, compute_rbo


def pairwise_acc_auc(score, ids_eval, ids_all, W):
    """score: dict pid -> float. ids_eval: patients to evaluate. W over ids_all."""
    pos = {p: i for i, p in enumerate(ids_all)}
    idx = np.array([pos[p] for p in ids_eval])
    s = np.array([score[p] for p in ids_eval], dtype=float)
    Ws = W[np.ix_(idx, idx)]
    iu = np.triu_indices(len(idx), 1)
    w = Ws[iu]
    d = (s[iu[0]] - s[iu[1]]) * np.sign(w)
    d = d[w != 0]
    if d.size == 0:
        return np.nan, np.nan, 0
    acc = float((d > 0).mean())
    auc = float(roc_auc_score(np.r_[np.ones(d.size), np.zeros(d.size)], np.r_[d, -d]))
    return acc, auc, int(d.size)


def _dcg(rels):
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels))


def ranking_metrics(score, gold_order):
    """score: dict pid -> float for the evaluated patients; gold_order: reference ids (same patients), best first."""
    pred = [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))]
    gold = [p for p in gold_order if p in score]
    n = len(gold)
    out = {}
    for k in (10, 20, 50):
        out[f"p{k}"] = len(set(pred[:k]) & set(gold[:k])) / float(min(k, n)) if n else np.nan
    out["map20"] = average_precision_at_k(pred, gold, 20)
    rel_top = {p: 20 - i for i, p in enumerate(gold[:20])}
    idcg = _dcg(sorted(rel_top.values(), reverse=True))
    out["ndcg20"] = _dcg([rel_top.get(p, 0) for p in pred[:20]]) / idcg if idcg else np.nan
    rel_lin = {p: n - i for i, p in enumerate(gold)}
    out["ndcg20_lin"] = _dcg([rel_lin[p] for p in pred[:20]]) / _dcg([n - i for i in range(min(20, n))])
    rg = {p: i for i, p in enumerate(gold)}
    out["tau"] = float(kendalltau(list(range(n)), [rg[p] for p in pred])[0]) if n > 1 else np.nan
    out["rbo"] = compute_rbo(pred, gold)
    return out


def legacy_metrics(score_eligible, gold_all_with_scores):
    """The submitted pipeline: eligible patients scored, reference ranking over all test patients."""
    m = evaluate_ranking_metrics_for_doctor(list(score_eligible.items()), gold_all_with_scores)
    return {"legacy_ndcg100": m["ndcg"], "legacy_map_multi": m["map"], "legacy_tau": m["tau"], "legacy_rbo": m["rbo"]}
