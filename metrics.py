# imports
import math
from sklearn.metrics import roc_auc_score
from scipy.stats import kendalltau
import numpy as np  
from statistics import mean

# NDCG
def compare_model_and_doctor_ndcg(model_rankings, doctor_rankings, k=None):
    """
    Computes the true NDCG according to the doctor, independent of the model's ordering
    """

    # Step 1: build a fixed relevance dictionary
    sorted_list = sorted(doctor_rankings, key=lambda x: x[1], reverse=True)
    max_rank = len(sorted_list)
    relevance_dict = {patient: max_rank - idx for idx, (patient, _) in enumerate(sorted_list)}

    if not relevance_dict:
        return 0.0 #None

    # Step 2: order patients by model predictions
    model_order = [patient for patient, score in sorted(model_rankings, key=lambda x: x[1], reverse=True)]

    # Step 3: look up relevance from the fixed dictionary
    relevances = [relevance_dict.get(patient, 0) for patient in model_order]

    # compute DCG
    dcg_value = compute_dcg(relevances, k)

    # compute IDCG
    ideal_relevances = sorted(relevance_dict.values(), reverse=True)
    idcg_value = compute_dcg(ideal_relevances, k)

    if idcg_value == 0:
        return 0.0

    return dcg_value / idcg_value

def compute_dcg(relevances, k=None):
    """
    relevances: list of relevance values (int>=0 or float)
    k: cutoff at position k (if None – no truncation)
    """
    if k is not None:
        relevances = relevances[:k]
    dcg = 0.0
    for i, rel in enumerate(relevances):
        dcg += rel / math.log2(i + 2)
    return dcg

# map
def average_precision_at_k(predicted_ranking, gold_ranking, k):
    """
    Computes Average Precision (AP) up to cutoff k.

    Args:
        predicted_ranking (list): Sorted list (highest to lowest) of patient IDs as produced by the model.
        gold_ranking (list): Sorted list (highest to lowest) of patient IDs according to the ideal ranking (Gold Standard).
        k (int): Cutoff – the position up to which AP is computed.

    Returns:
        float: The Average Precision@k value.
    """
    # define the relevant set as the top k of the gold ranking
    relevant_set = set(gold_ranking[:k])
    if not relevant_set:
        return 0.0

    sum_precision = 0.0
    relevant_found = 0.0

    # iterate over all items in the predicted ranking (up to cutoff k)
    for i, patient in enumerate(predicted_ranking[:k]):
        if patient in relevant_set:
            relevant_found += 1
            precision_at_i = relevant_found / (i + 1)
            sum_precision += precision_at_i

    # AP is the mean of Precision@i over all relevant items (the number of relevant items is k here)
    return sum_precision / len(relevant_set)

def compute_map_at_cutoffs(predicted_ranking, gold_ranking, cutoff_values):
    """
    Computes MAP for a list of different cutoffs.

    Args:
        predicted_ranking (list): Sorted list (highest to lowest) of patient IDs as produced by the model.
        gold_ranking (list): Sorted list (highest to lowest) of patient IDs according to the Gold Standard.
        cutoff_values (list): List of cutoff values (e.g., [20, 40, 60]).

    Returns:
        dict: Dictionary whose keys are the cutoff values and whose values are AP@k for each.
    """
    map_dict = {}
    for k in cutoff_values:
        ap = average_precision_at_k(predicted_ranking, gold_ranking, k)
        map_dict[k] = ap
    return map_dict

# kendells tau
def compute_kendall_tau(ranking1, ranking2):
    """
    Computes Kendall's Tau coefficient between two rankings.

    Args:
        ranking1 (list): Sorted list (highest to lowest) of items, e.g., patient IDs.
        ranking2 (list): Sorted list (highest to lowest) of the same items, by another ranking (Gold Standard).

    Returns:
        tuple: (tau, p_value) – Kendall coefficient and p-value.
    """
    # build dictionaries: item -> position (0-indexed)
    rank_dict1 = {item: i for i, item in enumerate(ranking1)}
    rank_dict2 = {item: i for i, item in enumerate(ranking2)}

    # find common items
    common_items = list(set(ranking1) & set(ranking2))
    if not common_items:
        return 0.0,0.0 #None, None

    # build position lists for the common items
    ranks1 = [rank_dict1[item] for item in common_items]
    ranks2 = [rank_dict2[item] for item in common_items]

    tau, p_value = kendalltau(ranks1, ranks2)
    return tau, p_value

# rbo
def compute_rbo(list1, list2, p=0.98):
    """
    Computes Rank-Biased Overlap (RBO) between two ranked lists.

    RBO formula (simplified version for finite lists):
      RBO = (1-p) * sum_{d=1}^{k} [ (Overlap_d / d) * p^(d-1) ]
    where:
      - Overlap_d is the number of common items in the top-d of each list.
      - k = max(len(list1), len(list2))
      - p is the persistence parameter (0 < p < 1); a higher value reduces the influence of the top of the lists.

    Args:
        list1 (list): Sorted list (highest to lowest) of items.
        list2 (list): Sorted list (highest to lowest) of the same items.
        p (float, optional): Persistence parameter (default 0.9).

    Returns:
        float: The RBO value (between 0 and 1).
    """
    # set k = max(len(list1), len(list2))
    k = max(len(list1), len(list2))
    rbo_sum = 0.0
    for d in range(1, k+1):
        # take the top-d of each list (if the list is shorter, use the whole list)
        set1 = set(list1[:d]) if d <= len(list1) else set(list1)
        set2 = set(list2[:d]) if d <= len(list2) else set(list2)
        overlap = len(set1.intersection(set2))
        rbo_sum += (overlap / d) * (p ** (d - 1))
    rbo = (1 - p) * rbo_sum
    return rbo

def pairwise_accuracy(score_dict, pair_list):
    correct = 0
    total = 0

    for ((i, j), _) in pair_list:
        if i not in score_dict or j not in score_dict:
            continue
        if score_dict[i] > score_dict[j]:
            correct += 1
        total += 1

    return correct / total if total > 0 else 0.0

def calc_auc(score_dict, pair_list):
    y_true = []
    y_scores = []

    for ((i, j), _) in pair_list:
        if i not in score_dict or j not in score_dict:
            continue

        s_i = score_dict[i]
        s_j = score_dict[j]

        y_scores.append(s_i - s_j)
        y_true.append(1)

        y_scores.append(s_j - s_i)
        y_true.append(0)

    if len(set(y_true)) < 2:
        return None

    return roc_auc_score(y_true, y_scores)

def evaluate_ranking_metrics_for_doctor(
    scores,
    gold_ranking,
    cutoff_values=[10, 20, 50, 75, 100, 200],
):
    """
    Computes ranking metrics for a single doctor's predicted scores.
    Returns average MAP across the given cutoffs.
    """
    # Extract full ordered list of patient IDs from ranking
    gold_ranking_full = [pid for pid, _ in gold_ranking]

    # Sort predicted scores by descending order
    sorted_pred_pids = [pid for pid, _ in sorted(scores, key=lambda x: x[1], reverse=True)]

    # Metrics
    ndcg = compare_model_and_doctor_ndcg(scores, gold_ranking, k=100) 
    map_at_k_dict = compute_map_at_cutoffs(sorted_pred_pids, gold_ranking_full, cutoff_values)
    map_avg = mean(map_at_k_dict.values()) if map_at_k_dict else 0.0
    tau, _ = compute_kendall_tau(sorted_pred_pids, gold_ranking_full)
    rbo = compute_rbo(sorted_pred_pids, gold_ranking_full)

    return {
        'ndcg': round(ndcg, 3),
        'map': round(map_avg, 3),  # average MAP across cutoffs
        'tau': round(float(tau), 3),
        'rbo': round(rbo, 3),
    }

####### Confidence-weighted metrics - accuracy and AUC
# ## The confidence weights are configurable (e.g., how much more 5 counts than 4).
# ========================
# Pairwise Accuracy & AUC with per-pair confidence (1..5)
# ========================

from typing import Dict, Iterable, Tuple, Optional, Any
from sklearn.metrics import roc_auc_score
import math

def _clip(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)

def conf_weight(
    conf: Optional[float],
    *,
    scheme: str = "pow",   # "pow" (recommended), "linear", "exp", "steps"
    alpha: float = 2.0,    # higher values make 5 "count" much more than 1–2
    min_w: float = 0.0,    # 0.0 means c=1 has almost no influence
    max_conf: float = 5.0  # upper bound of the confidence range
) -> float:
    """
    Converts pairwise confidence conf∈{1..5} to a weight w∈[0,1] so that pairs with conf=5
    have substantially more influence than pairs with conf=1–2 (which are close to random).

    Parameters:
      scheme:
        - "pow"    (recommended): w = x**alpha, where x = (conf-1)/(max_conf-1)
        - "linear" : w = x (flatter; less emphasis on 5)
        - "exp"    : w ~ exp(beta*(conf-1)) normalized to [0..1], with beta=alpha
        - "steps"  : fixed step table (see below)
      alpha:
        Controls the "sharpness" of the mapping. The larger α is, the more c=5 dominates
        and the more c=1–2 are suppressed. Reasonable starting values: 1.5, 2.0, 2.5, 3.0.
      min_w:
        Minimum weight (e.g., 0.0 so that c=1 is almost not counted).
      conf=None:
        Backward compatible: weight=1.0 (i.e., no weighting).

    Example weights for c=1..5 (after normalization x=(c-1)/4):

    • scheme="pow" (w = x**alpha):
        alpha=1.0  → [0.00, 0.25, 0.50, 0.75, 1.00]
        alpha=1.5  → [0.00, 0.125, 0.354, 0.650, 1.00]
        alpha=2.0  → [0.00, 0.063, 0.250, 0.563, 1.00]   ← good default
        alpha=2.5  → [0.00, 0.031, 0.177, 0.487, 1.00]
        alpha=3.0  → [0.00, 0.016, 0.125, 0.422, 1.00]

      Interpretation: with a high alpha, 1–2 have almost no influence and 5 dominates.

    • scheme="exp" (normalized to [0..1], with beta=alpha):
        beta=0.8  → [0.00, 0.052, 0.168, 0.426, 1.00]
        beta=1.0  → [0.00, 0.032, 0.119, 0.356, 1.00]
        beta=1.5  → [0.00, 0.009, 0.047, 0.221, 1.00]

      exp suppresses 2–3 more strongly than "pow" with the same parameters.

    • scheme="steps": (adjustable to the data)
        {1: 0.00, 2: 0.10, 3: 0.40, 4: 0.70, 5: 1.00}

    Practical settings:
      - Default: scheme="pow", alpha=2.0 (with min_w=0.0 so that 1 has almost no influence).
      - Stronger suppression of 1–2: alpha=2.5–3.0.
      - Softer weighting: alpha=1.5.
      - scheme="exp" gives even stronger emphasis on the top.

    Returns:
      float in [0..1]: weight for use in all pairwise metrics/losses/samples.
    """
    if conf is None:
        return 1.0

    c = float(_clip(conf, 1.0, max_conf))
    x = (c - 1.0) / (max_conf - 1.0)  # 1 → 0, 5 → 1

    if scheme == "linear":
        w = x
    elif scheme == "pow":
        w = x ** float(alpha)
    elif scheme == "exp":
        beta = float(alpha)
        # normalize so that conf=1 → 0 and conf=max_conf → 1
        w = (math.exp(beta * (c - 1.0)) - 1.0) / (math.exp(beta * (max_conf - 1.0)) - 1.0)
    elif scheme == "steps":
        table = {1: 0.0, 2: 0.1, 3: 0.4, 4: 0.7, 5: 1.0}
        w = table.get(int(round(c)), x)
    else:
        w = x

    return float(_clip(w, min_w, 1.0))

def pairwise_accuracy_weighted(
    score_dict: Dict[Any, float],
    pair_list: Iterable[Tuple[Tuple[Any, Any], Optional[float]]],
    *,
    scheme: str = "pow",
    alpha: float = 2.0,
    min_w: float = 0.0
) -> float:
    """
    Confidence-weighted Pairwise Accuracy:
      pair_list: [((i, j), conf), ...]  where the doctor preferred i over j.
      score_dict: model scores for each patient.

    Logic:
      - A weight is computed for each pair via conf_weight(conf, scheme, alpha, min_w)
      - The model is credited if s_i > s_j, adding the pair's weight
      - accuracy = (sum of weights of correct pairs) / (sum of weights)

    If conf=None → weight 1.0 (backward compatible).
    """
    correct, total = 0.0, 0.0
    for ((i, j), conf) in pair_list:
        si = score_dict.get(i)
        sj = score_dict.get(j)
        if si is None or sj is None:
            continue
        w = conf_weight(conf, scheme=scheme, alpha=alpha, min_w=min_w)
        if si > sj:
            correct += w
        total += w
    return 0.0 if total == 0.0 else (correct / total)

def calc_auc_weighted(
    score_dict: Dict[Any, float],
    pair_list: Iterable[Tuple[Tuple[Any, Any], Optional[float]]],
    *,
    scheme: str = "pow",
    alpha: float = 2.0,
    min_w: float = 0.0
) -> Optional[float]:
    """
    AUC on score differences Δ=s_i-s_j, with sample_weight = conf_weight(conf,..).
    Each pair contributes two samples: (Δ, y=1) and (-Δ, y=0) with the same weight.

    If y_true does not contain two distinct classes (e.g., too few samples) → returns None.
    """
    y_true, y_scores, wts = [], [], []
    for ((i, j), conf) in pair_list:
        si = score_dict.get(i)
        sj = score_dict.get(j)
        if si is None or sj is None:
            continue
        w = conf_weight(conf, scheme=scheme, alpha=alpha, min_w=min_w)
        d = si - sj
        y_scores.extend([d, -d])
        y_true.extend([1, 0])   # i>j is the "positive"
        wts.extend([w, w])

    if len(set(y_true)) < 2 or len(y_scores) == 0:
        return None

    return float(roc_auc_score(y_true, y_scores, sample_weight=wts))
