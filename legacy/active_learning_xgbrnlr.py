# -*- coding: utf-8 -*- 
# ===== Preamble =====
from __future__ import annotations

def _as_scalar(x, default: float = 0.0) -> float:
    try:
        arr = np.asarray(x)
        return float(arr.reshape(-1)[0]) if arr.size else float(default)
    except Exception:
        return float(default)
# Stdlib
import os, sys, math, json, copy, random, pickle, csv, shutil, concurrent.futures
from collections import defaultdict, Counter
from itertools import combinations
from typing import List, Tuple, Dict, Iterable, Optional

# Third-party
import numpy as np
import pandas as pd
import xgboost as xgb
import torch
import torch.nn as nn
from scipy.special import expit


import copy
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from scipy.special import expit          # make sure this import is available


# Project-level
from utils import predict_ranking_scores, filter_pairs_by_doctor_truth
from pairs_choosing_methods import (
    choose_random_pairs, select_child_pairs, build_graph, transitive_reduction,
    remove_contained_chains, find_all_possible_chains, select_chain_pairs, is_obsolete
)
def _build_tmp_df_logistic(model, df_train: pd.DataFrame, rec_weight_dict: Dict[str, float]):
    """tmp ללוגיסטי: patient_num, age, risk, rec_set, sum_weights, score"""
    base = align_feature_columns_safe(df_train, XI)

    # rec_set + sum_weights
    rec_cols = [c for c in rec_weight_dict.keys() if c in df_train.columns]
    tmp = df_train[['patient_num','age','risk']].copy()
    for c in rec_cols:
        tmp[c] = pd.to_numeric(df_train[c], errors='coerce').fillna(0.0)
    w_arr = np.array([rec_weight_dict[c] for c in rec_cols], dtype=np.float32)
    tmp['sum_weights'] = (tmp[rec_cols].values * w_arr).sum(axis=1) if rec_cols else 0.0
    tmp['rec_set'] = tmp[rec_cols].gt(0).apply(lambda r: frozenset(r.index[r]), axis=1) if rec_cols else tuple()

    # ציון ליניארי (margin): x·β + b
    score_df = _score_patients_linear(model, base, XI)
    tmp = tmp.merge(score_df, on='patient_num', how='left')

    return tmp[['patient_num','age','risk','rec_set','sum_weights','score']].copy(), base

def _resolve_al_func(model_type: str, al_variant):
    """
    Resolves the active learning function based on model type and variant.
    (Kept original behavior; only added extra fallbacks for the functions provided.)
    """
    # ---- original logic (unchanged) ----
    is_7030 = False
    if isinstance(al_variant, (int, float)) and al_variant < 0:
        is_7030 = True
        al_variant = int(-al_variant)

    if model_type == 'logistic_regression':
        model_type_str = 'logistic'
    else:
        model_type_str = model_type.replace('_', '')

    func_name = f"suggest_most_uncertain_pairs_{model_type_str}{al_variant}"
    
    if is_7030:
        # Try to find a 7030 version
        if f"{func_name}_7030" in globals():
            func_name = f"{func_name}_7030"
        # Some functions have 7030 in the name directly
        elif f"suggest_most_uncertain_pairs_{model_type_str}{al_variant}_7030" in globals():
            func_name = f"suggest_most_uncertain_pairs_{model_type_str}{al_variant}_7030"

    if func_name in globals():
        return globals()[func_name]
    
    # ---- original XGB-specific fallback (unchanged) ----
    if model_type == 'xgb':
        if al_variant == 5: func_name = 'suggest_most_uncertain_pairs_xgb5_topk'
        if al_variant == 6: func_name = 'suggest_most_uncertain_pairs_xgb6_shap'
        if al_variant == 7: func_name = 'suggest_most_uncertain_pairs_xgb7_facility'
        if al_variant == 8: func_name = 'suggest_most_uncertain_pairs_xgb8_stability'
        if al_variant == 9: func_name = 'suggest_most_uncertain_pairs_xgb9_stratified'
        if al_variant == 13: func_name = 'suggest_most_uncertain_pairs_xgb13_dpp'
        if al_variant == 14: func_name = 'suggest_most_uncertain_pairs_xgb14_dpp_7030'
        if is_7030:
            if f"{func_name}_7030" in globals():
                func_name = f"{func_name}_7030"
        if func_name in globals():
            return globals()[func_name]

    # ---- logistic-specific fallback ----
    if model_type_str == 'logistic':
        # map numeric variant → concrete function names
        logistic_map = {
            5:  'suggest_most_uncertain_pairs_logistic5_topk',
            6:  'suggest_most_uncertain_pairs_logistic6_shap',
            7:  'suggest_most_uncertain_pairs_logistic7_facility',
            8:  'suggest_most_uncertain_pairs_logistic8_stability',
            9:  'suggest_most_uncertain_pairs_logistic9_stratified',
            13: 'suggest_most_uncertain_pairs_logistic13_dpp',
            14: 'suggest_most_uncertain_pairs_logistic14_dpp_7030',  # explicit 7030
        }
        func_name = logistic_map.get(int(al_variant), func_name)
        # if 70/30 is requested and a _7030 twin exists, use it; otherwise keep as-is
        if is_7030 and f"{func_name}_7030" in globals():
            func_name = f"{func_name}_7030"
        if func_name in globals():
            return globals()[func_name]

    # ---- ranknet-specific fallback ----
    if model_type_str == 'ranknet':
        ranknet_map = {
            5:  'suggest_most_uncertain_pairs_ranknet5_topk',
            6:  'suggest_most_uncertain_pairs_ranknet6_shap',
            7:  'suggest_most_uncertain_pairs_ranknet7_facility',
            8:  'suggest_most_uncertain_pairs_ranknet8_stability',
            9:  'suggest_most_uncertain_pairs_ranknet9_stratified',
            13: 'suggest_most_uncertain_pairs_ranknet13_dpp',
            14: 'suggest_most_uncertain_pairs_ranknet14_dpp_7030',  # explicit 7030
        }
        func_name = ranknet_map.get(int(al_variant), func_name)
        if is_7030 and f"{func_name}_7030" in globals():
            func_name = f"{func_name}_7030"
        if func_name in globals():
            return globals()[func_name]

    # ---- final fallback (unchanged) ----
    if func_name in globals():
        return globals()[func_name]

    raise ValueError(f"Active-learning function not found for model='{model_type}', variant='{al_variant}' (7030={is_7030}).")

def select_diverse_pairs(pairs, top_n, init_max_pairs, relax_step, max_limit):
    # This is a placeholder implementation.
    # It simply returns the top_n pairs without any diversity logic.
    return pairs[:top_n]

# ===== Safe feature lists - XI/JI (single source of truth) =====
_REC_ALLOWED = [f"rec{i}" for i in range(1, 22)]  # rec1..rec21 בלבד
SAFE_FEATURE_COLS = ['age', 'risk'] + _REC_ALLOWED
XI = list(SAFE_FEATURE_COLS)
JI = list(SAFE_FEATURE_COLS)

__all__ = [
    # features
    "SAFE_FEATURE_COLS", "XI", "JI",
    # validators & alignment
    "assert_XI_JI_clean", "sanitize_features_df", "align_feature_columns_safe", "trim_to_features",
    # metrics & helpers
    "_norm", "_to_set", "_jaccard", "_group_key", "_allowed", "_facility_embedding",
    # xgboost shims
    "_xgb_predict_raw", "_xgb_predict_single_tree", "_per_tree_matrix",
    # building blocks for tmp/pairs
    "_extract_rec_set_and_weight", "_align_safe", "_score_patients_linear",
    "_pairs_from_tmp", "_select_exploit_explore_7030", "_finalize_and_update_counters",
    "_resolve_al_func",
    "select_diverse_pairs"
]

# ===== Utilities (uniq, no duplicates) =====

def _norm(s: pd.Series) -> pd.Series:
    rng = s.max() - s.min()
    return (s - s.min()) / (rng if rng else 1e-12)

def _to_set(v):
    if isinstance(v, (set, frozenset)): return frozenset(v)
    if isinstance(v, (list, tuple)):    return frozenset(v)
    if v is None or (isinstance(v, float) and np.isnan(v)): return frozenset()
    return frozenset([v])

def _jaccard(a, b) -> float:
    A, B = _to_set(a), _to_set(b)
    u = len(A | B)
    return 0.0 if u == 0 else len(A & B) / u

def assert_XI_JI_clean(df: pd.DataFrame):
    """Fail fast אם חסרות עמודות קריטיות או קיימות rec* לא חוקיות."""
    must = {'patient_num', 'age', 'risk'}
    missing = must - set(df.columns)
    if missing:
        raise KeyError(f"Missing required cols: {sorted(missing)}")
    bad_rec = [c for c in df.columns if c.startswith('rec') and c not in _REC_ALLOWED]
    if bad_rec:
        raise ValueError(f"Unexpected rec columns: {sorted(bad_rec)}. Allowed: {_REC_ALLOWED}")
   
def sanitize_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    • משאיר רק patient_num + SAFE_FEATURE_COLS
    • מוריד rec* לא חוקיות
    • ממלא חסרים ומוודא טיפוסים נומריים
    """
    if 'patient_num' not in df.columns:
        raise KeyError("DataFrame must contain 'patient_num'")

    # זריקת rec* לא חוקיות
    known_rec = [c for c in df.columns if c.startswith('rec')]
    bad_rec = [c for c in known_rec if c not in _REC_ALLOWED]
    out = df.drop(columns=bad_rec, errors='ignore').copy()

    # גיל/סיכון נומריים
    out['age']  = pd.to_numeric(out.get('age', 0), errors='coerce').fillna(0).astype(float)
    out['risk'] = pd.to_numeric(out.get('risk',0), errors='coerce').fillna(0).astype(float)

    # ודא שכל ה-rec קיימות ובטווח [0,1]
    for c in _REC_ALLOWED:
        if c not in out.columns:
            out[c] = 0.0
        else:
            out[c] = pd.to_numeric(out[c], errors='coerce').fillna(0).clip(0, 1).astype(float)

    return out[['patient_num'] + SAFE_FEATURE_COLS].copy()

def align_feature_columns_safe(df: pd.DataFrame, feature_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """מיישר ל-[patient_num]+feature_cols (ברירת מחדל: XI) וממלא חסרים ב-0."""
    cols = list(feature_cols) if feature_cols is not None else XI
    if 'patient_num' not in df.columns:
        raise KeyError("DataFrame must contain 'patient_num'")
    out = df.copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors='coerce').fillna(0.0) if c in out.columns else 0.0
    return out[['patient_num'] + cols].copy()

# תאימות לאחור
trim_to_features = align_feature_columns_safe

def _allowed(a: int, b: int,
             patient_counter: Counter, iter_counter: Counter,
             max_global: int, max_per_iter: int) -> bool:
    return (patient_counter[a] < max_global and patient_counter[b] < max_global and
            iter_counter[a]    < max_per_iter and iter_counter[b]    < max_per_iter)

def _group_key(rowlike, age_bin: float = 10, risk_bin: float = 3):
    """מפתח קבוצה לגיוון: איחוד rec + bins של הפרשי גיל/סיכון."""
    rec_i = _to_set(getattr(rowlike, 'rec_set_i', rowlike['rec_set_i']))
    rec_j = _to_set(getattr(rowlike, 'rec_set_j', rowlike['rec_set_j']))
    age_d = float(getattr(rowlike, 'age_diff',  rowlike['age_diff']))
    risk_d= float(getattr(rowlike, 'risk_diff', rowlike['risk_diff']))
    return (tuple(sorted(rec_i | rec_j)), int(age_d // age_bin), int(risk_d // risk_bin))

def _facility_embedding(pairs: pd.DataFrame) -> np.ndarray:
    """Embedding לזוג: אי־ודאות, גיל, סיכון, ג׳קארד."""
    rec_jacc = np.array([_jaccard(r.rec_set_i, r.rec_set_j) for r in pairs.itertuples(index=False)], dtype=float)
    emb = np.column_stack([
        1.0 - _norm(pairs['score_diff']),
        _norm(pairs['age_diff']),
        _norm(pairs['risk_diff']),
        _norm(rec_jacc),
    ])
    emb = emb / np.maximum(1e-12, np.sqrt((emb**2).sum(axis=1, keepdims=True)))
    return emb

def _build_tmp_df_xgb(model, df_train: pd.DataFrame, rec_weight_dict: Dict[str, float]):
    """מחזיר tmp (pid, age, risk, rec_set, sum_weights, score), dmat, tmp_orig."""
    assert_XI_JI_clean(df_train)
    # ניישר וננקה לעמודות הבטוחות
    base = sanitize_features_df(df_train)
    # rec_set + sum_weights
    rec_cols = [c for c in rec_weight_dict.keys() if c in base.columns]
    for c in rec_cols:
        base[c] = pd.to_numeric(base[c], errors='coerce').fillna(0.0)
    w_arr = np.array([rec_weight_dict[c] for c in rec_cols], dtype=np.float32)
    base['sum_weights'] = (base[rec_cols].values * w_arr).sum(axis=1) if rec_cols else 0.0
    base['rec_set'] = base[rec_cols].gt(0).apply(lambda r: frozenset(r.index[r]), axis=1) if rec_cols else tuple()
    # XGB margin scores
    dmat = xgb.DMatrix(base[XI].values, feature_names=[str(c) for c in XI])
    best_nt = getattr(model, "best_ntree_limit", 0) or 0
    base['score'] = np.asarray(_xgb_predict_raw(model, dmat, best_nt), dtype=float)
    keep = ['patient_num','age','risk','rec_set','sum_weights','score']
    return base[keep].copy(), dmat, base.copy()

def _build_tmp_df_ranknet(model: 'nn.Module', df_train: pd.DataFrame, rec_weight_dict: Dict[str, float]) -> pd.DataFrame:
    """טבלת בסיס עם ציוני RankNet + rec_set/sum_weights."""
    base = align_feature_columns_safe(df_train, XI)
    # rec_set + sum_weights
    rec_cols = [c for c in rec_weight_dict.keys() if c in df_train.columns]
    tmp = df_train[['patient_num','age','risk']].copy()
    for c in rec_cols:
        tmp[c] = pd.to_numeric(df_train[c], errors='coerce').fillna(0.0)
    w_arr = np.array([rec_weight_dict[c] for c in rec_cols], dtype=np.float32)
    tmp['sum_weights'] = (tmp[rec_cols].values * w_arr).sum(axis=1) if rec_cols else 0.0
    tmp['rec_set'] = tmp[rec_cols].gt(0).apply(lambda r: frozenset(r.index[r]), axis=1) if rec_cols else tuple()
    # ציוני RankNet
    score_df = pd.DataFrame(
        predict_ranking_scores(model, base[['patient_num'] + XI], "ranknet"),
        columns=['patient_num','score']
    )
    tmp = tmp.merge(score_df, on='patient_num', how='left')
    return tmp[['patient_num','age','risk','rec_set','sum_weights','score']].copy()

def _xgb_predict_raw(model_or_booster, dmat: "xgb.DMatrix", best_nt: Optional[int] = None) -> np.ndarray:
    """
    margin (output_margin=True); תומך גם ב-Booster ישיר וגם בעטיפת sklearn.
    אם best_nt>0 ישתמש ב-iteration_range.
    """
    booster = model_or_booster.get_booster() if hasattr(model_or_booster, "get_booster") else model_or_booster
    kwargs = dict(output_margin=True)
    if best_nt and best_nt > 0:
        # For modern XGBoost, iteration_range is used. ntree_limit is deprecated/removed.
        return booster.predict(dmat, iteration_range=(0, best_nt), **kwargs)
    return booster.predict(dmat, **kwargs)

def _xgb_predict_single_tree(booster: "xgb.Booster", dmat: "xgb.DMatrix", t: int) -> np.ndarray:
    """וקטור תרומת עץ יחיד (margin) עם תאימות לגרסאות ישנות."""
    # For modern XGBoost (>= 1.6), iteration_range is the way to get single-tree predictions.
    return booster.predict(dmat, iteration_range=(t, t+1), output_margin=True)

def _per_tree_matrix(model_or_booster, dmat: "xgb.DMatrix") -> np.ndarray:
    """מטריצה [T, N] של תרומת כל עץ ל-margin. עם fallback כשאין trees_to_dataframe."""
    booster = model_or_booster.get_booster() if hasattr(model_or_booster, 'get_booster') else model_or_booster
    try:
        T = int(booster.trees_to_dataframe()['Tree'].max() + 1)
    except Exception:
        T = getattr(model_or_booster, "best_ntree_limit", None) or getattr(booster, "best_ntree_limit", None) or 200

    if not T or T <= 0:
        return np.empty((0, dmat.num_row()))

    contribs = []
    for t in range(T):
        contribs.append(_xgb_predict_single_tree(booster, dmat, t))

    return np.vstack(contribs)

def _extract_rec_set_and_weight(row: pd.Series, rec_weight_dict: Dict[str, float]) -> Tuple[tuple, float]:
    """
    מחלץ rec_set (כ־tuple מסודר) וסכום משקולות ע"פ rec_weight_dict.
    תומך גם בשדות חלופיים: recommendations / recommendations_num אם קיימים.
    """
    recs = []
    for k in rec_weight_dict.keys():     # recX
        if k in row.index:
            try:
                if int(row[k]) == 1:
                    recs.append(k)
            except Exception:
                pass
    if not recs and 'recommendations' in row.index and isinstance(row['recommendations'], (list, tuple)):
        for r in row['recommendations']:
            rs = str(r).strip().lower()
            if rs in rec_weight_dict:
                recs.append(rs)
    if not recs and 'recommendations_num' in row.index and isinstance(row['recommendations_num'], (list, tuple)):
        for r in row['recommendations_num']:
            rs = str(r).strip().lower()
            if rs in rec_weight_dict:
                recs.append(rs)
            else:
                try:
                    rv = int(r); key = f"rec{rv}"
                    if key in rec_weight_dict:
                        recs.append(key)
                except Exception:
                    pass
    recs = tuple(sorted(set(recs)))
    w = float(sum(rec_weight_dict.get(r, 0.0) for r in recs))
    return recs, w

def _align_safe(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """מחזיר patient_num + cols; עמודות חסרות ימולאו ב-0."""
    if 'patient_num' not in df.columns:
        raise KeyError("DataFrame must contain 'patient_num'")
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            out[c] = 0.0
    return out[['patient_num'] + cols].copy()

def _score_patients_linear(model, base_df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """מחזיר DF עם [patient_num, score] עבור s = x·β + b; כולל fallback אם אין מימוש ייעודי."""
    X = base_df[cols].to_numpy(np.float64, copy=False)
    pids = base_df['patient_num'].to_numpy()
    try:
        from logistic_regression import score_patients_logistic
        scored = score_patients_logistic(model, base_df[['patient_num'] + cols])
        return pd.DataFrame(scored, columns=['patient_num', 'score'])
    except Exception:
        b = float(getattr(model, "intercept_", 0.0))
        w = np.asarray(getattr(model, "coef_", np.zeros((1, X.shape[1]), dtype=np.float64)), dtype=np.float64).ravel()
        return pd.DataFrame({'patient_num': pids, 'score': X @ w + b})

def _pairs_from_tmp(tmp: pd.DataFrame,
                    patient_counter: Counter,
                    iter_counter: Counter,
                    max_global: int,
                    max_per_iter: int,
                    min_score_diff: float) -> pd.DataFrame:
    """
    בונה את כל זוגות המטופלים עם חישוב הבדלי גיל/סיכון/ציון,
    מסנן לפי sum_weights>0, min_score_diff וקאפסים של חשיפות.
    """
    pairs = tmp.merge(tmp, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs = pairs[
        (pairs['sum_weights_i'] > 0) & (pairs['sum_weights_j'] > 0) &
        (pairs['score_diff'] >= min_score_diff) &
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']), int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    return pairs

def _select_exploit_explore_7030(df_sorted: pd.DataFrame,
                                 top_n: int,
                                 max_pairs_per_patient: int,
                                 rng: Optional[np.random.Generator] = None,
                                 rare_mask: Optional[pd.Series] = None) -> List[Tuple[int, int]]:
    """
    70% exploitation מהחלק העליון + 30% exploration (מועדף על קבוצות/מטופלים נדירים).
    מצפה ל־df_sorted שמכיל לפחות patient_num_i, patient_num_j.
    """
    rng = rng or np.random.default_rng(42)
    num_top = max(0, int(round(top_n * 0.7)))
    selected, per = [], defaultdict(int)

    # 70% - exploitation
    for r in df_sorted.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a, b)); per[a]+=1; per[b]+=1
        if len(selected) >= num_top:
            break

    if len(selected) >= top_n:
        return selected[:top_n]

    # 30% - exploration
    need = top_n - len(selected)
    rest = df_sorted.iloc[num_top:].copy()
    if rare_mask is not None and 'rare' not in rest.columns:
        rm = rare_mask.iloc[num_top:]
        rest = rest.assign(rare=rm.values)
        pool = rest[rest['rare']] if rest['rare'].any() else rest
    else:
        pool = rest

    if len(pool) > 0:
        pool = pool.sample(frac=1.0, random_state=rng.integers(0, 1e9))
        for r in pool.itertuples(index=False):
            a, b = int(r.patient_num_i), int(r.patient_num_j)
            if (a, b) in selected:
                continue
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a, b)); per[a]+=1; per[b]+=1
                need -= 1
            if need <= 0:
                break

    return selected[:top_n]

def _finalize_and_update_counters(selected: List[Tuple[int, int]],
                                  pairs_df: pd.DataFrame,
                                  patient_counter: Counter,
                                  iter_counter: Counter,
                                  group_counter: Counter,
                                  age_diff_thresh: float,
                                  risk_diff_thresh: float) -> Tuple[List[Tuple[int,int]], Counter, Counter, Counter]:
    """עדכון מונים + ספירת קבוצות גיוון לפי bins שסופקו."""
    for a, b in selected:
        patient_counter[a] += 1; patient_counter[b] += 1
        iter_counter[a] += 1;    iter_counter[b] += 1
        sub = pairs_df[(pairs_df['patient_num_i'] == a) & (pairs_df['patient_num_j'] == b)]
        if not sub.empty:
            row = sub.iloc[0]
            gk = _group_key(row, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh)
        else:
            gk = ((), 0, 0)
        group_counter[gk] += 1
    return selected, patient_counter, iter_counter, group_counter

# ======================== XGB ========================

def suggest_most_uncertain_pairs_xgb1 (
    model,
    patient_df: pd.DataFrame,
    rec_weight_dict: dict,
    top_n: int,
    min_score_diff: float = 0.02,
    age_diff_thresh: float = 5,
    risk_diff_thresh: float = 2,
    max_pairs_per_patient: int = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None,
    iter_counter: Counter | None = None,
    max_global: int = 4,
    max_per_iter: int = 2,
    # diversity group controls
    group_counter: Counter | None = None,
    max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_bonus_strength: float = 0.5,   # ← לשמירה על חתימה זהה ל-RankNet1 (לא בשימוש כאן)
):
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)

    # כל הזוגות + חישובים
    pairs = tmp[['patient_num','age','risk','sum_weights','score','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()

    # סינון ראשוני (קליני/ציונים/גיוון שימוש)
    pairs = pairs[
        (pairs['sum_weights_i'] > 0) & (pairs['sum_weights_j'] > 0) &
        (pairs['score_diff'] >= min_score_diff) &
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']), int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter),
                    axis=1)
    ]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    # Expected loss: p = sigmoid(s_i - s_j) על המרג'ין של XGB
    rows = []
    for r in pairs.itertuples(index=False):
        si, sj = float(r.score_i), float(r.score_j)
        p = expit(si - sj)
        l1 = -(np.log(max(p, 1e-12)))
        l0 = -(np.log(max(1-p, 1e-12)))
        exp_loss = p*l1 + (1-p)*l0
        worst = max(l1, l0)
        hybrid = (exp_loss + worst + 0.5*exp_loss)/2.0
        rows.append(((int(r.patient_num_i), int(r.patient_num_j)), hybrid))
    df_scores = pd.DataFrame(rows, columns=['pair','hybrid_score'])
    df_scores[['i','j']] = pd.DataFrame(df_scores['pair'].tolist(), index=df_scores.index)

    # ענישת קבוצות (גיוון)
    join_cols = ['patient_num_i','patient_num_j','rec_set_i','rec_set_j','age_diff','risk_diff']
    df_scores = df_scores.merge(
        pairs[join_cols].rename(columns={'patient_num_i':'i','patient_num_j':'j'}),
        on=['i','j'], how='left'
    )
    df_scores['group_key'] = df_scores.apply(
        lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1
    )
    df_scores['group_count'] = df_scores['group_key'].map(group_counter).fillna(0).astype(int)
    penalty = (df_scores['group_count'] / max_group_uses).clip(0, 1)
    df_scores['final_score'] = df_scores['hybrid_score'] * (1 - group_penalty_strength*penalty)

    # בחירה עם מגבלת זוגות-למטופל
    df_sorted = df_scores.sort_values('final_score', ascending=False)
    selected, per = [], defaultdict(int)
    for r in df_sorted.itertuples(index=False):
        a, b = int(r.i), int(r.j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
        if len(selected) >= top_n: break

    # עדכון קאונטרים
    for a,b in selected:
        patient_counter[a]+=1; patient_counter[b]+=1
        iter_counter[a]+=1;    iter_counter[b]+=1
        row = df_scores[(df_scores.i==a)&(df_scores.j==b)].iloc[0]
        group_counter[row.group_key]+=1

    return selected, patient_counter, iter_counter, group_counter

def suggest_most_uncertain_pairs_xgb2(
    model,
    patient_df: pd.DataFrame,
    rec_weight_dict: dict,
    top_n: int,
    *,
    min_score_diff: float = 0.02,
    age_diff_thresh: float = 5,
    risk_diff_thresh: float = 2,
    max_pairs_per_patient: int = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None,
    iter_counter: Counter | None = None,
    max_global: int = 4,
    max_per_iter: int = 2,
    group_counter: Counter | None = None,
    max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_bonus_strength: float = 0.5,   # שמור לתאימות; לא בשימוש ישיר כאן
    rng: np.random.Generator | None = None,
):
    """
    70% exploitation (highest final_score) + 30% exploration (מועדף על קבוצות נדירות),
    עם ענישת קבוצות קיימת ועדכוני קאונטרים על פי group_key אמיתי.
    """
    rng = rng or np.random.default_rng(42)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    # 1) tmp נקי + ציוני XGB (margin)
    tmp, _dmat, _orig = _build_tmp_df_xgb(model, df_train, rec_weight_dict)  # ['patient_num','age','risk','rec_set','sum_weights','score']

    # 2) כל הזוגות הרלוונטיים + פילטרים בסיסיים (כולל caps per-iter/global) 
    pairs = _pairs_from_tmp(
        tmp,
        patient_counter=patient_counter,
        iter_counter=iter_counter,
        max_global=max_global,
        max_per_iter=max_per_iter,
        min_score_diff=min_score_diff,
    )
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    # 3) ניקוד expected-loss (וקטורי) + "hybrid"
    diff = (pairs['score_i'] - pairs['score_j']).to_numpy(dtype=float)
    p    = expit(diff)
    eps  = 1e-12
    l1   = -np.log(np.clip(p, eps, 1 - eps))
    l0   = -np.log(np.clip(1 - p, eps, 1 - eps))
    exp_loss = p * l1 + (1 - p) * l0
    worst    = np.maximum(l1, l0)
    pairs['hybrid_score'] = (exp_loss + worst + 0.5 * exp_loss) / 2.0

    # 4) ענישת קבוצות (diversity) לפי bins שסופקו
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    used_frac            = (pairs['group_count'] / (max_group_uses or 1)).clip(0, 1)
    pairs['final_score'] = pairs['hybrid_score'] * (1 - group_penalty_strength * used_frac)

    # 5) מיון כלל המועמדים לפי final_score
    df_sorted = pairs.sort_values('final_score', ascending=False).reset_index(drop=True)

    # 6) 70/30 - exploitation מהטופ, exploration מודגש לקבוצות נדירות/מטופלים נדירים
    min_pc    = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat  = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = (df_sorted['group_count'] <= 1) | \
                df_sorted['patient_num_i'].isin(rare_pat) | \
                df_sorted['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(
        df_sorted, top_n=top_n, max_pairs_per_patient=max_pairs_per_patient,
        rng=rng, rare_mask=rare_mask
    )

    # 7) עדכון קאונטרים + group_counter (עם אותם bins בדיוק)
    return _finalize_and_update_counters(
        selected, df_sorted, patient_counter, iter_counter, group_counter,
        age_diff_thresh, risk_diff_thresh
    )

def suggest_most_uncertain_pairs_xgb3(
    model,
    patient_df: pd.DataFrame,
    rec_weight_dict: dict,
    top_n: int,
    *,
    min_score_diff: float = 0.1,
    age_diff_thresh: float = 5,
    risk_diff_thresh: float = 1,
    gamma_uncert: float = 0.5,
    num_mc: int = 30,
    subsample_rate: float = 0.6,
    max_pairs_per_patient: int = 5,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None,
    iter_counter: Counter | None = None,
    max_global: int = 4,
    max_per_iter: int = 2,
    # diversity
    max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_counter: Counter | None = None,
    group_age_bin: float = 10,
    group_risk_bin: float = 3,
):
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    per_tree = _per_tree_matrix(model, dmat)  # [T, N] 
    n_trees, _ = per_tree.shape

    best_nt = getattr(model, "best_ntree_limit", 0) or 0
    full_scores = _xgb_predict_raw(model, dmat, best_nt)  # margin

    rng = np.random.default_rng(42)
    k = max(1, int(round(subsample_rate * n_trees)))
    mc_preds = []
    for _ in range(num_mc):
        idx = rng.choice(n_trees, size=k, replace=False)
        mc_preds.append(per_tree[idx].sum(axis=0))
    mc_preds = np.vstack(mc_preds)  # [M, N]
    uncert = mc_preds.var(axis=0)

    pid = base['patient_num'].values
    sc_df = pd.DataFrame({'patient_num': pid, 'score': full_scores, 'uncertainty': uncert})
    tmp = tmp.drop(columns=['score']).merge(sc_df, on='patient_num', how='left')

    # ---- soft top-bias (K=100) rank map
    sc   = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(p): i for i,p in enumerate(sc['patient_num'].tolist(), start=1)}
    K    = 100

    # זוגות + סינון
    pairs = tmp[['patient_num','age','risk','sum_weights','score','uncertainty','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs['unc_sum']    = pairs['uncertainty_i'] + pairs['uncertainty_j']

    pairs = pairs[
        (pairs['sum_weights_i'] > 0) & (pairs['sum_weights_j'] > 0) &
        (pairs['score_diff'] >= min_score_diff) &
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']), int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    # base informativeness
    proximity   = (1 - _norm(pairs['score_diff']))
    uncertainty = _norm(pairs['unc_sum'])
    base_raw    = (1 - gamma_uncert) * proximity + gamma_uncert * uncertainty
    base_norm   = _norm(base_raw)

    # topness
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['combined'] = 0.6 * base_norm + 0.4 * topness

    # ענישת גיוון קבוצתי
    pairs['group_key']   = pairs.apply(
        lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1
    )
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['combined']   *= (1 - group_penalty_strength * (pairs['group_count'] / max_group_uses).clip(0,1))

    # בחירה עם caps לזוגות-למטופל
    pairs = pairs.sort_values('combined', ascending=False)
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    for a,b in selected:
        patient_counter[a]+=1; patient_counter[b]+=1
        iter_counter[a]+=1;    iter_counter[b]+=1
        try:
            gk = pairs.loc[(pairs['patient_num_i']==a)&(pairs['patient_num_j']==b),'group_key'].iloc[0]
        except IndexError:
            gk = ((),0,0)
        group_counter[gk]+=1

    return selected, patient_counter, iter_counter, group_counter

# ============================ XGB-3 (7030) =============================
def suggest_most_uncertain_pairs_xgb3_7030(
    model,
    patient_df: pd.DataFrame,
    rec_weight_dict: dict,
    top_n: int,
    *,
    min_score_diff: float = 0.1,
    age_diff_thresh: float = 5,
    risk_diff_thresh: float = 1,
    gamma_uncert: float = 0.5,
    num_mc: int = 30,
    subsample_rate: float = 0.6,
    max_pairs_per_patient: int = 5,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None,
    iter_counter: Counter | None = None,
    max_global: int = 4,
    max_per_iter: int = 2,
    max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_counter: Counter | None = None,
    group_age_bin: float = 10,
    group_risk_bin: float = 3,
):
    rng = np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    per_tree = _per_tree_matrix(model, dmat)
    n_trees, _ = per_tree.shape

    best_nt    = getattr(model, "best_ntree_limit", 0) or 0
    full_scores= _xgb_predict_raw(model, dmat, best_nt)

    k = max(1, int(round(subsample_rate * n_trees)))
    mc_preds = []
    for _ in range(num_mc):
        idx = rng.choice(n_trees, size=k, replace=False)
        mc_preds.append(per_tree[idx].sum(axis=0))
    mc_preds = np.vstack(mc_preds)
    uncert   = mc_preds.var(axis=0)

    pid  = base['patient_num'].values
    sc_df= pd.DataFrame({'patient_num': pid, 'score': full_scores, 'uncertainty': uncert})
    tmp  = tmp.drop(columns=['score']).merge(sc_df, on='patient_num', how='left')

    # rank map (K=100)
    sc   = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(p): i for i,p in enumerate(sc['patient_num'].tolist(), start=1)}
    K    = 100

    # pairs + filters
    pairs = tmp[['patient_num','age','risk','sum_weights','score','uncertainty','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs['unc_sum']    = pairs['uncertainty_i'] + pairs['uncertainty_j']

    pairs = pairs[
        (pairs['sum_weights_i'] > 0) & (pairs['sum_weights_j'] > 0) &
        (pairs['score_diff'] >= min_score_diff) &
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']), int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    # base informativeness
    proximity   = (1 - _norm(pairs['score_diff']))
    uncertainty = _norm(pairs['unc_sum'])
    base_raw    = (1 - gamma_uncert) * proximity + gamma_uncert * uncertainty
    base_norm   = _norm(base_raw)

    # soft topness
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['combined'] = 0.6 * base_norm + 0.4 * topness

    # diversity penalty
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['combined']   *= (1 - group_penalty_strength * (pairs['group_count'] / max_group_uses).clip(0,1))

    df_sorted = pairs.sort_values('combined', ascending=False).reset_index(drop=True)

    # 70/30 exploit/explore
    min_pc   = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask= ((df_sorted['group_count'] <= 1) |
                df_sorted['patient_num_i'].isin(rare_pat) |
                df_sorted['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, df_sorted, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)


def suggest_most_uncertain_pairs_xgb4(
    model,
    patient_df: pd.DataFrame,
    rec_weight_dict: dict,
    top_n: int,
    *,
    min_score_diff: float = 0.1,
    age_diff_thresh: float = 5,
    risk_diff_thresh: float = 1,
    gamma_uncert: float = 0.5,
    num_mc: int = 10,            # committee_size
    max_pairs_per_patient: int = 5,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None,
    iter_counter: Counter | None = None,
    max_global: int = 4,
    max_per_iter: int = 2,
    # diversity
    max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_counter: Counter | None = None,
    group_age_bin: float = 10,
    group_risk_bin: float = 3,
    rng: np.random.Generator | None = None,
):
    """QBC-on-Trees + 70/30 - עם soft top-bias (K=100)."""
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    per_tree = _per_tree_matrix(model, dmat)  # [T, N]
    n_trees, _ = per_tree.shape

    # ועדה: כל חבר = תת-קבוצת עצים → margin
    trees_per_member = 0.6
    k = max(1, int(round(trees_per_member * n_trees)))
    committee = []
    for _ in range(num_mc):
        idx = rng.choice(n_trees, size=k, replace=False)
        committee.append(per_tree[idx].sum(axis=0))
    committee = np.vstack(committee)              # [C, N]
    mean_scores = committee.mean(axis=0)
    variance    = committee.var(axis=0)

    pid = base['patient_num'].values
    sc_df = pd.DataFrame({'patient_num': pid, 'score': mean_scores, 'uncertainty': variance})
    tmp = tmp.drop(columns=['score']).merge(sc_df, on='patient_num', how='left')

    # rank map (K=100)
    sc   = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(p): i for i,p in enumerate(sc['patient_num'].tolist(), start=1)}
    K    = 100

    # זוגות + סינון
    pairs = tmp[['patient_num','age','risk','sum_weights','score','uncertainty','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs['unc_sum']    = pairs['uncertainty_i'] + pairs['uncertainty_j']

    pairs = pairs[
        (pairs['sum_weights_i'] > 0) & (pairs['sum_weights_j'] > 0) &
        (pairs['score_diff'] >= min_score_diff) &
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']), int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    # base + topness
    proximity   = (1 - _norm(pairs['score_diff']))
    uncertainty = _norm(pairs['unc_sum'])
    base_raw    = (1 - gamma_uncert) * proximity + gamma_uncert * uncertainty
    base_norm   = _norm(base_raw)

    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['combined'] = 0.6 * base_norm + 0.4 * topness

    # ענישת גיוון קבוצתי
    pairs['group_key']   = pairs.apply(
        lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1
    )
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['combined']   *= (1 - group_penalty_strength * (pairs['group_count'] / max_group_uses).clip(0,1))

    # 70/30 exploit/explore
    pairs = pairs.sort_values('combined', ascending=False)
    top_cut = max(1, int(round(top_n * 0.7)))

    selected, per = [], defaultdict(int)
    # exploitation
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
        if len(selected) >= top_cut: break

    # exploration – קבוצות נדירות
    if len(selected) < top_n:
        need = top_n - len(selected)
        under = pairs[pairs['group_count'] <= 1]
        under = under.sample(frac=1.0, random_state=rng.integers(0,1e9)) if not under.empty else pairs
        for r in under.itertuples(index=False):
            a, b = int(r.patient_num_i), int(r.patient_num_j)
            if (a,b) in selected: continue
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a,b)); per[a]+=1; per[b]+=1
                need -= 1
            if need <= 0: break

    # עדכון קאונטרים
    for a,b in selected:
        patient_counter[a]+=1; patient_counter[b]+=1
        iter_counter[a]+=1;    iter_counter[b]+=1
        try:
            gk = pairs.loc[(pairs['patient_num_i']==a)&(pairs['patient_num_j']==b),'group_key'].iloc[0]
        except IndexError:
            gk = ((),0,0)
        group_counter[gk]+=1

    return selected, patient_counter, iter_counter, group_counter

def _topk_fill_more_pairs(sc: pd.DataFrame,
                          selected: list[tuple[int,int]],
                          per: dict[int,int],
                          top_n: int,
                          max_pairs_per_patient: int,
                          *,
                          patient_counter: Counter,
                          iter_counter: Counter,
                          max_global: int,
                          max_per_iter: int,
                          K: int,
                          rank: dict[int,int],
                          min_score_diff: float,
                          max_score_diff: float,
                          group_counter: Counter,
                          max_group_uses: int,
                          group_penalty_strength: float,
                          group_age_bin: float,
                          group_risk_bin: float,
                          relax_min: bool = False) -> tuple[list[tuple[int,int]], pd.DataFrame]:
    """
    משלים זוגות ללא אילוץ Top-K בלבד; אם relax_min=True נרכֵּך גם את min_score_diff (פי 0.5).
    שומר על אותה נוסחת ניקוד וענישה קבוצתית.
    """
    msd = min_score_diff * (0.5 if relax_min else 1.0)

    pool = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, msd)
    if pool.empty:
        return selected, pool

    # אין אילוץ top_ids, אך נשמר אותו ראנק/bonus (מי שלא ב-Top-K יקבל bonus=0 או שלילי קליפד)
    pool = pool[(pool['score_diff'] <= (max_score_diff if not relax_min else max_score_diff * 1.25))]
    if pool.empty:
        return selected, pool

    pool['top_bonus'] = (
        (K + 1 - pd.Series(pool['patient_num_i']).map(rank).clip(1, K + 1)) +
        (K + 1 - pd.Series(pool['patient_num_j']).map(rank).clip(1, K + 1))
    )
    pool['score_sel'] = 0.6 * (1 - _norm(pool['score_diff'])) + 0.4 * _norm(pool['top_bonus'])

    pool['group_key']   = pool.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pool['group_count'] = pool['group_key'].map(group_counter).fillna(0).astype(int)
    pool['score_sel']  *= (1 - group_penalty_strength * (pool['group_count']/(max_group_uses or 1)).clip(0,1))

    pool = pool.sort_values('score_sel', ascending=False)

    chosen = set(selected)
    for r in pool.itertuples(index=False):
        if len(selected) >= top_n:
            break
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if (a, b) in chosen:
            continue
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a, b))
            chosen.add((a, b))
            per[a] += 1; per[b] += 1

    return selected, pool

def suggest_most_uncertain_pairs_xgb5_topk(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 100, min_score_diff: float = 0.02, max_score_diff: float = 0.35,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    tmp, _dmat, _orig = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp.copy().sort_values('score', ascending=False).reset_index(drop=True)
    top_ids = set(sc.head(K)['patient_num'].tolist())
    rank    = {pid: idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    pairs = pairs[(pairs['score_diff'] <= max_score_diff) &
                  (pairs['patient_num_i'].isin(top_ids) | pairs['patient_num_j'].isin(top_ids))]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    pairs['top_bonus'] = (
        (K + 1 - pd.Series(pairs['patient_num_i']).map(rank).clip(1, K + 1)) +
        (K + 1 - pd.Series(pairs['patient_num_j']).map(rank).clip(1, K + 1))
    )
    pairs['score_sel'] = 0.6 * (1 - _norm(pairs['score_diff'])) + 0.4 * _norm(pairs['top_bonus'])

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a, b))
            per[a] += 1; per[b] += 1
            if len(selected) >= top_n: break

    if len(selected) < top_n:
        selected, _ = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=False
        )
    if len(selected) < top_n:
        selected, _ = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=True
        )

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

def _topk_relaxed_7030_from_tmp(tmp: pd.DataFrame,
                                top_n: int,
                                *,
                                K: int,
                                min_score_diff: float,
                                max_score_diff: float,
                                max_pairs_per_patient: int,
                                patient_counter: Counter,
                                iter_counter: Counter,
                                max_global: int,
                                max_per_iter: int,
                                group_counter: Counter,
                                group_age_bin: float,
                                group_risk_bin: float,
                                max_group_uses: int,
                                group_penalty_strength: float,
                                rng: np.random.Generator | None = None):
    rng = rng or np.random.default_rng(123)

    sc = tmp.sort_values('score', ascending=False).reset_index(drop=True)
    rank = {pid: idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}
    N = len(sc)

    last_sorted = None
    # backoff: נגדיל K, נוריד min_score_diff, נרכך אילוץ Top-K
    for step in range(6):
        cur_K   = min(N, int(K * (2**step)))
        cur_min = max(0.0, min_score_diff * (0.5**step))
        cur_max = max_score_diff * (1.5**step)

        pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, cur_min)
        if pairs.empty:
            continue

        if step < 3:
            top_ids = set(sc.head(cur_K)['patient_num'].tolist())
            pairs = pairs[(pairs['patient_num_i'].isin(top_ids)) | (pairs['patient_num_j'].isin(top_ids))]
            if pairs.empty:
                continue

        pairs = pairs[pairs['score_diff'] <= cur_max]
        if pairs.empty:
            continue

        # ניקוד
        pairs['top_bonus'] = (
            (cur_K + 1 - pd.Series(pairs['patient_num_i']).map(rank).clip(1, cur_K + 1).fillna(1)) +
            (cur_K + 1 - pd.Series(pairs['patient_num_j']).map(rank).clip(1, cur_K + 1).fillna(1))
        )
        pairs['score_sel'] = 0.6 * (1 - _norm(pairs['score_diff'])) + 0.4 * _norm(pairs['top_bonus'])

        # ענישת group
        pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
        pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
        pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

        df_sorted = pairs.sort_values('score_sel', ascending=False).reset_index(drop=True)
        last_sorted = df_sorted

        # 70/30 – חקירה מועדפת לקבוצות/מטופלים נדירים
        min_pc   = min(patient_counter.values()) if len(patient_counter) > 0 else 0
        rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
        rare_mask = ((df_sorted['group_count'] <= 1) |
                     df_sorted['patient_num_i'].isin(rare_pat) |
                     df_sorted['patient_num_j'].isin(rare_pat))

        selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)
        if len(selected) >= top_n:
            return _finalize_and_update_counters(selected, df_sorted, patient_counter, iter_counter, group_counter,
                                                 group_age_bin, group_risk_bin)

    # אם עדיין חסר – ננסה להשלים מה-last_sorted (אם יש)
    if last_sorted is not None:
        selected = _select_exploit_explore_7030(last_sorted, top_n, max_pairs_per_patient, rng, None)
        return _finalize_and_update_counters(selected, last_sorted, patient_counter, iter_counter, group_counter,
                                             group_age_bin, group_risk_bin)

    return [], patient_counter, iter_counter, group_counter

def suggest_most_uncertain_pairs_xgb5_topk_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 100, min_score_diff: float = 0.02, max_score_diff: float = 0.35,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    tmp, _dmat, _orig = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp.copy().sort_values('score', ascending=False).reset_index(drop=True)
    top_ids = set(sc.head(K)['patient_num'].tolist())
    rank    = {pid: idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    pairs = pairs[(pairs['score_diff'] <= max_score_diff) &
                  (pairs['patient_num_i'].isin(top_ids) | pairs['patient_num_j'].isin(top_ids))]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    pairs['top_bonus'] = (
        (K + 1 - pd.Series(pairs['patient_num_i']).map(rank).clip(1, K + 1)) +
        (K + 1 - pd.Series(pairs['patient_num_j']).map(rank).clip(1, K + 1))
    )
    pairs['score_sel'] = 0.6 * (1 - _norm(pairs['score_diff'])) + 0.4 * _norm(pairs['top_bonus'])

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    df_sorted = pairs.sort_values('score_sel', ascending=False).reset_index(drop=True)

    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = (df_sorted['group_count'] <= 1) | df_sorted['patient_num_i'].isin(rare_pat) | df_sorted['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)

    per = defaultdict(int)
    for a,b in selected: per[a]+=1; per[b]+=1
    union_df = [df_sorted]

    if len(selected) < top_n:
        selected, pool1 = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=False
        ); 
        if pool1 is not None and not pool1.empty: union_df.append(pool1)

    if len(selected) < top_n:
        selected, pool2 = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=True
        )
        if pool2 is not None and not pool2.empty: union_df.append(pool2)

    pairs_for_finalize = pd.concat(union_df, axis=0, ignore_index=True)
    return _finalize_and_update_counters(selected, pairs_for_finalize, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

def suggest_most_uncertain_pairs_xgb6_shap(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_score_diff: float = 0.40,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp, dmat, _orig = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    booster = model.get_booster() if hasattr(model, 'get_booster') else model
    contribs = booster.predict(dmat, pred_contribs=True)
    if contribs.ndim != 2:
        contribs = np.asarray(contribs).reshape(-1, 1)
    contribs = contribs[:, :-1] if contribs.shape[1] > 1 else contribs

    sc = tmp.copy(); sc['idx'] = np.arange(len(sc))
    norms = np.maximum(1e-12, np.sqrt((contribs**2).sum(axis=1)))

    # rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(p): i for i,p in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter
    pairs = pairs[(pairs['score_diff'] <= max_score_diff)]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    v_i = contribs[pairs['idx_i'].values]
    v_j = contribs[pairs['idx_j'].values]
    cos = (v_i * v_j).sum(axis=1) / (norms[pairs['idx_i'].values] * norms[pairs['idx_j'].values])
    cos = np.clip(cos, -1, 1)
    dis = 1 - cos

    base_raw  = 0.6 * _norm(dis) + 0.4 * (1 - _norm(pairs['score_diff']))
    base_norm = _norm(base_raw)

    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['score_sel'] = 0.6 * base_norm + 0.4 * topness

    # bins + penalty
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count'] / (max_group_uses or 1)).clip(0, 1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a, b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

def suggest_most_uncertain_pairs_xgb6_shap_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_score_diff: float = 0.40,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp, dmat, _orig = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    booster = model.get_booster() if hasattr(model, 'get_booster') else model
    contribs = booster.predict(dmat, pred_contribs=True)
    if contribs.ndim != 2:
        contribs = np.asarray(contribs).reshape(-1, 1)
    contribs = contribs[:, :-1] if contribs.shape[1] > 1 else contribs

    sc = tmp.copy(); sc['idx'] = np.arange(len(sc))
    norms = np.maximum(1e-12, np.sqrt((contribs**2).sum(axis=1)))

    # rank map
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(p): i for i,p in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter
    pairs = pairs[(pairs['score_diff'] <= max_score_diff)]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    v_i = contribs[pairs['idx_i'].values]
    v_j = contribs[pairs['idx_j'].values]
    cos = (v_i * v_j).sum(axis=1) / (norms[pairs['idx_i'].values] * norms[pairs['idx_j'].values])
    cos = np.clip(cos, -1, 1)
    dis = 1 - cos

    base_raw  = 0.6 * _norm(dis) + 0.4 * (1 - _norm(pairs['score_diff']))
    base_norm = _norm(base_raw)

    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['score_sel'] = (0.6 * base_norm + 0.4 * topness)
    pairs = pairs.sort_values('score_sel', ascending=False).reset_index(drop=True)

    # bins + penalty
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count'] / (max_group_uses or 1)).clip(0, 1))

    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = (pairs['group_count'] <= 1) | (pairs['patient_num_i'].isin(rare_pat)) | (pairs['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

def suggest_most_uncertain_pairs_xgb7_facility(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, candidate_pool: int = 2000, min_score_diff: float = 0.02,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    tmp, _d, _o = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    # rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(p): i for i,p in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100

    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    pairs['prio'] = (1 - _norm(pairs['score_diff']))
    pairs = pairs.sort_values('prio', ascending=False).head(candidate_pool).copy()

    # bins + penalty
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pen = ((pairs['group_count'] / (max_group_uses or 1)).clip(0, 1)).to_numpy()

    # soft topness per pair
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj)).to_numpy()

    emb = _facility_embedding(pairs)
    sim = emb @ emb.T

    order = np.argsort(-sim.sum(axis=1))
    selected_idx, covered = [], np.zeros(sim.shape[0])
    per = defaultdict(int)
    for idx in order:
        i, j = int(pairs.iloc[idx].patient_num_i), int(pairs.iloc[idx].patient_num_j)
        if per[i] >= max_pairs_per_patient or per[j] >= max_pairs_per_patient:
            continue
        gain = np.maximum(0, sim[:, idx] - covered).sum()
        # inject top-bias (40% as multiplicative boost)
        gain *= (1 + 0.4 * topness[idx])
        # group penalty
        gain *= (1 - group_penalty_strength * pen[idx])
        if gain <= 0:
            continue
        selected_idx.append(idx)
        covered = np.maximum(covered, sim[:, idx])
        per[i]+=1; per[j]+=1
        if len(selected_idx) >= top_n: 
            break

    selected = [(int(pairs.iloc[t].patient_num_i), int(pairs.iloc[t].patient_num_j)) for t in selected_idx]
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

def suggest_most_uncertain_pairs_xgb7_facility_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, candidate_pool: int = 2000, min_score_diff: float = 0.02,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    # Build temp df + ranking map (for topness, K=100)
    tmp, _d, _o = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(p): i for i,p in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100

    # Candidate pairs + basic pruning
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    # PRIORITIZE by proximity, then trim to candidate_pool BEFORE any NxN ops
    pairs['prio'] = (1 - _norm(pairs['score_diff']))
    pairs = pairs.sort_values('prio', ascending=False).head(candidate_pool).copy().reset_index(drop=True)

    # Group bins + counts + penalty
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pen = ((pairs['group_count'] / (max_group_uses or 1)).clip(0, 1)).to_numpy()

    # Soft "topness" bonus on the pruned pool
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj)).to_numpy()

    # Facility embedding/similarity on the pruned pool (keeps memory O(candidate_pool^2))
    emb = _facility_embedding(pairs)
    sim = emb @ emb.T
    centrality = sim.sum(axis=1)

    # Combine (60% facility-centrality, 40% top-bias) and apply group penalty
    score_sel = 0.6 * _norm(centrality) + 0.4 * topness
    pairs = pairs.assign(score_sel=score_sel * (1 - group_penalty_strength * pen))
    pairs = pairs.sort_values('score_sel', ascending=False).reset_index(drop=True)

    # 70/30 exploit/explore split
    min_pc   = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = ((pairs['group_count'] <= 1) |
                 pairs['patient_num_i'].isin(rare_pat) |
                 pairs['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

def suggest_most_uncertain_pairs_xgb8_stability(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, num_trials: int = 20, tree_keep: float = 0.7,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    tmp, dmat, _o = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp.copy()

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    per_tree = _per_tree_matrix(model, dmat)
    T, _N = per_tree.shape
    pid_to_pos = {pid: i for i, pid in enumerate(sc['patient_num'].values)}
    base_margin = sc.set_index('patient_num')['score']

    flips = np.zeros(len(pairs), dtype=float)
    for _ in range(num_trials):
        keep = rng.random(T) < tree_keep
        if not keep.any():
            keep[rng.integers(0, T)] = True
        contrib = per_tree[keep].sum(axis=0)
        si = contrib[[pid_to_pos[int(x)] for x in pairs['patient_num_i'].values]]
        sj = contrib[[pid_to_pos[int(x)] for x in pairs['patient_num_j'].values]]
        base_diff = (
            base_margin.loc[pairs['patient_num_i']].to_numpy() -
            base_margin.loc[pairs['patient_num_j']].to_numpy()
        )
        flips += (np.sign(si - sj) != np.sign(base_diff)).astype(float)

    pairs['flip_rate'] = flips / float(num_trials)

    # rank map + topness
    sc_rank = sc[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(p): i for i,p in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100
    base_norm = _norm(pairs['flip_rate'])
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['score_sel'] = 0.6 * base_norm + 0.4 * topness

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count'] / (max_group_uses or 1)).clip(0, 1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a, b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: 
                break

    return _finalize_and_update_counters(
        selected, pairs, patient_counter, iter_counter, group_counter,
        age_diff_thresh, risk_diff_thresh
    )

def suggest_most_uncertain_pairs_xgb8_stability_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, num_trials: int = 20, tree_keep: float = 0.7,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    tmp, dmat, _o = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp.copy()

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    per_tree = _per_tree_matrix(model, dmat)
    T, _N = per_tree.shape
    pid_to_pos = {pid: i for i, pid in enumerate(sc['patient_num'].values)}
    base_margin = sc.set_index('patient_num')['score']

    flips = np.zeros(len(pairs), dtype=float)
    for _ in range(num_trials):
        keep = rng.random(T) < tree_keep
        if not keep.any():
            keep[rng.integers(0, T)] = True
        contrib = per_tree[keep].sum(axis=0)
        si = contrib[[pid_to_pos[int(x)] for x in pairs['patient_num_i'].values]]
        sj = contrib[[pid_to_pos[int(x)] for x in pairs['patient_num_j'].values]]
        base_diff = (
            base_margin.loc[pairs['patient_num_i']].to_numpy() -
            base_margin.loc[pairs['patient_num_j']].to_numpy()
        )
        flips += (np.sign(si - sj) != np.sign(base_diff)).astype(float)

    pairs['flip_rate'] = flips / float(num_trials)

    # rank map + topness
    sc_rank = sc[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(p): i for i,p in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100
    base_norm = _norm(pairs['flip_rate'])
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    df_sorted = pairs.assign(score_sel=(0.6 * base_norm + 0.4 * topness)).sort_values('score_sel', ascending=False).reset_index(drop=True)

    # FIX: bins + penalty (נשאר)
    df_sorted['group_key']   = df_sorted.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    df_sorted['group_count'] = df_sorted['group_key'].map(group_counter).fillna(0).astype(int)
    df_sorted['score_sel']  *= (1 - group_penalty_strength * (df_sorted['group_count'] / (max_group_uses or 1)).clip(0, 1))

    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask_sorted = ((df_sorted['group_count'] <= 1) |
                        df_sorted['patient_num_i'].isin(rare_pat) |
                        df_sorted['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask_sorted)
    return _finalize_and_update_counters(selected, df_sorted, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

def suggest_most_uncertain_pairs_xgb9_stratified(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.0,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    tmp, _d, _o = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    # ניקוד פנימי לקבוצה
    rec_div = []
    for r in pairs.itertuples(index=False):
        rec_div.append(_jaccard(r.rec_set_i, r.rec_set_j))
    pairs['inner'] = 0.5*(1 - _norm(pairs['score_diff'])) + 0.3*_norm(pairs['sum_weights_i'] + pairs['sum_weights_j']) + 0.2*_norm(pd.Series(rec_div))

    # soft topness (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(p): i for i,p in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['inner_top'] = 0.6 * _norm(pairs['inner']) + 0.4 * topness
    pairs['group_key'] = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)

    # חלוקת מכסות שווה לכל קבוצה נוכחת
    groups = list(pairs['group_key'].value_counts().index)
    if not groups:
        return [], patient_counter, iter_counter, group_counter

    q = max(1, int(math.ceil(top_n / float(len(groups)))))

    selected, per = [], defaultdict(int)
    for g in groups:
        sub = pairs[pairs['group_key'] == g].sort_values('inner_top', ascending=False)
        cnt = 0
        for r in sub.itertuples(index=False):
            a, b = int(r.patient_num_i), int(r.patient_num_j)
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a, b)); per[a]+=1; per[b]+=1; cnt += 1
                if cnt >= q or len(selected) >= top_n:
                    break
        if len(selected) >= top_n:
            break

    return _finalize_and_update_counters(selected[:top_n], pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)

def _pair_embedding_for_dpp(pairs: pd.DataFrame) -> np.ndarray:
    """Embedding לזוגות: uncertainty, clinical, age, risk, rec-jaccard."""
    # uncertainty ~ 1 - norm(score_diff)
    u = 1 - _norm(pairs['score_diff'])
    clin = _norm(pairs['sum_weights_i'] + pairs['sum_weights_j'])
    rec_jacc = []
    for r in pairs.itertuples(index=False):
        rec_jacc.append(_jaccard(r.rec_set_i, r.rec_set_j))
    emb = np.column_stack([
        u,
        clin,
        _norm(pairs['age_diff']),
        _norm(pairs['risk_diff']),
        _norm(pd.Series(rec_jacc)),
    ])
    # L2 normalize per row
    emb = emb / np.maximum(1e-12, np.sqrt((emb**2).sum(axis=1, keepdims=True)))
    return emb

def _dpp_greedy_map(emb: np.ndarray, weights: np.ndarray, k: int, rng: Optional[np.random.Generator] = None) -> List[int]:
    """DPP Greedy (Linear kernel approximation).
    בוחרים רצף פריטים מקסימי-אורתוגונליים ע"י גרם-שמידט.
    """
    rng = rng or np.random.default_rng(42)
    V = emb * weights.reshape(-1, 1)
    N, D = V.shape
    selected: List[int] = []
    used = np.zeros(N, dtype=bool)
    U: List[np.ndarray] = []  # basis vectors

    # precompute norms
    def residual_norm_sq(v: np.ndarray) -> float:
        if not U:
            return float(np.dot(v, v))
        proj = sum((np.dot(v, u) * u for u in U))
        r = v - proj
        return float(np.dot(r, r))

    # greedy
    for _ in range(min(k, N)):
        best_idx, best_gain = -1, -1.0
        for i in range(N):
            if used[i]:
                continue
            gain = residual_norm_sq(V[i])
            if gain > best_gain:
                best_gain, best_idx = gain, i
        if best_idx < 0 or best_gain <= 1e-12:
            break
        # update basis (normalize residual)
        v = V[best_idx]
        for u in U:
            v = v - np.dot(v, u) * u
        n = np.linalg.norm(v) + 1e-12
        U.append(v / n)
        used[best_idx] = True
        selected.append(best_idx)

    return selected

def _dpp_relaxed_from_pairs(pairs: pd.DataFrame, top_n: int,
                            group_counter: Counter, max_group_uses: int,
                            group_penalty_strength: float, group_bonus_strength: float,
                            group_age_bin: float, group_risk_bin: float,
                            max_pairs_per_patient: int, rng=None):
    rng = rng or np.random.default_rng(123)
    if pairs.empty:
        return []

    emb  = _pair_embedding_for_dpp(pairs)
    unc  = pd.Series(1 - _norm(pairs['score_diff']), index=pairs.index)
    clin = pd.Series(_norm(pairs['sum_weights_i'] + pairs['sum_weights_j']), index=pairs.index)

    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    used_frac = (pairs['group_count'] / (max_group_uses or 1)).clip(0, 1).to_numpy()
    penalty   = (1 - group_penalty_strength * used_frac)
    bonus     = (1 + group_bonus_strength * (1 - used_frac))

    weights = (0.6*unc + 0.4*clin).to_numpy() * penalty * bonus
    k = max(top_n*3, min(len(pairs), 30))
    idxs = _dpp_greedy_map(emb, weights, k, rng)
    cand = pairs.iloc[idxs].copy()

    cand = cand.assign(score_sel=(0.6*unc.loc[cand.index].to_numpy() + 0.4*clin.loc[cand.index].to_numpy()))
    cand = cand.sort_values('score_sel', ascending=False)

    # בחירה תחת caps
    selected, per = [], defaultdict(int)
    for r in cand.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    # השלמה אם חסר – מהבריכה הכללית לפי score_sel
    if len(selected) < top_n:
        others = pairs.drop(index=cand.index, errors='ignore').copy()
        others = others.assign(score_sel=(0.6*unc.loc[others.index] + 0.4*clin.loc[others.index]))
        others = others.sort_values('score_sel', ascending=False)
        need = top_n - len(selected)
        for r in others.itertuples(index=False):
            a, b = int(r.patient_num_i), int(r.patient_num_j)
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a,b)); per[a]+=1; per[b]+=1
                need -= 1
                if need <= 0: break

    return selected

def _dpp_relaxed_driver(build_tmp_fn, model, df_train, rec_weight_dict, top_n,
                        *, min_score_diff=0.02, backoff_loops=5,
                        patient_counter=None, iter_counter=None,
                        max_global=4, max_per_iter=2,
                        max_pairs_per_patient=3, age_diff_thresh=5, risk_diff_thresh=2,
                        group_counter=None, max_group_uses=3,
                        group_penalty_strength=0.3, group_bonus_strength=0.5,
                        group_age_bin=10, group_risk_bin=3, rng=None):
    rng = rng or np.random.default_rng(123)
    df_train = df_train if df_train is not None else patient_df
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp = build_tmp_fn(model, df_train, rec_weight_dict)[0]  # לוגיסטי/XGB מחזירים tuple
    last_pairs = None
    for step in range(backoff_loops):
        cur_min = max(0.0, min_score_diff * (0.5**step))
        pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, cur_min)
        if pairs.empty:
            continue

        selected = _dpp_relaxed_from_pairs(
            pairs, top_n,
            group_counter, max_group_uses,
            group_penalty_strength, group_bonus_strength,
            age_diff_thresh, risk_diff_thresh,
            max_pairs_per_patient, rng
        )
        last_pairs = pairs
        if len(selected) >= top_n:
            return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                                 age_diff_thresh, risk_diff_thresh)

    # אם אחרי כל ה־backoff עדיין חסר – נבחר סתם את ה־top לפי (0.6*unc+0.4*clin)
    if last_pairs is not None:
        pairs = last_pairs.copy()
        unc  = 1 - _norm(pairs['score_diff'])
        clin = _norm(pairs['sum_weights_i'] + pairs['sum_weights_j'])
        pairs = pairs.assign(score_sel=(0.6*unc + 0.4*clin)).sort_values('score_sel', ascending=False)
        selected, per = [], defaultdict(int)
        for r in pairs.itertuples(index=False):
            a, b = int(r.patient_num_i), int(r.patient_num_j)
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a,b)); per[a]+=1; per[b]+=1
                if len(selected) >= top_n: break
        return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                             age_diff_thresh, risk_diff_thresh)

    return [], patient_counter or Counter(), iter_counter or Counter(), group_counter or Counter()

def _dpp_core_select(pairs: pd.DataFrame,
                     top_n: int,
                     *,
                     group_counter: Counter,
                     max_group_uses: int,
                     group_penalty_strength: float,
                     group_bonus_strength: float,
                     group_age_bin: float,
                     group_risk_bin: float,
                     max_pairs_per_patient: int,
                     rng: np.random.Generator | None = None) -> tuple[list[tuple[int,int]], pd.DataFrame, pd.DataFrame]:
    """DPP Greedy + דירוג; מחזיר (נבחרים, מועמדי DPP-ממוינים, שאר הזוגות ממוין)."""
    rng = rng or np.random.default_rng(123)
    if pairs.empty:
        return [], pairs, pairs

    emb  = _pair_embedding_for_dpp(pairs)
    unc  = pd.Series(1 - _norm(pairs['score_diff']), index=pairs.index)
    clin = pd.Series(_norm(pairs['sum_weights_i'] + pairs['sum_weights_j']), index=pairs.index)
    weights = (0.6*unc + 0.4*clin).to_numpy()

    # ענישה/בונוס קבוצתי – זהה למקור
    pairs = pairs.copy()
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    used_frac = (pairs['group_count'] / (max_group_uses or 1)).clip(0, 1).to_numpy()
    penalty   = (1 - group_penalty_strength * used_frac)
    bonus     = (1 + group_bonus_strength * (1 - used_frac))
    weights   = weights * penalty * bonus

    # DPP greedy candidates
    k = max(top_n*3, min(len(pairs), 30))
    idxs = _dpp_greedy_map(emb, weights, k, rng)
    cand = pairs.iloc[idxs].copy()
    cand = cand.assign(score_sel=(0.6*unc.loc[cand.index].to_numpy() + 0.4*clin.loc[cand.index].to_numpy()))
    cand = cand.sort_values('score_sel', ascending=False)

    others = pairs.drop(index=cand.index, errors='ignore').copy()
    others = others.assign(score_sel=(0.6*unc.loc[others.index] + 0.4*clin.loc[others.index]))
    others = others.sort_values('score_sel', ascending=False)

    # בחירת top_n עם קאפס לזוגות-למטופל – קודם מתוך cand
    selected, per = [], defaultdict(int)
    for r in cand.itertuples(index=False):
        if len(selected) >= top_n: break
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a, b)); per[a]+=1; per[b]+=1

    # Top-Up: השלמה מה-cand שנותרו ואז מה-others
    if len(selected) < top_n:
        for r in cand.itertuples(index=False):
            if len(selected) >= top_n: break
            a, b = int(r.patient_num_i), int(r.patient_num_j)
            if (a, b) in selected: continue
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a, b)); per[a]+=1; per[b]+=1
    if len(selected) < top_n:
        for r in others.itertuples(index=False):
            if len(selected) >= top_n: break
            a, b = int(r.patient_num_i), int(r.patient_num_j)
            if (a, b) in selected: continue
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a, b)); per[a]+=1; per[b]+=1

    return selected, cand, others

def _dpp_with_relaxation(build_tmp_fn,
                         model, df_train, rec_weight_dict, top_n,
                         *, min_score_diff: float,
                         patient_counter: Counter, iter_counter: Counter,
                         max_global: int, max_per_iter: int,
                         max_pairs_per_patient: int,
                         group_counter: Counter, max_group_uses: int,
                         group_penalty_strength: float, group_bonus_strength: float,
                         group_age_bin: float, group_risk_bin: float,
                         rng: np.random.Generator | None = None):
    """נסה min_score_diff מקורי; אם לא מספיק → נסה Pass נוסף עם min_score_diff*0.5."""
    rng = rng or np.random.default_rng(123)

    def _build_pairs(msd: float) -> pd.DataFrame:
        tmp = build_tmp_fn(model, df_train, rec_weight_dict)[0] if build_tmp_fn is not _build_tmp_df_ranknet else build_tmp_fn(model, df_train, rec_weight_dict)
        return _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, msd)

    # Pass 1
    pairs = _build_pairs(min_score_diff)
    all_pools = [pairs]
    selected, cand, others = _dpp_core_select(
        pairs, top_n,
        group_counter=group_counter, max_group_uses=max_group_uses,
        group_penalty_strength=group_penalty_strength, group_bonus_strength=group_bonus_strength,
        group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
        max_pairs_per_patient=max_pairs_per_patient, rng=rng
    )

    # Pass 2 (רך) אם חסר
    if len(selected) < top_n:
        pairs_relax = _build_pairs(max(0.0, min_score_diff * 0.5))
        if not pairs_relax.empty:
            all_pools.append(pairs_relax)
            sel_set = set(selected)
            # דירוג לפי אותה נוסחה (כמו ב-others)
            unc  = pd.Series(1 - _norm(pairs_relax['score_diff']), index=pairs_relax.index)
            clin = pd.Series(_norm(pairs_relax['sum_weights_i'] + pairs_relax['sum_weights_j']), index=pairs_relax.index)
            pairs_relax = pairs_relax.assign(score_sel=(0.6*unc + 0.4*clin)).sort_values('score_sel', ascending=False)
            per = defaultdict(int)
            for a,b in selected:
                per[a]+=1; per[b]+=1
            for r in pairs_relax.itertuples(index=False):
                if len(selected) >= top_n: break
                a, b = int(r.patient_num_i), int(r.patient_num_j)
                if (a, b) in sel_set: continue
                if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                    selected.append((a,b)); per[a]+=1; per[b]+=1
                    sel_set.add((a,b))

    # DF מאוחד ל-finalize כדי שלכל זוג תהיה שורה
    union_df = pd.concat([p for p in all_pools if p is not None and not p.empty], axis=0, ignore_index=True)
    if union_df.empty: union_df = pairs  # fallback

    return selected, union_df

def suggest_most_uncertain_pairs_xgb13_dpp(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    rng = rng or np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    selected, union_df = _dpp_with_relaxation(
        _build_tmp_df_xgb, model, df_train, rec_weight_dict, top_n,
        min_score_diff=min_score_diff,
        patient_counter=patient_counter, iter_counter=iter_counter,
        max_global=max_global, max_per_iter=max_per_iter,
        max_pairs_per_patient=max_pairs_per_patient,
        group_counter=group_counter, max_group_uses=max_group_uses,
        group_penalty_strength=group_penalty_strength, group_bonus_strength=group_bonus_strength,
        group_age_bin=group_age_bin, group_risk_bin=group_risk_bin, rng=rng
    )
    return _finalize_and_update_counters(selected, union_df, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

def _dpp_relaxed_7030_driver(build_tmp_fn, model, df_train, rec_weight_dict, top_n,
                             *, min_score_diff=0.02, backoff_loops=5,
                             patient_counter=None, iter_counter=None,
                             max_global=4, max_per_iter=2,
                             max_pairs_per_patient=3, age_diff_thresh=5, risk_diff_thresh=2,
                             group_counter=None, max_group_uses=3,
                             group_penalty_strength=0.3, group_bonus_strength=0.5,
                             group_age_bin=10, group_risk_bin=3, rng=None):
    rng = rng or np.random.default_rng(123)
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()
    last_df = None

    # backoff על min_score_diff כדי להבטיח מספיק זוגות
    for step in range(backoff_loops):
        cur_min = max(0.0, min_score_diff * (0.5**step))
        tmp = build_tmp_fn(model, df_train, rec_weight_dict)[0]  # מחזיר tmp
        pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, cur_min)
        if pairs.empty:
            continue

        selected, df_sorted = _dpp_relaxed_7030_from_pairs(
            pairs, top_n,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength, group_bonus_strength=group_bonus_strength,
            group_age_bin=age_diff_thresh, group_risk_bin=risk_diff_thresh,
            max_pairs_per_patient=max_pairs_per_patient, patient_counter=patient_counter, rng=rng
        )
        last_df = df_sorted
        if len(selected) >= top_n:
            return _finalize_and_update_counters(selected, df_sorted, patient_counter, iter_counter, group_counter,
                                                 age_diff_thresh, risk_diff_thresh)

    # השלמה אם צריך
    if last_df is not None:
        selected = _select_exploit_explore_7030(last_df, top_n, max_pairs_per_patient, rng, None)
        return _finalize_and_update_counters(selected, last_df, patient_counter, iter_counter, group_counter,
                                             age_diff_thresh, risk_diff_thresh)

    return [], patient_counter, iter_counter, group_counter

def suggest_most_uncertain_pairs_xgb14_dpp_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    rng = rng or np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    tmp, _d, _o = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    # DPP מועמדים + דירוג (כמו בגרסה הלא-7030)
    emb  = _pair_embedding_for_dpp(pairs)
    unc  = pd.Series(1 - _norm(pairs['score_diff']), index=pairs.index)
    clin = pd.Series(_norm(pairs['sum_weights_i'] + pairs['sum_weights_j']), index=pairs.index)
    weights = (0.6*unc + 0.4*clin).to_numpy()

    pairs = pairs.copy()
    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    used_frac = (pairs['group_count'] / (max_group_uses or 1)).clip(0, 1).to_numpy()
    penalty = (1 - group_penalty_strength * used_frac)
    bonus   = (1 + group_bonus_strength * (1 - used_frac))
    weights = weights * penalty * bonus

    idxs = _dpp_greedy_map(emb, weights, max(top_n, 1)*3, rng)
    cand = pairs.iloc[idxs].copy()
    cand = cand.assign(score_sel=(0.6*unc.loc[cand.index].to_numpy() + 0.4*clin.loc[cand.index].to_numpy()))
    cand = cand.sort_values('score_sel', ascending=False)

    others = pairs.drop(index=cand.index, errors='ignore').copy()
    others = others.assign(score_sel=(0.6*unc.loc[others.index] + 0.4*clin.loc[others.index]))
    others = others.sort_values('score_sel', ascending=False)

    df_sorted = pd.concat([cand, others], axis=0, ignore_index=True)

    # 70/30 כמו בפונקציות 2/4
    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = (df_sorted['group_count'] <= 1) | df_sorted['patient_num_i'].isin(rare_pat) | df_sorted['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)

    # Top-Up: אם חסר, נרכֵּך min_score_diff (×0.5) ונדרג באותה נוסחה
    union_df = [df_sorted]
    if len(selected) < top_n:
        tmp_rel, _d2, _o2 = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
        pairs_rel = _pairs_from_tmp(tmp_rel, patient_counter, iter_counter, max_global, max_per_iter, max(0.0, min_score_diff*0.5))
        if not pairs_rel.empty:
            u  = pd.Series(1 - _norm(pairs_rel['score_diff']), index=pairs_rel.index)
            cl = pd.Series(_norm(pairs_rel['sum_weights_i'] + pairs_rel['sum_weights_j']), index=pairs_rel.index)
            pairs_rel = pairs_rel.assign(score_sel=(0.6*u + 0.4*cl)).sort_values('score_sel', ascending=False)
            union_df.append(pairs_rel)
            per = defaultdict(int)
            for a,b in selected: per[a]+=1; per[b]+=1
            selset = set(selected)
            for r in pairs_rel.itertuples(index=False):
                if len(selected) >= top_n: break
                a,b = int(r.patient_num_i), int(r.patient_num_j)
                if (a,b) in selset: continue
                if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                    selected.append((a,b)); per[a]+=1; per[b]+=1
                    selset.add((a,b))

    pairs_for_finalize = pd.concat(union_df, axis=0, ignore_index=True)
    return _finalize_and_update_counters(selected, pairs_for_finalize, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)


# ================= Logistic Regression  ==================

# tmp builder for logistic regression (margin score = X @ w + b)
def _build_tmp_df_logistic(model, df_train: pd.DataFrame, rec_weight_dict: Dict[str, float]):
    assert_XI_JI_clean(df_train)
    base = sanitize_features_df(df_train)

    # rec_set + sum_weights
    rec_cols = [c for c in rec_weight_dict.keys() if c in base.columns]
    for c in rec_cols:
        base[c] = pd.to_numeric(base[c], errors='coerce').fillna(0.0)
    w_arr = np.array([rec_weight_dict[c] for c in rec_cols], dtype=np.float32)
    base['sum_weights'] = (base[rec_cols].values * w_arr).sum(axis=1) if rec_cols else 0.0
    base['rec_set']     = base[rec_cols].gt(0).apply(lambda r: frozenset(r.index[r]), axis=1) if rec_cols else tuple()

    # linear margin
    scored = _score_patients_linear(model, base[['patient_num'] + XI], XI)
    base = base.merge(scored, on='patient_num', how='left')  # adds 'score'
    keep = ['patient_num','age','risk','rec_set','sum_weights','score']
    return base[keep].copy(), base.copy()

# linear "SHAP-like" contributions: w * x
def _logistic_contribs(model, base_df: pd.DataFrame) -> np.ndarray:
    X = base_df[XI].to_numpy(np.float64, copy=False)
    w = np.asarray(getattr(model, "coef_", np.zeros((1, X.shape[1])))).ravel().astype(np.float64)
    return (X * w)  # [N, d]

# -------------------------------- Logistic-1: LOSS (no 70/30) --------------------------------
def suggest_most_uncertain_pairs_logistic1(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    min_score_diff: float = 0.02, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    max_pairs_per_patient: int = 2, df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_bonus_strength: float = 0.5,   # חתימה זהה
):
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp, _orig = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    diff = (pairs['score_i'] - pairs['score_j']).to_numpy(float)
    p    = expit(diff); eps=1e-12
    l1   = -np.log(np.clip(p, eps, 1-eps))
    l0   = -np.log(np.clip(1-p, eps, 1-eps))
    exp_loss = p*l1 + (1-p)*l0
    worst    = np.maximum(l1, l0)
    pairs['hybrid_score'] = (exp_loss + worst + 0.5*exp_loss)/2.0

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    used_frac            = (pairs['group_count']/(max_group_uses or 1)).clip(0,1)
    pairs['final_score'] = pairs['hybrid_score'] * (1 - group_penalty_strength * used_frac)

    pairs = pairs.sort_values('final_score', ascending=False)
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a,b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter, age_diff_thresh, risk_diff_thresh)

# -------------------------------- Logistic-2: LOSS + 70/30 --------------------------------
def suggest_most_uncertain_pairs_logistic2(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    max_pairs_per_patient: int = 2, df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, group_counter: Counter | None = None,
    max_group_uses: int = 3, group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp, _o = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    diff = (pairs['score_i'] - pairs['score_j']).to_numpy(float)
    p    = expit(diff); eps=1e-12
    l1   = -np.log(np.clip(p, eps, 1-eps))
    l0   = -np.log(np.clip(1-p, eps, 1-eps))
    expec= p*l1 + (1-p)*l0
    worst= np.maximum(l1, l0)
    pairs['hybrid_score'] = (expec + worst + 0.5*expec)/2.0

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    used_frac            = (pairs['group_count']/(max_group_uses or 1)).clip(0,1)
    pairs['final_score'] = pairs['hybrid_score'] * (1 - group_penalty_strength * used_frac)
    df_sorted = pairs.sort_values('final_score', ascending=False).reset_index(drop=True)

    min_pc = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = {pid for pid,c in patient_counter.items() if c <= min_pc}
    rare_mask = ((df_sorted['group_count']<=1)|
                 df_sorted['patient_num_i'].isin(rare_pat)|
                 df_sorted['patient_num_j'].isin(rare_pat))
    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, df_sorted, patient_counter, iter_counter, group_counter, age_diff_thresh, risk_diff_thresh)

# -------------------------------- Logistic-3: MC-uncertainty (feature subsample) --------------------------------
def suggest_most_uncertain_pairs_logistic3(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.1, age_diff_thresh: float = 5, risk_diff_thresh: float = 1,
    gamma_uncert: float = 0.5, num_mc: int = 30, subsample_rate: float = 0.6, max_pairs_per_patient: int = 5,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_counter: Counter | None = None, group_age_bin: float = 10, group_risk_bin: float = 3,
):
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    base = align_feature_columns_safe(df_train, XI)
    tmp, _o = _build_tmp_df_logistic(model, df_train, rec_weight_dict)

    X = base[XI].to_numpy(np.float64, copy=False)
    w = np.asarray(getattr(model, "coef_", np.zeros((1, X.shape[1])))).ravel().astype(np.float64)
    b = _as_scalar(getattr(model, "intercept_", 0.0))

    rng = np.random.default_rng(42)
    k = max(1, int(round(subsample_rate * X.shape[1])))
    preds = []
    for _ in range(num_mc):
        idx = rng.choice(X.shape[1], size=k, replace=False)
        w_mask = np.zeros_like(w); w_mask[idx] = w[idx]
        preds.append(X @ w_mask + b)
    mc_preds = np.vstack(preds)  # [M, N]
    uncert = mc_preds.var(axis=0)

    sc_df = pd.DataFrame({'patient_num': base['patient_num'].to_numpy(),
                          'score': tmp['score'].to_numpy(),
                          'uncertainty': uncert})
    tmp = tmp.drop(columns=['score']).merge(sc_df, on='patient_num', how='left')

    # rank map for soft topness (K=100)
    sc = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}
    K = 100

    pairs = tmp[['patient_num','age','risk','sum_weights','score','uncertainty','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i'] - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs['unc_sum']    = pairs['uncertainty_i'] + pairs['uncertainty_j']

    pairs = pairs[(pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&(pairs['score_diff']>=min_score_diff) &
                  pairs.apply(lambda r: _allowed(int(r.patient_num_i), int(r.patient_num_j),
                                                 patient_counter, iter_counter, max_global, max_per_iter), axis=1)]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    # base informativeness (proximity + uncertainty)
    proximity   = (1 - _norm(pairs['score_diff']))
    uncertainty = _norm(pairs['unc_sum'])
    base_raw    = (1 - gamma_uncert) * proximity + gamma_uncert * uncertainty
    base_norm   = _norm(base_raw)

    # soft topness (rank-based)
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    pairs['top_bonus'] = (K + 1 - ti) + (K + 1 - tj)
    topness = _norm(pairs['top_bonus'])

    # blended score
    pairs['combined'] = 0.6 * base_norm + 0.4 * topness

    # diversity penalty
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['combined']   *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    pairs = pairs.sort_values('combined', ascending=False)
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a,b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter, group_age_bin, group_risk_bin)

# ========================== Logistic-3 (7030) ==========================
def suggest_most_uncertain_pairs_logistic3_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.1, age_diff_thresh: float = 5, risk_diff_thresh: float = 1,
    gamma_uncert: float = 0.5, num_mc: int = 30, subsample_rate: float = 0.6, max_pairs_per_patient: int = 5,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_counter: Counter | None = None, group_age_bin: float = 10, group_risk_bin: float = 3,
):
    rng = np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    base = align_feature_columns_safe(df_train, XI)
    tmp, _o = _build_tmp_df_logistic(model, df_train, rec_weight_dict)

    X = base[XI].to_numpy(np.float64, copy=False)
    w = np.asarray(getattr(model, "coef_", np.zeros((1, X.shape[1])))).ravel().astype(np.float64)
    b = _as_scalar(getattr(model, "intercept_", 0.0))

    # MC via feature subsample
    k = max(1, int(round(subsample_rate * X.shape[1])))
    preds = []
    for _ in range(num_mc):
        idx = rng.choice(X.shape[1], size=k, replace=False)
        w_mask = np.zeros_like(w); w_mask[idx] = w[idx]
        preds.append(X @ w_mask + b)
    mc_preds = np.vstack(preds)  # [M, N]
    uncert = mc_preds.var(axis=0)

    sc_df = pd.DataFrame({'patient_num': base['patient_num'].to_numpy(),
                          'score': tmp['score'].to_numpy(),
                          'uncertainty': uncert})
    tmp = tmp.drop(columns=['score']).merge(sc_df, on='patient_num', how='left')

    # rank map (K=100) for soft topness
    sc   = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}
    K    = 100

    # pairs + filters
    pairs = tmp[['patient_num','age','risk','sum_weights','score','uncertainty','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i'] - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs['unc_sum']    = pairs['uncertainty_i'] + pairs['uncertainty_j']

    pairs = pairs[(pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&(pairs['score_diff']>=min_score_diff) &
                  pairs.apply(lambda r: _allowed(int(r.patient_num_i), int(r.patient_num_j),
                                                 patient_counter, iter_counter, max_global, max_per_iter), axis=1)]
    if pairs.empty: 
        return [], patient_counter, iter_counter, group_counter

    # base informativeness (same as L3)
    proximity   = (1 - _norm(pairs['score_diff']))
    uncertainty = _norm(pairs['unc_sum'])
    base_raw    = (1 - gamma_uncert) * proximity + gamma_uncert * uncertainty
    base_norm   = _norm(base_raw)

    # soft topness
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['combined'] = 0.6 * base_norm + 0.4 * topness

    # diversity penalty (same as L3)
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['combined']   *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    df_sorted = pairs.sort_values('combined', ascending=False).reset_index(drop=True)

    # 70/30: exploit top combined; explore rare groups/patients
    min_pc   = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = ((df_sorted['group_count'] <= 1) |
                 df_sorted['patient_num_i'].isin(rare_pat) |
                 df_sorted['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, df_sorted, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)


# -------------------------------- Logistic-4: QBC via feature-masked committee --------------------------------
def suggest_most_uncertain_pairs_logistic4(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.1, age_diff_thresh: float = 5, risk_diff_thresh: float = 1,
    gamma_uncert: float = 0.5, num_mc: int = 10, max_pairs_per_patient: int = 5,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_counter: Counter | None = None, group_age_bin: float = 10, group_risk_bin: float = 3,
    rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    base = align_feature_columns_safe(df_train, XI)
    tmp, _o = _build_tmp_df_logistic(model, df_train, rec_weight_dict)

    X = base[XI].to_numpy(np.float64, copy=False)
    w = np.asarray(getattr(model, "coef_", np.zeros((1, X.shape[1])))).ravel().astype(np.float64)
    b = _as_scalar(getattr(model, "intercept_", 0.0))

    keep_rate = 0.6
    committee = []
    k = max(1, int(round(keep_rate * X.shape[1])))
    for _ in range(num_mc):
        idx = rng.choice(X.shape[1], size=k, replace=False)
        w_mask = np.zeros_like(w); w_mask[idx] = w[idx]
        committee.append(X @ w_mask + b)
    committee = np.vstack(committee)  # [C, N]
    mean_scores = committee.mean(axis=0)
    variance    = committee.var(axis=0)

    sc_df = pd.DataFrame({'patient_num': base['patient_num'].to_numpy(),
                          'score': mean_scores, 'uncertainty': variance})
    tmp = tmp.drop(columns=['score']).merge(sc_df, on='patient_num', how='left')

    # rank map for soft topness (K=100)
    sc = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}
    K = 100

    pairs = tmp[['patient_num','age','risk','sum_weights','score','uncertainty','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i'] - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs['unc_sum']    = pairs['uncertainty_i'] + pairs['uncertainty_j']

    pairs = pairs[(pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&(pairs['score_diff']>=min_score_diff) &
                  pairs.apply(lambda r: _allowed(int(r.patient_num_i), int(r.patient_num_j),
                                                 patient_counter, iter_counter, max_global, max_per_iter), axis=1)]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    # base informativeness (proximity + uncertainty)
    proximity   = (1 - _norm(pairs['score_diff']))
    uncertainty = _norm(pairs['unc_sum'])
    base_raw    = (1 - gamma_uncert) * proximity + gamma_uncert * uncertainty
    base_norm   = _norm(base_raw)

    # soft topness
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    pairs['top_bonus'] = (K + 1 - ti) + (K + 1 - tj)
    topness = _norm(pairs['top_bonus'])

    pairs['combined'] = 0.6 * base_norm + 0.4 * topness

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['combined']   *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    # 70/30 exploit/explore
    pairs = pairs.sort_values('combined', ascending=False)
    top_cut = max(1, int(round(top_n * 0.7)))
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a,b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_cut: break
    if len(selected) < top_n:
        need = top_n - len(selected)
        under = pairs[pairs['group_count'] <= 1]
        under = under if not under.empty else pairs
        for r in under.itertuples(index=False):
            a,b = int(r.patient_num_i), int(r.patient_num_j)
            if (a,b) in selected: continue
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a,b)); per[a]+=1; per[b]+=1
                need -= 1
                if need <= 0: break
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter, group_age_bin, group_risk_bin)


def suggest_most_uncertain_pairs_logistic5_topk_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 100, min_score_diff: float = 0.02, max_score_diff: float = 0.35,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_age_bin: float = 10, group_risk_bin: float = 3,
    rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    tmp, _orig = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    sc = tmp.copy().sort_values('score', ascending=False).reset_index(drop=True)
    top_ids = set(sc.head(K)['patient_num'].tolist())
    rank    = {pid: idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    pairs = pairs[(pairs['score_diff'] <= max_score_diff) &
                  (pairs['patient_num_i'].isin(top_ids) | pairs['patient_num_j'].isin(top_ids))]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    pairs['top_bonus'] = (
        (K + 1 - pd.Series(pairs['patient_num_i']).map(rank).clip(1, K + 1)) +
        (K + 1 - pd.Series(pairs['patient_num_j']).map(rank).clip(1, K + 1))
    )
    pairs['score_sel'] = 0.6 * (1 - _norm(pairs['score_diff'])) + 0.4 * _norm(pairs['top_bonus'])

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    df_sorted = pairs.sort_values('score_sel', ascending=False).reset_index(drop=True)

    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = (df_sorted['group_count'] <= 1) | df_sorted['patient_num_i'].isin(rare_pat) | df_sorted['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)

    per = defaultdict(int)
    for a,b in selected: per[a]+=1; per[b]+=1
    union_df = [df_sorted]

    if len(selected) < top_n:
        selected, pool1 = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=False
        ); 
        if pool1 is not None and not pool1.empty: union_df.append(pool1)

    if len(selected) < top_n:
        selected, pool2 = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=True
        )
        if pool2 is not None and not pool2.empty: union_df.append(pool2)

    pairs_for_finalize = pd.concat(union_df, axis=0, ignore_index=True)
    return _finalize_and_update_counters(selected, pairs_for_finalize, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)


def suggest_most_uncertain_pairs_logistic5_topk(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 100, min_score_diff: float = 0.02, max_score_diff: float = 0.35,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_age_bin: float = 10, group_risk_bin: float = 3,
    rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    tmp, _orig = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    sc = tmp.copy().sort_values('score', ascending=False).reset_index(drop=True)
    top_ids = set(sc.head(K)['patient_num'].tolist())
    rank    = {pid: idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    pairs = pairs[(pairs['score_diff'] <= max_score_diff) &
                  (pairs['patient_num_i'].isin(top_ids) | pairs['patient_num_j'].isin(top_ids))]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    pairs['top_bonus'] = (
        (K + 1 - pd.Series(pairs['patient_num_i']).map(rank).clip(1, K + 1)) +
        (K + 1 - pd.Series(pairs['patient_num_j']).map(rank).clip(1, K + 1))
    )
    pairs['score_sel'] = 0.6 * (1 - _norm(pairs['score_diff'])) + 0.4 * _norm(pairs['top_bonus'])

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a,b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    if len(selected) < top_n:
        selected, _ = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=False
        )
    if len(selected) < top_n:
        selected, _ = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=True
        )

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)


# ---------- Logistic-6: "SHAP-like" שונים + גרסת 7030 ----------
def suggest_most_uncertain_pairs_logistic6_shap(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_score_diff: float = 0.40,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp, base_df = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    contribs = _logistic_contribs(model, base_df)  # [N, d]
    sc = tmp.copy(); sc['idx'] = np.arange(len(sc))
    norms = np.maximum(1e-12, np.sqrt((contribs**2).sum(axis=1)))

    # rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K = 100

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter
    pairs = pairs[pairs['score_diff'] <= max_score_diff]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    v_i = contribs[pairs['idx_i'].values]; v_j = contribs[pairs['idx_j'].values]
    cos = (v_i * v_j).sum(axis=1) / (norms[pairs['idx_i'].values] * norms[pairs['idx_j'].values])
    dis = 1 - np.clip(cos, -1, 1)

    # base (as before) then add topness
    base_raw  = 0.6 * _norm(dis) + 0.4 * (1 - _norm(pairs['score_diff']))
    base_norm = _norm(base_raw)

    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    pairs['top_bonus'] = (K + 1 - ti) + (K + 1 - tj)
    topness = _norm(pairs['top_bonus'])

    pairs['score_sel'] = 0.6 * base_norm + 0.4 * topness

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a,b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)


def suggest_most_uncertain_pairs_logistic6_shap_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_score_diff: float = 0.40,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp, base_df = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    contribs = _logistic_contribs(model, base_df)
    sc = tmp.copy(); sc['idx'] = np.arange(len(sc))
    norms = np.maximum(1e-12, np.sqrt((contribs**2).sum(axis=1)))

    # rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K = 100

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter
    pairs = pairs[pairs['score_diff'] <= max_score_diff]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    v_i = contribs[pairs['idx_i'].values]; v_j = contribs[pairs['idx_j'].values]
    cos = (v_i * v_j).sum(axis=1) / (norms[pairs['idx_i'].values] * norms[pairs['idx_j'].values])
    dis = 1 - np.clip(cos, -1, 1)

    base_raw  = 0.6 * _norm(dis) + 0.4 * (1 - _norm(pairs['score_diff']))
    base_norm = _norm(base_raw)

    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    pairs['top_bonus'] = (K + 1 - ti) + (K + 1 - tj)
    topness = _norm(pairs['top_bonus'])

    pairs = pairs.assign(score_sel=(0.6 * base_norm + 0.4 * topness)).sort_values('score_sel', ascending=False).reset_index(drop=True)

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    min_pc = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = {pid for pid,c in patient_counter.items() if c <= min_pc}
    rare_mask = ((pairs['group_count']<=1) |
                 pairs['patient_num_i'].isin(rare_pat) |
                 pairs['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)


# ---------- Logistic-7: Facility + גרסת 7030 ----------
def suggest_most_uncertain_pairs_logistic7_facility(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, candidate_pool: int = 2000, min_score_diff: float = 0.02,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp, _base = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    # rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K = 100

    pairs['prio'] = (1 - _norm(pairs['score_diff']))
    pairs = pairs.sort_values('prio', ascending=False).head(candidate_pool).copy()

    # group penalty precompute
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pen = ((pairs['group_count']/(max_group_uses or 1)).clip(0,1)).to_numpy()

    # topness per pair
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj)).to_numpy()

    emb = _facility_embedding(pairs)
    sim = emb @ emb.T
    order = np.argsort(-sim.sum(axis=1))

    selected_idx, covered = [], np.zeros(sim.shape[0])
    per = defaultdict(int)
    for idx in order:
        i, j = int(pairs.iloc[idx].patient_num_i), int(pairs.iloc[idx].patient_num_j)
        if per[i] >= max_pairs_per_patient or per[j] >= max_pairs_per_patient:
            continue
        gain = np.maximum(0, sim[:, idx] - covered).sum()
        # blend topness (soft): boost gain by topness (40% share)
        gain *= (1 + 0.4 * topness[idx])
        # group penalty
        gain *= (1 - group_penalty_strength * pen[idx])
        if gain <= 0: 
            continue
        selected_idx.append(idx)
        covered = np.maximum(covered, sim[:, idx])
        per[i]+=1; per[j]+=1
        if len(selected_idx) >= top_n: break

    selected = [(int(pairs.iloc[t].patient_num_i), int(pairs.iloc[t].patient_num_j)) for t in selected_idx]
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)


def suggest_most_uncertain_pairs_logistic7_facility_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, candidate_pool: int = 2000, min_score_diff: float = 0.02,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp, _base = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    # rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K = 100

    pairs['prio'] = (1 - _norm(pairs['score_diff']))
    pairs = pairs.sort_values('prio', ascending=False).head(candidate_pool).copy()

    emb = _facility_embedding(pairs)
    sim = emb @ emb.T
    centrality = sim.sum(axis=1)

    # soft topness
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pen = ((pairs['group_count']/(max_group_uses or 1)).clip(0,1)).to_numpy()

    # blended score then penalty
    pairs = pairs.assign(score_sel=(0.6 * _norm(centrality) + 0.4 * topness)).sort_values('score_sel', ascending=False).reset_index(drop=True)
    pairs['score_sel'] *= (1 - group_penalty_strength * pen)

    min_pc = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = {pid for pid,c in patient_counter.items() if c <= min_pc}
    rare_mask = ((pairs['group_count']<=1) |
                 pairs['patient_num_i'].isin(rare_pat) |
                 pairs['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)


# ---------- Logistic-8: "Stability under perturbation" + גרסת 7030 ----------
def suggest_most_uncertain_pairs_logistic8_stability(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, num_trials: int = 20, tree_keep: float = 0.7,  # tree_keep נשמר לשמירת API
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp, base_df = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    sc = tmp.copy()

    X = base_df[XI].to_numpy(np.float64, copy=False)
    w = np.asarray(getattr(model, "coef_", np.zeros((1, X.shape[1])))).ravel().astype(np.float64)
    b = _as_scalar(getattr(model, "intercept_", 0.0))

    pid = base_df['patient_num'].to_numpy()
    pid_to_pos = {int(p): i for i, p in enumerate(pid)}
    base_margin = sc.set_index('patient_num')['score']

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    flips = np.zeros(len(pairs), dtype=float)
    for _ in range(num_trials):
        keep = (rng.random(X.shape[1]) < float(tree_keep))
        if not keep.any():  # ensure at least one feature
            keep[rng.integers(0, X.shape[1])] = True
        w_mask = w * keep.astype(w.dtype)
        contrib = X @ w_mask + b  # perturbed margin
        si = contrib[[pid_to_pos[int(x)] for x in pairs['patient_num_i'].values]]
        sj = contrib[[pid_to_pos[int(x)] for x in pairs['patient_num_j'].values]]
        base_diff = (
            base_margin.loc[pairs['patient_num_i']].to_numpy() -
            base_margin.loc[pairs['patient_num_j']].to_numpy()
        )
        flips += (np.sign(si - sj) != np.sign(base_diff)).astype(float)

    pairs['flip_rate'] = flips / float(num_trials)

    # rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K = 100

    base_norm = _norm(pairs['flip_rate'])
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['score_sel'] = 0.6 * base_norm + 0.4 * topness

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a,b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: 
                break

    return _finalize_and_update_counters(
        selected, pairs, patient_counter, iter_counter, group_counter,
        group_age_bin, group_risk_bin
    )


def suggest_most_uncertain_pairs_logistic8_stability_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, num_trials: int = 20, tree_keep: float = 0.7,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp, base_df = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    sc = tmp.copy()

    X = base_df[XI].to_numpy(np.float64, copy=False)
    w = np.asarray(getattr(model, "coef_", np.zeros((1, X.shape[1])))).ravel().astype(np.float64)
    b = _as_scalar(getattr(model, "intercept_", 0.0))

    pid = base_df['patient_num'].to_numpy()
    pid_to_pos = {int(p): i for i, p in enumerate(pid)}
    base_margin = sc.set_index('patient_num')['score']

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    flips = np.zeros(len(pairs), dtype=float)
    for _ in range(num_trials):
        keep = (rng.random(X.shape[1]) < float(tree_keep))
        if not keep.any():
            keep[rng.integers(0, X.shape[1])] = True
        w_mask = w * keep.astype(w.dtype)
        contrib = X @ w_mask + b
        si = contrib[[pid_to_pos[int(x)] for x in pairs['patient_num_i'].values]]
        sj = contrib[[pid_to_pos[int(x)] for x in pairs['patient_num_j'].values]]
        base_diff = (
            base_margin.loc[pairs['patient_num_i']].to_numpy() -
            base_margin.loc[pairs['patient_num_j']].to_numpy()
        )
        flips += (np.sign(si - sj) != np.sign(base_diff)).astype(float)

    pairs['flip_rate'] = flips / float(num_trials)

    # rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K = 100

    base_norm = _norm(pairs['flip_rate'])
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    df_sorted = pairs.assign(score_sel=(0.6 * base_norm + 0.4 * topness)).sort_values('score_sel', ascending=False).reset_index(drop=True)

    df_sorted['group_key']   = df_sorted.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    df_sorted['group_count'] = df_sorted['group_key'].map(group_counter).fillna(0).astype(int)
    df_sorted['score_sel']  *= (1 - group_penalty_strength * (df_sorted['group_count']/(max_group_uses or 1)).clip(0,1))

    min_pc = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = {pid for pid,c in patient_counter.items() if c <= min_pc}
    rare_mask = ((df_sorted['group_count']<=1) |
                 df_sorted['patient_num_i'].isin(rare_pat) |
                 df_sorted['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, df_sorted, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)


# -------------------------------- Logistic-9: Stratified quotas --------------------------------
def suggest_most_uncertain_pairs_logistic9_stratified(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.0, group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp, _o = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    # base inner score (kept) + soft topness
    rec_div = [_jaccard(r.rec_set_i, r.rec_set_j) for r in pairs.itertuples(index=False)]
    pairs['inner'] = 0.5*(1 - _norm(pairs['score_diff'])) + 0.3*_norm(pairs['sum_weights_i'] + pairs['sum_weights_j']) + 0.2*_norm(pd.Series(rec_div))

    # rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K = 100
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['inner_top'] = 0.6 * _norm(pairs['inner']) + 0.4 * topness
    pairs['group_key'] = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)

    groups = list(pairs['group_key'].value_counts().index)
    if not groups: return [], patient_counter, iter_counter, group_counter

    q = max(1, int(math.ceil(top_n / float(len(groups)))))
    selected, per = [], defaultdict(int)
    for g in groups:
        sub = pairs[pairs['group_key']==g].sort_values('inner_top', ascending=False)
        cnt = 0
        for r in sub.itertuples(index=False):
            a,b = int(r.patient_num_i), int(r.patient_num_j)
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a,b)); per[a]+=1; per[b]+=1; cnt += 1
                if cnt >= q or len(selected) >= top_n: break
        if len(selected) >= top_n: break
    return _finalize_and_update_counters(selected[:top_n], pairs, patient_counter, iter_counter, group_counter, age_diff_thresh, risk_diff_thresh)

# -------------------------------- Logistic-13/14: DPP (+7030) --------------------------------
def suggest_most_uncertain_pairs_logistic13_dpp(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    rng = rng or np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    selected, union_df = _dpp_with_relaxation(
        _build_tmp_df_logistic, model, df_train, rec_weight_dict, top_n,
        min_score_diff=min_score_diff,
        patient_counter=patient_counter, iter_counter=iter_counter,
        max_global=max_global, max_per_iter=max_per_iter,
        max_pairs_per_patient=max_pairs_per_patient,
        group_counter=group_counter, max_group_uses=max_group_uses,
        group_penalty_strength=group_penalty_strength, group_bonus_strength=group_bonus_strength,
        group_age_bin=group_age_bin, group_risk_bin=group_risk_bin, rng=rng
    )
    return _finalize_and_update_counters(selected, union_df, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

def suggest_most_uncertain_pairs_logistic14_dpp_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    rng = rng or np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    tmp, _orig = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    emb  = _pair_embedding_for_dpp(pairs)
    unc  = pd.Series(1 - _norm(pairs['score_diff']), index=pairs.index)
    clin = pd.Series(_norm(pairs['sum_weights_i'] + pairs['sum_weights_j']), index=pairs.index)
    weights = (0.6*unc + 0.4*clin).to_numpy()

    pairs = pairs.copy()
    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    used_frac = (pairs['group_count'] / (max_group_uses or 1)).clip(0, 1).to_numpy()
    penalty = (1 - group_penalty_strength * used_frac)
    bonus   = (1 + group_bonus_strength * (1 - used_frac))
    weights = weights * penalty * bonus

    idxs = _dpp_greedy_map(emb, weights, max(top_n, 1)*3, rng)
    cand = pairs.iloc[idxs].copy()
    cand = cand.assign(score_sel=(0.6*unc.loc[cand.index].to_numpy() + 0.4*clin.loc[cand.index].to_numpy()))
    cand = cand.sort_values('score_sel', ascending=False)

    others = pairs.drop(index=cand.index, errors='ignore').copy()
    others = others.assign(score_sel=(0.6*unc.loc[others.index] + 0.4*clin.loc[others.index]))
    others = others.sort_values('score_sel', ascending=False)

    df_sorted = pd.concat([cand, others], axis=0, ignore_index=True)

    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = (df_sorted['group_count'] <= 1) | df_sorted['patient_num_i'].isin(rare_pat) | df_sorted['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)

    union_df = [df_sorted]
    if len(selected) < top_n:
        tmp_rel, _orig2 = _build_tmp_df_logistic(model, df_train, rec_weight_dict)
        pairs_rel = _pairs_from_tmp(tmp_rel, patient_counter, iter_counter, max_global, max_per_iter, max(0.0, min_score_diff*0.5))
        if not pairs_rel.empty:
            u  = pd.Series(1 - _norm(pairs_rel['score_diff']), index=pairs_rel.index)
            cl = pd.Series(_norm(pairs_rel['sum_weights_i'] + pairs_rel['sum_weights_j']), index=pairs_rel.index)
            pairs_rel = pairs_rel.assign(score_sel=(0.6*u + 0.4*cl)).sort_values('score_sel', ascending=False)
            union_df.append(pairs_rel)
            per = defaultdict(int)
            for a,b in selected: per[a]+=1; per[b]+=1
            selset = set(selected)
            for r in pairs_rel.itertuples(index=False):
                if len(selected) >= top_n: break
                a,b = int(r.patient_num_i), int(r.patient_num_j)
                if (a,b) in selset: continue
                if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                    selected.append((a,b)); per[a]+=1; per[b]+=1
                    selset.add((a,b))

    pairs_for_finalize = pd.concat(union_df, axis=0, ignore_index=True)
    return _finalize_and_update_counters(selected, pairs_for_finalize, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

# --------- aliases so the dispatcher finds plain numbers (5/6/7/8/14) ----------
def suggest_most_uncertain_pairs_logistic5(*args, **kwargs):
    return suggest_most_uncertain_pairs_logistic5_topk(*args, **kwargs)

def suggest_most_uncertain_pairs_logistic6(*args, **kwargs):
    return suggest_most_uncertain_pairs_logistic6_shap(*args, **kwargs)

def suggest_most_uncertain_pairs_logistic7(*args, **kwargs):
    return suggest_most_uncertain_pairs_logistic7_facility(*args, **kwargs)

def suggest_most_uncertain_pairs_logistic8(*args, **kwargs):
    return suggest_most_uncertain_pairs_logistic8_stability(*args, **kwargs)

def suggest_most_uncertain_pairs_logistic14(*args, **kwargs):
    # שמרנו ש-14 הוא dpp_7030 בדיוק כמו ב-XGB
    return suggest_most_uncertain_pairs_logistic14_dpp_7030(*args, **kwargs)


# ======================== RankNet ========================

# ---------- helpers: gradient-based attribution for RankNet (saliency) ----------
def _ranknet_grad_attribution(model: 'nn.Module', base_df: pd.DataFrame) -> np.ndarray:
    """
    מחזיר מטריצת תרומות בגודל [N, |XI|] ע"י גרדיאנט של ה-score ביחס ל-input.
    אם אין אוטוגרד (או מודל לא דיפרנציאבילי), חוזר וקטור אפסים.
    """
    model.eval()
    X = torch.tensor(base_df[XI].to_numpy(np.float32, copy=False), requires_grad=True)
    try:
        s = model(X).squeeze()
        if s.ndim == 0: s = s.unsqueeze(0)
        # סכום כדי לאפשר backward בבת אחת
        g = torch.autograd.grad(outputs=s.sum(), inputs=X, retain_graph=False)[0]
        return (g.detach().cpu().numpy())
    except Exception:
        return np.zeros((len(base_df), len(XI)), dtype=np.float32)

def _ranknet_enable_dropout(model: 'nn.Module'):
    """מפעיל dropout גם במצב train כדי לאפשר MC-dropout."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

def _ranknet_mc_scores(model: 'nn.Module', base_df: pd.DataFrame, num_mc: int = 30) -> np.ndarray:
    """
    MC-dropout אם יש Dropout; אחרת יחזיר חזרות כמעט זהות (variance≈0) - שזה בסדר לפונקציית יציבות.
    """
    X = torch.tensor(base_df[XI].to_numpy(np.float32, copy=False))
    scores = []
    had_dropout = any(isinstance(m, nn.Dropout) for m in model.modules())
    for _ in range(num_mc):
        if had_dropout:
            _ranknet_enable_dropout(model)
        else:
            model.eval()
        with torch.no_grad():
            s = model(X).squeeze()
            scores.append(s.detach().cpu().numpy())
    return np.vstack(scores)  # [M, N]

# -------------------------------- RankNet-1: LOSS (בלי 70/30) --------------------------------
def suggest_most_uncertain_pairs_ranknet1(
    model: nn.Module,
    patient_df: pd.DataFrame,
    rec_weight_dict: dict,
    top_n: int,
    min_score_diff: float = 0.02,
    age_diff_thresh: float = 5,
    risk_diff_thresh: float = 2,
    max_pairs_per_patient: int = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None,
    iter_counter: Counter | None = None,
    max_global: int = 4,
    max_per_iter: int = 2,
    group_counter: Counter | None = None,
    max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_bonus_strength: float = 0.5,  # לשמירת חתימה
):
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter or Counter()
    group_counter   = group_counter or Counter()

    tmp = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)  # [pid, age, risk, rec_set, sum_weights, score]
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    diff  = (pairs['score_i'] - pairs['score_j']).to_numpy(dtype=float)
    p     = expit(diff); eps = 1e-12
    l1    = -np.log(np.clip(p, eps, 1-eps))
    l0    = -np.log(np.clip(1-p, eps, 1-eps))
    expec = p*l1 + (1-p)*l0
    worst = np.maximum(l1, l0)
    pairs['hybrid_score'] = (expec + worst + 0.5*expec)/2.0

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    used_frac            = (pairs['group_count']/(max_group_uses or 1)).clip(0,1)
    pairs['final_score'] = pairs['hybrid_score'] * (1 - group_penalty_strength * used_frac)

    pairs = pairs.sort_values('final_score', ascending=False)
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a,b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter, age_diff_thresh, risk_diff_thresh)

# -------------------------------- RankNet-2: LOSS + 70/30 --------------------------------
def suggest_most_uncertain_pairs_ranknet2(
    model: nn.Module,
    patient_df: pd.DataFrame,
    rec_weight_dict: dict,
    top_n: int,
    *,
    min_score_diff: float = 0.02,
    age_diff_thresh: float = 5,
    risk_diff_thresh: float = 2,
    max_pairs_per_patient: int = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None,
    iter_counter: Counter | None = None,
    max_global: int = 4,
    max_per_iter: int = 2,
    group_counter: Counter | None = None,
    max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_bonus_strength: float = 0.5,
    rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter or Counter()
    group_counter   = group_counter or Counter()

    tmp = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    diff  = (pairs['score_i'] - pairs['score_j']).to_numpy(dtype=float)
    p     = expit(diff); eps = 1e-12
    l1    = -np.log(np.clip(p, eps, 1-eps))
    l0    = -np.log(np.clip(1-p, eps, 1-eps))
    expec = p*l1 + (1-p)*l0
    worst = np.maximum(l1, l0)
    pairs['hybrid_score'] = (expec + worst + 0.5*expec)/2.0

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    used_frac            = (pairs['group_count']/(max_group_uses or 1)).clip(0,1)
    pairs['final_score'] = pairs['hybrid_score'] * (1 - group_penalty_strength * used_frac)
    df_sorted = pairs.sort_values('final_score', ascending=False).reset_index(drop=True)

    min_pc   = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = {pid for pid,c in patient_counter.items() if c <= min_pc}
    rare_mask= ((df_sorted['group_count'] <= 1) |
                df_sorted['patient_num_i'].isin(rare_pat) |
                df_sorted['patient_num_j'].isin(rare_pat))
    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, df_sorted, patient_counter, iter_counter, group_counter, age_diff_thresh, risk_diff_thresh)

# -------------------------------- RankNet-3: MC-uncertainty --------------------------------
def suggest_most_uncertain_pairs_ranknet3(
    model: nn.Module,
    patient_df: pd.DataFrame,
    rec_weight_dict: dict,
    top_n: int,
    *,
    min_score_diff: float = 0.1,
    age_diff_thresh: float = 5,
    risk_diff_thresh: float = 1,
    gamma_uncert: float = 0.5,
    num_mc: int = 30,
    max_pairs_per_patient: int = 5,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None,
    iter_counter: Counter | None = None,
    max_global: int = 4,
    max_per_iter: int = 2,
    max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_counter: Counter | None = None,
    group_age_bin: float = 10,
    group_risk_bin: float = 3,
):
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter or Counter()
    group_counter   = group_counter or Counter()

    base = align_feature_columns_safe(df_train, XI)
    tmp  = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)

    mc_preds = _ranknet_mc_scores(model, base[['patient_num'] + XI], num_mc=num_mc)  # [M, N]
    uncert   = mc_preds.var(axis=0)

    sc_df = pd.DataFrame({'patient_num': base['patient_num'].to_numpy(),
                          'score': tmp['score'].to_numpy(),
                          'uncertainty': uncert})
    tmp = tmp.drop(columns=['score']).merge(sc_df, on='patient_num', how='left')

    # Rank map (K=100)
    sc   = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}
    K    = 100

    pairs = tmp[['patient_num','age','risk','sum_weights','score','uncertainty','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs['unc_sum']    = pairs['uncertainty_i'] + pairs['uncertainty_j']

    pairs = pairs[(pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&(pairs['score_diff']>=min_score_diff) &
                  pairs.apply(lambda r: _allowed(int(r.patient_num_i), int(r.patient_num_j),
                                                 patient_counter, iter_counter, max_global, max_per_iter), axis=1)]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    # Base (as before)
    proximity   = (1 - _norm(pairs['score_diff']))
    uncertainty = _norm(pairs['unc_sum'])
    base_raw    = (1 - gamma_uncert) * proximity + gamma_uncert * uncertainty
    base_norm   = _norm(base_raw)

    # Soft topness
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['combined'] = 0.6 * base_norm + 0.4 * topness

    # Group penalty
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['combined']   *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    # Select
    pairs = pairs.sort_values('combined', ascending=False)
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a,b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter, group_age_bin, group_risk_bin)

# =========================== RankNet-3 (7030) ==========================
def suggest_most_uncertain_pairs_ranknet3_7030(
    model: nn.Module,
    patient_df: pd.DataFrame,
    rec_weight_dict: dict,
    top_n: int,
    *,
    min_score_diff: float = 0.1,
    age_diff_thresh: float = 5,
    risk_diff_thresh: float = 1,
    gamma_uncert: float = 0.5,
    num_mc: int = 30,
    max_pairs_per_patient: int = 5,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None,
    iter_counter: Counter | None = None,
    max_global: int = 4,
    max_per_iter: int = 2,
    max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_counter: Counter | None = None,
    group_age_bin: float = 10,
    group_risk_bin: float = 3,
):
    rng = np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter or Counter()
    group_counter   = group_counter or Counter()

    base = align_feature_columns_safe(df_train, XI)
    tmp  = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)

    mc_preds = _ranknet_mc_scores(model, base[['patient_num'] + XI], num_mc=num_mc)  # [M, N]
    uncert   = mc_preds.var(axis=0)

    sc_df = pd.DataFrame({'patient_num': base['patient_num'].to_numpy(),
                          'score': tmp['score'].to_numpy(),
                          'uncertainty': uncert})
    tmp = tmp.drop(columns=['score']).merge(sc_df, on='patient_num', how='left')

    # rank map (K=100)
    sc   = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}
    K    = 100

    # pairs + filters
    pairs = tmp[['patient_num','age','risk','sum_weights','score','uncertainty','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs['unc_sum']    = pairs['uncertainty_i'] + pairs['uncertainty_j']

    pairs = pairs[(pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&(pairs['score_diff']>=min_score_diff) &
                  pairs.apply(lambda r: _allowed(int(r.patient_num_i), int(r.patient_num_j),
                                                 patient_counter, iter_counter, max_global, max_per_iter), axis=1)]
    if pairs.empty: 
        return [], patient_counter, iter_counter, group_counter

    # base informativeness
    proximity   = (1 - _norm(pairs['score_diff']))
    uncertainty = _norm(pairs['unc_sum'])
    base_raw    = (1 - gamma_uncert) * proximity + gamma_uncert * uncertainty
    base_norm   = _norm(base_raw)

    # soft topness
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['combined'] = 0.6 * base_norm + 0.4 * topness

    # diversity penalty
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['combined']   *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    df_sorted = pairs.sort_values('combined', ascending=False).reset_index(drop=True)

    # 70/30 exploit/explore
    min_pc   = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask= ((df_sorted['group_count'] <= 1) |
                df_sorted['patient_num_i'].isin(rare_pat) |
                df_sorted['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, df_sorted, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)


# -------------------------------- RankNet-4: QBC (ועדה) + 70/30 פנימי --------------------------------
def suggest_most_uncertain_pairs_ranknet4(
    model: nn.Module,
    patient_df: pd.DataFrame,
    rec_weight_dict: dict,
    top_n: int,
    *,
    min_score_diff: float = 0.1,
    age_diff_thresh: float = 5,
    risk_diff_thresh: float = 1,
    gamma_uncert: float = 0.5,
    num_mc: int = 10,
    max_pairs_per_patient: int = 5,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None,
    iter_counter: Counter | None = None,
    max_global: int = 4,
    max_per_iter: int = 2,
    max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_counter: Counter | None = None,
    group_age_bin: float = 10,
    group_risk_bin: float = 3,
    rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter or Counter()
    group_counter   = group_counter or Counter()

    base = align_feature_columns_safe(df_train, XI)
    tmp  = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)

    mc_preds = _ranknet_mc_scores(model, base[['patient_num'] + XI], num_mc=num_mc)
    mean_scores = mc_preds.mean(axis=0)
    variance    = mc_preds.var(axis=0)

    sc_df = pd.DataFrame({'patient_num': base['patient_num'].to_numpy(),
                          'score': mean_scores,
                          'uncertainty': variance})
    tmp = tmp.drop(columns=['score']).merge(sc_df, on='patient_num', how='left')

    # Rank map (K=100)
    sc   = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}
    K    = 100

    pairs = tmp[['patient_num','age','risk','sum_weights','score','uncertainty','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs['unc_sum']    = pairs['uncertainty_i'] + pairs['uncertainty_j']

    pairs = pairs[(pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&(pairs['score_diff']>=min_score_diff) &
                  pairs.apply(lambda r: _allowed(int(r.patient_num_i), int(r.patient_num_j),
                                                 patient_counter, iter_counter, max_global, max_per_iter), axis=1)]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    # Base
    proximity   = (1 - _norm(pairs['score_diff']))
    uncertainty = _norm(pairs['unc_sum'])
    base_raw    = (1 - gamma_uncert) * proximity + gamma_uncert * uncertainty
    base_norm   = _norm(base_raw)

    # Topness
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['combined'] = 0.6 * base_norm + 0.4 * topness

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['combined']   *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    # 70/30 split
    pairs = pairs.sort_values('combined', ascending=False)
    top_cut = max(1, int(round(top_n * 0.7)))
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a,b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_cut: break
    if len(selected) < top_n:
        need = top_n - len(selected)
        under = pairs[pairs['group_count'] <= 1]
        under = under if not under.empty else pairs
        for r in under.itertuples(index=False):
            a,b = int(r.patient_num_i), int(r.patient_num_j)
            if (a,b) in selected: continue
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a,b)); per[a]+=1; per[b]+=1
                need -= 1
                if need <= 0: break
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter, group_age_bin, group_risk_bin)

# --- RankNet (5) Top-K by score ---------------------------------
def suggest_most_uncertain_pairs_ranknet5_topk(
    model: 'nn.Module', patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 100, min_score_diff: float = 0.02, max_score_diff: float = 0.35,
    age_diff_thresh=None, risk_diff_thresh=None,  # kept
    max_pairs_per_patient: int = 3,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3,
    rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    tmp = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
    sc = tmp.copy().sort_values('score', ascending=False).reset_index(drop=True)
    top_ids = set(sc.head(K)['patient_num'].tolist())
    rank    = {pid: idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    pairs = pairs[(pairs['score_diff'] <= max_score_diff) &
                  (pairs['patient_num_i'].isin(top_ids) | pairs['patient_num_j'].isin(top_ids))]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    pairs['top_bonus'] = (
        (K + 1 - pd.Series(pairs['patient_num_i']).map(rank).clip(1, K + 1)) +
        (K + 1 - pd.Series(pairs['patient_num_j']).map(rank).clip(1, K + 1))
    )
    pairs['score_sel'] = 0.6 * (1 - _norm(pairs['score_diff'])) + 0.4 * _norm(pairs['top_bonus'])

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a,b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    if len(selected) < top_n:
        selected, _ = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=False
        )
    if len(selected) < top_n:
        selected, _ = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=True
        )

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

# -------------------------------- RankNet-5 7030 --------------------------------
def suggest_most_uncertain_pairs_ranknet5_topk_7030(
    model: 'nn.Module', patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 100, min_score_diff: float = 0.02, max_score_diff: float = 0.35,
    age_diff_thresh=None, risk_diff_thresh=None,
    max_pairs_per_patient: int = 3,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3,
    rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    sc = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
    sc = sc.sort_values('score', ascending=False).reset_index(drop=True)

    top_ids = set(sc.head(K)['patient_num'].tolist())
    rank    = {pid: idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    pairs = pairs[(pairs['score_diff'] <= max_score_diff) &
                  (pairs['patient_num_i'].isin(top_ids) | pairs['patient_num_j'].isin(top_ids))]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    pairs['top_bonus'] = (
        (K + 1 - pd.Series(pairs['patient_num_i']).map(rank).clip(1, K + 1)) +
        (K + 1 - pd.Series(pairs['patient_num_j']).map(rank).clip(1, K + 1))
    )
    pairs['score_sel'] = 0.6 * (1 - _norm(pairs['score_diff'])) + 0.4 * _norm(pairs['top_bonus'])

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    df_sorted = pairs.sort_values('score_sel', ascending=False).reset_index(drop=True)

    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = (df_sorted['group_count'] <= 1) | df_sorted['patient_num_i'].isin(rare_pat) | df_sorted['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)

    per = defaultdict(int)
    for a,b in selected: per[a]+=1; per[b]+=1
    union_df = [df_sorted]

    if len(selected) < top_n:
        selected, pool1 = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=False
        ); 
        if pool1 is not None and not pool1.empty: union_df.append(pool1)

    if len(selected) < top_n:
        selected, pool2 = _topk_fill_more_pairs(
            sc, selected, per, top_n, max_pairs_per_patient,
            patient_counter=patient_counter, iter_counter=iter_counter,
            max_global=max_global, max_per_iter=max_per_iter,
            K=K, rank=rank,
            min_score_diff=min_score_diff, max_score_diff=max_score_diff,
            group_counter=group_counter, max_group_uses=max_group_uses,
            group_penalty_strength=group_penalty_strength,
            group_age_bin=group_age_bin, group_risk_bin=group_risk_bin,
            relax_min=True
        )
        if pool2 is not None and not pool2.empty: union_df.append(pool2)

    pairs_for_finalize = pd.concat(union_df, axis=0, ignore_index=True)
    return _finalize_and_update_counters(selected, pairs_for_finalize, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)

# -------------------------------- RankNet-6: "SHAP-like" (Saliency cosine) + _7030 --------------------------------
def suggest_most_uncertain_pairs_ranknet6_shap(
    model: nn.Module, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_score_diff: float = 0.40, max_pairs_per_patient: int = 3,
    age_diff_thresh=None, risk_diff_thresh=None,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    base = align_feature_columns_safe(df_train, XI)
    tmp  = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
    sc   = tmp.copy(); sc['idx'] = np.arange(len(sc))

    contribs = _ranknet_grad_attribution(model, base[['patient_num'] + XI])
    norms = np.maximum(1e-12, np.sqrt((contribs**2).sum(axis=1)))

    # Rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter
    pairs = pairs[(pairs['score_diff'] <= max_score_diff)]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    v_i = contribs[pairs['idx_i'].values]
    v_j = contribs[pairs['idx_j'].values]
    cos = (v_i * v_j).sum(axis=1) / (norms[pairs['idx_i'].values] * norms[pairs['idx_j'].values])
    dis = 1 - np.clip(cos, -1, 1)

    base_raw  = 0.6 * _norm(dis) + 0.4 * (1 - _norm(pairs['score_diff']))
    base_norm = _norm(base_raw)

    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['score_sel'] = 0.6 * base_norm + 0.4 * topness

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a, b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter, group_age_bin, group_risk_bin)

def suggest_most_uncertain_pairs_ranknet6_shap_7030(
    model: nn.Module, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_score_diff: float = 0.40, max_pairs_per_patient: int = 3,
    age_diff_thresh=None, risk_diff_thresh=None,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    base = align_feature_columns_safe(df_train, XI)
    tmp  = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
    sc   = tmp.copy(); sc['idx'] = np.arange(len(sc))

    contribs = _ranknet_grad_attribution(model, base[['patient_num'] + XI])
    norms = np.maximum(1e-12, np.sqrt((contribs**2).sum(axis=1)))

    # Rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100

    pairs = _pairs_from_tmp(sc, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter
    pairs = pairs[(pairs['score_diff'] <= max_score_diff)]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    v_i = contribs[pairs['idx_i'].values]
    v_j = contribs[pairs['idx_j'].values]
    cos = (v_i * v_j).sum(axis=1) / (norms[pairs['idx_i'].values] * norms[pairs['idx_j'].values])
    dis = 1 - np.clip(cos, -1, 1)

    base_raw  = 0.6 * _norm(dis) + 0.4 * (1 - _norm(pairs['score_diff']))
    base_norm = _norm(base_raw)

    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs = pairs.assign(score_sel=(0.6 * base_norm + 0.4 * topness)).sort_values('score_sel', ascending=False).reset_index(drop=True)

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    min_pc   = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = {pid for pid,c in patient_counter.items() if c <= min_pc}
    rare_mask= ((pairs['group_count'] <= 1) |
                pairs['patient_num_i'].isin(rare_pat) |
                pairs['patient_num_j'].isin(rare_pat))
    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter, group_age_bin, group_risk_bin)

# -------------------------------- RankNet-7: Facility + _7030 --------------------------------
def suggest_most_uncertain_pairs_ranknet7_facility(
    model: nn.Module, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, candidate_pool: int = 2000, min_score_diff: float = 0.02,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, group_counter: Counter | None = None,
    max_group_uses: int = 3, group_penalty_strength: float = 0.3, group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    # Rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100

    pairs['prio'] = (1 - _norm(pairs['score_diff']))
    pairs = pairs.sort_values('prio', ascending=False).head(candidate_pool).copy()

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pen = ((pairs['group_count'] / (max_group_uses or 1)).clip(0, 1)).to_numpy()

    # Topness per pair
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj)).to_numpy()

    emb = _facility_embedding(pairs)
    sim = emb @ emb.T

    order = np.argsort(-sim.sum(axis=1))
    selected_idx, covered = [], np.zeros(sim.shape[0])
    per = defaultdict(int)
    for idx in order:
        i, j = int(pairs.iloc[idx].patient_num_i), int(pairs.iloc[idx].patient_num_j)
        if per[i] >= max_pairs_per_patient or per[j] >= max_pairs_per_patient:
            continue
        gain = np.maximum(0, sim[:, idx] - covered).sum()
        # Soft boost for topness (40%)
        gain *= (1 + 0.4 * topness[idx])
        # Group penalty
        gain *= (1 - group_penalty_strength * pen[idx])
        if gain <= 0:
            continue
        selected_idx.append(idx)
        covered = np.maximum(covered, sim[:, idx])
        per[i]+=1; per[j]+=1
        if len(selected_idx) >= top_n: break

    selected = [(int(pairs.iloc[t].patient_num_i), int(pairs.iloc[t].patient_num_j)) for t in selected_idx]
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter, group_age_bin, group_risk_bin)


def suggest_most_uncertain_pairs_ranknet7_facility_7030(
    model: nn.Module, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, candidate_pool: int = 2000, min_score_diff: float = 0.02,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, group_counter: Counter | None = None,
    max_group_uses: int = 3, group_penalty_strength: float = 0.3, group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    # Rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100

    pairs['prio'] = (1 - _norm(pairs['score_diff']))
    pairs = pairs.sort_values('prio', ascending=False).head(candidate_pool).copy()

    emb = _facility_embedding(pairs)
    sim = emb @ emb.T
    centrality = sim.sum(axis=1)

    # Soft topness
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pen = ((pairs['group_count']/(max_group_uses or 1)).clip(0,1)).to_numpy()

    pairs = pairs.assign(score_sel=(0.6 * _norm(centrality) + 0.4 * topness)).sort_values('score_sel', ascending=False).reset_index(drop=True)
    pairs['score_sel'] *= (1 - group_penalty_strength * pen)

    min_pc   = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = ((pairs['group_count'] <= 1) |
                 pairs['patient_num_i'].isin(rare_pat) |
                 pairs['patient_num_j'].isin(rare_pat))
    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter, group_age_bin, group_risk_bin)

# -------------------------------- RankNet-8: Stability (MC-dropout flip-rate) + _7030 --------------------------------
def suggest_most_uncertain_pairs_ranknet8_stability(
    model: nn.Module, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, num_trials: int = 20, max_pairs_per_patient: int = 3,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    base = align_feature_columns_safe(df_train, XI)
    tmp  = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
    mc_preds = _ranknet_mc_scores(model, base[['patient_num'] + XI], num_mc=num_trials)
    base_margin = mc_preds.mean(axis=0)

    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    pid_to_pos = {pid:i for i, pid in enumerate(base['patient_num'].to_numpy())}
    flips = np.zeros(len(pairs), dtype=float)
    for t in range(num_trials):
        si = mc_preds[t, [pid_to_pos[int(x)] for x in pairs['patient_num_i'].values]]
        sj = mc_preds[t, [pid_to_pos[int(x)] for x in pairs['patient_num_j'].values]]
        base_diff = (base_margin[[pid_to_pos[int(x)] for x in pairs['patient_num_i'].values]] -
                     base_margin[[pid_to_pos[int(x)] for x in pairs['patient_num_j'].values]])
        flips += (np.sign(si - sj) != np.sign(base_diff)).astype(float)

    pairs['flip_rate'] = flips / float(num_trials)

    # Rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100

    base_norm = _norm(pairs['flip_rate'])
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['score_sel'] = 0.6 * base_norm + 0.4 * topness

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count']/(max_group_uses or 1)).clip(0,1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a,b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter, age_diff_thresh, risk_diff_thresh)

def suggest_most_uncertain_pairs_ranknet8_stability_7030(
    model: nn.Module, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, num_trials: int = 20, max_pairs_per_patient: int = 3,
    age_diff_thresh=None, risk_diff_thresh=None,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    base = align_feature_columns_safe(df_train, XI)
    tmp  = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
    mc_preds = _ranknet_mc_scores(model, base[['patient_num'] + XI], num_mc=num_trials)
    base_margin = mc_preds.mean(axis=0)

    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    pid_to_pos = {pid:i for i, pid in enumerate(base['patient_num'].to_numpy())}
    flips = np.zeros(len(pairs), dtype=float)
    for t in range(num_trials):
        si = mc_preds[t, [pid_to_pos[int(x)] for x in pairs['patient_num_i'].values]]
        sj = mc_preds[t, [pid_to_pos[int(x)] for x in pairs['patient_num_j'].values]]
        base_diff = (base_margin[[pid_to_pos[int(x)] for x in pairs['patient_num_i'].values]] -
                     base_margin[[pid_to_pos[int(x)] for x in pairs['patient_num_j'].values]])
        flips += (np.sign(si - sj) != np.sign(base_diff)).astype(float)

    pairs['flip_rate'] = flips / float(num_trials)

    # Rank map (K=100)
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100

    base_norm = _norm(pairs['flip_rate'])
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    df_sorted = pairs.assign(score_sel=(0.6 * base_norm + 0.4 * topness)).sort_values('score_sel', ascending=False).reset_index(drop=True)

    df_sorted['group_key']   = df_sorted.apply(lambda r: _group_key(r, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    df_sorted['group_count'] = df_sorted['group_key'].map(group_counter).fillna(0).astype(int)
    df_sorted['score_sel']  *= (1 - group_penalty_strength * (df_sorted['group_count']/(max_group_uses or 1)).clip(0,1))

    min_pc   = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = {pid for pid,c in patient_counter.items() if c <= min_pc}
    rare_mask = ((df_sorted['group_count'] <= 1) |
                 df_sorted['patient_num_i'].isin(rare_pat) |
                 df_sorted['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, df_sorted, patient_counter, iter_counter, group_counter, group_age_bin, group_risk_bin)

# -------------------------------- RankNet-9: Stratified quotas --------------------------------
def suggest_most_uncertain_pairs_ranknet9_stratified(
    model: nn.Module, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None, patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2, group_counter: Counter | None = None,
    max_group_uses: int = 3, group_penalty_strength: float = 0.0, group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    rng = rng or np.random.default_rng(42)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter(); group_counter = group_counter or Counter()

    tmp = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    # Base inner score
    rec_div = [_jaccard(r.rec_set_i, r.rec_set_j) for r in pairs.itertuples(index=False)]
    pairs['inner'] = 0.5*(1 - _norm(pairs['score_diff'])) + 0.3*_norm(pairs['sum_weights_i'] + pairs['sum_weights_j']) + 0.2*_norm(pd.Series(rec_div))

    # Rank map (K=100) and soft topness
    sc_rank = tmp[['patient_num','score']].copy().sort_values('score', ascending=False).reset_index(drop=True)
    rank = {int(pid): idx for idx, pid in enumerate(sc_rank['patient_num'].tolist(), start=1)}
    K    = 100
    ti = pd.Series(pairs['patient_num_i'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    tj = pd.Series(pairs['patient_num_j'].astype(int)).map(rank).fillna(K+1).clip(1, K+1)
    topness = _norm((K + 1 - ti) + (K + 1 - tj))

    pairs['inner_top'] = 0.6 * _norm(pairs['inner']) + 0.4 * topness
    pairs['group_key'] = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)

    groups = list(pairs['group_key'].value_counts().index)
    if not groups: return [], patient_counter, iter_counter, group_counter

    q = max(1, int(math.ceil(top_n / float(len(groups)))))
    selected, per = [], defaultdict(int)
    for g in groups:
        sub = pairs[pairs['group_key']==g].sort_values('inner_top', ascending=False)
        cnt = 0
        for r in sub.itertuples(index=False):
            a,b = int(r.patient_num_i), int(r.patient_num_j)
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a,b)); per[a]+=1; per[b]+=1; cnt += 1
                if cnt >= q or len(selected) >= top_n: break
        if len(selected) >= top_n: break

    return _finalize_and_update_counters(selected[:top_n], pairs, patient_counter, iter_counter, group_counter, age_diff_thresh, risk_diff_thresh)

# -------------------------------- RankNet-13/14: DPP + DPP 70/30 --------------------------------
def suggest_most_uncertain_pairs_ranknet13_dpp(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    rng = rng or np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    selected, union_df = _dpp_with_relaxation(
        _build_tmp_df_ranknet, model, df_train, rec_weight_dict, top_n,
        min_score_diff=min_score_diff,
        patient_counter=patient_counter, iter_counter=iter_counter,
        max_global=max_global, max_per_iter=max_per_iter,
        max_pairs_per_patient=max_pairs_per_patient,
        group_counter=group_counter, max_group_uses=max_group_uses,
        group_penalty_strength=group_penalty_strength, group_bonus_strength=group_bonus_strength,
        group_age_bin=group_age_bin, group_risk_bin=group_risk_bin, rng=rng
    )
    return _finalize_and_update_counters(selected, union_df, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)
    
def suggest_most_uncertain_pairs_ranknet14_dpp_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    rng = rng or np.random.default_rng(123)
    df_train        = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    sc = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
    tmp = sc.copy()

    pairs = _pairs_from_tmp(tmp, patient_counter, iter_counter, max_global, max_per_iter, min_score_diff)
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    emb  = _pair_embedding_for_dpp(pairs)
    unc  = pd.Series(1 - _norm(pairs['score_diff']), index=pairs.index)
    clin = pd.Series(_norm(pairs['sum_weights_i'] + pairs['sum_weights_j']), index=pairs.index)
    weights = (0.6*unc + 0.4*clin).to_numpy()

    pairs = pairs.copy()
    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=group_age_bin, risk_bin=group_risk_bin), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    used_frac = (pairs['group_count'] / (max_group_uses or 1)).clip(0, 1).to_numpy()
    penalty = (1 - group_penalty_strength * used_frac)
    bonus   = (1 + group_bonus_strength * (1 - used_frac))
    weights = weights * penalty * bonus

    idxs = _dpp_greedy_map(emb, weights, max(top_n, 1)*3, rng)
    cand = pairs.iloc[idxs].copy()
    cand = cand.assign(score_sel=(0.6*unc.loc[cand.index].to_numpy() + 0.4*clin.loc[cand.index].to_numpy()))
    cand = cand.sort_values('score_sel', ascending=False)

    others = pairs.drop(index=cand.index, errors='ignore').copy()
    others = others.assign(score_sel=(0.6*unc.loc[others.index] + 0.4*clin.loc[others.index]))
    others = others.sort_values('score_sel', ascending=False)

    df_sorted = pd.concat([cand, others], axis=0, ignore_index=True)

    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = (df_sorted['group_count'] <= 1) | df_sorted['patient_num_i'].isin(rare_pat) | df_sorted['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask)

    union_df = [df_sorted]
    if len(selected) < top_n:
        tmp_rel = _build_tmp_df_ranknet(model, df_train, rec_weight_dict)
        pairs_rel = _pairs_from_tmp(tmp_rel, patient_counter, iter_counter, max_global, max_per_iter, max(0.0, min_score_diff*0.5))
        if not pairs_rel.empty:
            u  = pd.Series(1 - _norm(pairs_rel['score_diff']), index=pairs_rel.index)
            cl = pd.Series(_norm(pairs_rel['sum_weights_i'] + pairs_rel['sum_weights_j']), index=pairs_rel.index)
            pairs_rel = pairs_rel.assign(score_sel=(0.6*u + 0.4*cl)).sort_values('score_sel', ascending=False)
            union_df.append(pairs_rel)
            per = defaultdict(int)
            for a,b in selected: per[a]+=1; per[b]+=1
            selset = set(selected)
            for r in pairs_rel.itertuples(index=False):
                if len(selected) >= top_n: break
                a,b = int(r.patient_num_i), int(r.patient_num_j)
                if (a,b) in selset: continue
                if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                    selected.append((a,b)); per[a]+=1; per[b]+=1
                    selset.add((a,b))

    pairs_for_finalize = pd.concat(union_df, axis=0, ignore_index=True)
    return _finalize_and_update_counters(selected, pairs_for_finalize, patient_counter, iter_counter, group_counter,
                                         group_age_bin, group_risk_bin)
