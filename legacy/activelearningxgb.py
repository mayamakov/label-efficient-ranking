# -*- coding: utf-8 -*-
"""
Active-Learning Pair Selection for XGBoost - unified module
כולל אסטרטגיות XGB-5..XGB-14 + גרסאות 70/30, עם כלי עזר.
הקוד אינו תלוי בפונקציות חיצוניות ומכיל את כל ה-helpers הדרושים.

נדרש: pandas, numpy, xgboost
"""

from __future__ import annotations
import math
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from typing import Tuple, List, Dict, Any, Iterable, Optional
import xgboost as xgb


# ──────────────────────────────────────────────────────────────────────────────
# 0) UTILITIES (self-contained)
# ──────────────────────────────────────────────────────────────────────────────

def _norm(x: Iterable[float], eps: float = 1e-9) -> np.ndarray:
    """נרמול ל-[0,1], בטוח לנא/קבועים."""
    arr = np.asarray(x, dtype=float)
    m, M = np.nanmin(arr), np.nanmax(arr)
    if not np.isfinite(m) or not np.isfinite(M) or abs(M - m) < eps:
        return np.zeros_like(arr, dtype=float)
    return (arr - m) / (M - m + eps)

def _allowed(i: int, j: int,
             patient_counter: Counter,
             iter_counter: Counter,
             max_global: int,
             max_per_iter: int) -> bool:
    """
    בדיקת מגבלות שימוש:
    - כמה פעמים כלליות (patient_counter) מותר לכל מטופל.
    - כמה פעמים באיטרציה הנוכחית (iter_counter) מותר לכל מטופל.
    """
    return (patient_counter[i] < max_global and
            patient_counter[j] < max_global and
            iter_counter[i] < max_per_iter and
            iter_counter[j] < max_per_iter)

def _extract_rec_set_and_weight(row: pd.Series, rec_weight_dict: Dict[str, float]) -> Tuple[tuple, float]:
    """
    הפקה גמישה של סט ההמלצות ומשקלן הכולל:
    - עמודות recX בינאריות (0/1) – לפי מפתחות rec_weight_dict.
    - או עמודה 'recommendations' (list[str]).
    - או 'recommendations_num' (list[int|str], נתרגם ל-'rec{num}' כשצריך).
    """
    recs = []
    # 1) recX columns
    for k in rec_weight_dict.keys():
        if k in row.index:
            try:
                if int(row[k]) == 1:
                    recs.append(k)
            except Exception:
                pass
    # 2) 'recommendations' list[str]
    if not recs and 'recommendations' in row.index and isinstance(row['recommendations'], (list, tuple)):
        for r in row['recommendations']:
            rs = str(r).strip().lower()
            if rs in rec_weight_dict:
                recs.append(rs)
    # 3) 'recommendations_num' list[int|str]
    if not recs and 'recommendations_num' in row.index and isinstance(row['recommendations_num'], (list, tuple)):
        for r in row['recommendations_num']:
            rs = str(r).strip().lower()
            if rs in rec_weight_dict:
                recs.append(rs)
            else:
                try:
                    rv = int(r)
                    key = f"rec{rv}"
                    if key in rec_weight_dict:
                        recs.append(key)
                except Exception:
                    pass

    recs = tuple(sorted(set(recs)))
    w = float(sum(rec_weight_dict.get(r, 0.0) for r in recs))
    return recs, w

def _build_tmp_df_xgb(model, df_train: pd.DataFrame, rec_weight_dict: Dict[str, float]) -> Tuple[pd.DataFrame, xgb.DMatrix, pd.DataFrame]:
    """
    בונה:
    - base: תת-DataFrame עם עמודות מזוהות (patient_num, age, risk, rec_set, sum_weights).
    - dmat: XGBoost DMatrix על בסיס עמודות פיצ'רים נומריות (למעט patient_num).
    - tmp: base + 'score' (margin) של המודל.

    נזהה עמודות פיצ'ר כנומריות וכלול הכל (כולל recX, age, risk) למעט מזהים.
    """
    required = ['patient_num', 'age', 'risk']
    for col in required:
        if col not in df_train.columns:
            raise ValueError(f"Missing required column: {col}")

    # הפקת rec_set + sum_weights
    rec_sets, sums = [], []
    for _, row in df_train.iterrows():
        rset, sw = _extract_rec_set_and_weight(row, rec_weight_dict)
        rec_sets.append(rset)
        sums.append(sw)

    base = df_train.copy().reset_index(drop=True)
    base['rec_set'] = rec_sets
    base['sum_weights'] = sums

    # זיהוי פיצ'רים נומריים לפלטפורמה (למעט מזהים מובהקים)
    exclude = {'patient_num', 'sum_weights', 'score'}  # score exists only later, but harmless

    feature_cols = [c for c in base.columns
                    if c not in exclude and pd.api.types.is_numeric_dtype(base[c])]

    dmat = xgb.DMatrix(base[feature_cols].values, feature_names=[str(c) for c in feature_cols])

    # raw margin prediction
    score = _xgb_predict_raw(model, dmat)
    tmp = base.copy()
    tmp['score'] = score
    return base, dmat, tmp

def _xgb_predict_raw(model, dmat: xgb.DMatrix, best_nt: int = 0) -> np.ndarray:
    """תחזית margin ממודל XGBoost (סקילרן-עטיפה או Booster)."""
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    kwargs = dict(output_margin=True)
    if best_nt and best_nt > 0:
        kwargs['ntree_limit'] = best_nt  # אע"פ שמסומן deprecated, עובד כחיווי "עד עץ N"
    pred = booster.predict(dmat, **kwargs)
    return np.asarray(pred, dtype=float)

def _per_tree_matrix(model, dmat: xgb.DMatrix) -> np.ndarray:
    """
    תרומות per-tree לכל דגימה: מטריצה [T, N].
    ממומש ע"י הפרש מצטבר: pred(@t) - pred(@t-1). O(T*N) - מתאים ל-N קטן/בינוני.
    """
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    # הערכת מספר עצים
    try:
        T = int(booster.trees_to_dataframe()['Tree'].max() + 1)
    except Exception:
        T = getattr(booster, 'num_boosted_rounds', None) or 0
        if not T:
            T = 200

    contribs = []
    prev = None
    for t in range(1, T + 1):
        cur = booster.predict(dmat, output_margin=True, ntree_limit=t)
        cur = np.asarray(cur, dtype=float)
        if prev is None:
            contribs.append(cur.copy())
        else:
            contribs.append(cur - prev)
        prev = cur
    return np.vstack(contribs)  # [T, N]

def _jaccard(a: Iterable[Any], b: Iterable[Any]) -> float:
    """מרחק Jaccard (1 - Jaccard similarity)."""
    A, B = set(a), set(b)
    if not A and not B:
        return 0.0
    return 1.0 - (len(A & B) / float(len(A | B)))

def _group_key(rowlike, age_bin: float = 10, risk_bin: float = 3) -> Tuple[Any, int, int]:
    """
    מפתח קבוצה ל-diversity:
    - זהות סטים של המלצות (ללא סדר) עבור שני המטופלים (מסודר לזוג בלתי מסודר).
    - ביני הפרשים של age ו-risk.
    """
    rec_i = tuple(sorted(set(rowlike.rec_set_i if hasattr(rowlike, 'rec_set_i') else rowlike['rec_set_i'])))
    rec_j = tuple(sorted(set(rowlike.rec_set_j if hasattr(rowlike, 'rec_set_j') else rowlike['rec_set_j'])))
    pair = tuple(sorted((rec_i, rec_j)))
    age_diff = float(getattr(rowlike, 'age_diff', rowlike['age_diff']))
    risk_diff = float(getattr(rowlike, 'risk_diff', rowlike['risk_diff']))
    return (pair, int(age_diff // age_bin), int(risk_diff // risk_bin))

def _select_exploit_explore_7030(df_sorted: pd.DataFrame,
                                 top_n: int,
                                 max_pairs_per_patient: int,
                                 rng: Optional[np.random.Generator] = None,
                                 rare_mask: Optional[pd.Series] = None) -> List[Tuple[int, int]]:
    """
    בחירת זוגות עם caps לזוגות-למטופל, 70% exploitation מהחלק העליון,
    ו-30% exploration מזוגות "נדירים" (לפי rare_mask אם סופק; אחרת משאר הרשימה).
    מצופה: df_sorted מכיל עמודות 'patient_num_i','patient_num_j'.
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
    """עדכון כל הקאונטרים + החזרת תוצאה אחידה."""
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


# ──────────────────────────────────────────────────────────────────────────────
# 1) XGB-5 - Top-K Margin Focus (+ גרסת 70/30)
# ──────────────────────────────────────────────────────────────────────────────

def suggest_most_uncertain_pairs_xgb5_topk(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 50, min_score_diff: float = 0.02, max_score_diff: float = 0.35,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    """
    בחירת זוגות עם פוקוס על ה"טופ": לפחות אחד בטופ-K של הדירוג, ומרג'ין קטן.
    """
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy().sort_values('score', ascending=False)
    top_ids = set(sc.head(K)['patient_num'].tolist())
    rank = {pid: idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()

    mask = (
        (pairs['sum_weights_i'] > 0) & (pairs['sum_weights_j'] > 0) &
        (pairs['score_diff'] >= min_score_diff) & (pairs['score_diff'] <= max_score_diff) &
        (pairs['patient_num_i'].isin(top_ids) | pairs['patient_num_j'].isin(top_ids)) &
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']), int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    )
    pairs = pairs[mask]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    pairs['top_bonus'] = (
        (K + 1 - pd.Series(pairs['patient_num_i']).map(rank).clip(1, K + 1)) +
        (K + 1 - pd.Series(pairs['patient_num_j']).map(rank).clip(1, K + 1))
    )
    pairs['score_sel'] = 0.6 * (1 - _norm(pairs['score_diff'])) + 0.4 * _norm(pairs['top_bonus'])

    # גיוון קבוצתי
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel'] *= (1 - group_penalty_strength * (pairs['group_count'] / max_group_uses).clip(0, 1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    # בחירה עם caps
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a, b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n:
                break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)

def suggest_most_uncertain_pairs_xgb5_topk_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 50, min_score_diff: float = 0.02, max_score_diff: float = 0.35,
    max_pairs_per_patient: int = 3, age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.3,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    """כמו XGB-5, אך עם 70/30 (עם rare-mask)."""
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy().sort_values('score', ascending=False)
    top_ids = set(sc.head(K)['patient_num'].tolist())
    rank = {pid: idx for idx, pid in enumerate(sc['patient_num'].tolist(), start=1)}

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()

    mask = (
        (pairs['sum_weights_i'] > 0) & (pairs['sum_weights_j'] > 0) &
        (pairs['score_diff'] >= min_score_diff) & (pairs['score_diff'] <= max_score_diff) &
        (pairs['patient_num_i'].isin(top_ids) | pairs['patient_num_j'].isin(top_ids)) &
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']), int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    )
    pairs = pairs[mask]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    pairs['top_bonus'] = (
        (K + 1 - pd.Series(pairs['patient_num_i']).map(rank).clip(1, K + 1)) +
        (K + 1 - pd.Series(pairs['patient_num_j']).map(rank).clip(1, K + 1))
    )
    pairs['score_sel'] = 0.6 * (1 - _norm(pairs['score_diff'])) + 0.4 * _norm(pairs['top_bonus'])

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count'] / max_group_uses).clip(0, 1))
    pairs = pairs.sort_values('score_sel', ascending=False)

    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = set([pid for pid, c in patient_counter.items() if c <= min_pc])
    rare_mask = (pairs['group_count'] <= 1) | (pairs['patient_num_i'].isin(rare_pat)) | (pairs['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)


# ──────────────────────────────────────────────────────────────────────────────
# 2) XGB-6 - SHAP Dissonance (+ 70/30)
# ──────────────────────────────────────────────────────────────────────────────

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
    """
    בוחר זוגות עם ציון דומה אך וקטורי תרומות שונים - קוסינוס נמוך בין pred_contribs.
    """
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    contribs = booster.predict(dmat, pred_contribs=True)   # [N, F+1] inc. bias
    if contribs.ndim != 2:
        contribs = np.asarray(contribs).reshape(-1, 1)
    contribs = contribs[:, :-1] if contribs.shape[1] > 1 else contribs  # הסרת bias

    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy()
    sc['idx'] = np.arange(len(sc))
    norms = np.maximum(1e-12, np.sqrt((contribs**2).sum(axis=1)))

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()

    mask = (
        (pairs['sum_weights_i'] > 0) & (pairs['sum_weights_j'] > 0) &
        (pairs['score_diff'] >= min_score_diff) & (pairs['score_diff'] <= max_score_diff) &
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']), int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    )
    pairs = pairs[mask]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    v_i = contribs[pairs['idx_i'].values]
    v_j = contribs[pairs['idx_j'].values]
    cos = (v_i * v_j).sum(axis=1) / (norms[pairs['idx_i'].values] * norms[pairs['idx_j'].values])
    cos = np.clip(cos, -1, 1)
    dis = 1 - cos  # dissimilarity ↑

    pairs['shap_dis'] = dis
    pairs['score_sel'] = 0.6 * _norm(pairs['shap_dis']) + 0.4 * (1 - _norm(pairs['score_diff']))

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count'] / max_group_uses).clip(0, 1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    # caps
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a, b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n:
                break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)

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
    """כמו XGB-6, אך עם 70/30 (עם rare-mask) + ענישת group לפני המיון."""
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    contribs = booster.predict(dmat, pred_contribs=True)
    if contribs.ndim != 2:
        contribs = np.asarray(contribs).reshape(-1, 1)
    contribs = contribs[:, :-1] if contribs.shape[1] > 1 else contribs

    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy()
    sc['idx'] = np.arange(len(sc))
    norms = np.maximum(1e-12, np.sqrt((contribs**2).sum(axis=1)))

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()

    mask = (
        (pairs['sum_weights_i'] > 0) & (pairs['sum_weights_j'] > 0) &
        (pairs['score_diff'] >= min_score_diff) & (pairs['score_diff'] <= max_score_diff) &
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']), int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    )
    pairs = pairs[mask]
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    v_i = contribs[pairs['idx_i'].values]
    v_j = contribs[pairs['idx_j'].values]
    cos = (v_i * v_j).sum(axis=1) / (norms[pairs['idx_i'].values] * norms[pairs['idx_j'].values])
    cos = np.clip(cos, -1, 1)
    dis = 1 - cos

    pairs['shap_dis']  = dis
    pairs['score_sel'] = 0.6 * _norm(pairs['shap_dis']) + 0.4 * (1 - _norm(pairs['score_diff']))

    # גיוון + ענישת group לפני המיון
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count'] / max_group_uses).clip(0, 1))

    pairs = pairs.sort_values('score_sel', ascending=False)

    # rare-mask + 70/30
    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = set([pid for pid, c in patient_counter.items() if c <= min_pc])
    rare_mask = (pairs['group_count'] <= 1) | (pairs['patient_num_i'].isin(rare_pat)) | (pairs['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)



# ──────────────────────────────────────────────────────────────────────────────
# 3) XGB-7 - Facility-Location Diversity (+ 70/30)
# ──────────────────────────────────────────────────────────────────────────────

def _build_candidate_pool_xgb1(model, df_train, rec_weight_dict,
                               pool_size: int,
                               min_score_diff: float,
                               age_diff_thresh: float, risk_diff_thresh: float,
                               patient_counter: Counter, iter_counter: Counter,
                               max_global: int, max_per_iter: int,
                               group_counter: Counter, max_group_uses: int,
                               group_penalty_strength: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    בונה מאגר מועמדים גדול (score_diff קטן, sum_weights>0, allowed, ענישה קבוצתית קלה),
    ומחזיר DataFrame מפורט של הזוגות + טבלת info לפי patient_num.
    """
    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    info = tmp.set_index('patient_num')[['age','risk','sum_weights','score','rec_set']]

    pairs = tmp[['patient_num','age','risk','sum_weights','score','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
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
    if pairs.empty:
        return pairs, info

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    # ניקוד פשוט כדי לדרג ולחתוך ל-pool_size:
    pairs['prio'] = (1 - _norm(pairs['score_diff'])) * (1 - 0.2 * (pairs['group_count'] / (max_group_uses or 1)).clip(0,1))
    pairs = pairs.sort_values('prio', ascending=False).head(pool_size)
    return pairs, info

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
    """
    Facility-Location Greedy: כיסוי מרחבי של זוגות (score_diff, age_diff, risk_diff, rec-set).
    """
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    pairs, info = _build_candidate_pool_xgb1(
        model, df_train, rec_weight_dict, candidate_pool, min_score_diff,
        age_diff_thresh, risk_diff_thresh, patient_counter, iter_counter, max_global, max_per_iter,
        group_counter, max_group_uses, group_penalty_strength
    )
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    # embedding לזוג: [norm(score_diff), norm(age_diff), norm(risk_diff), jaccard(rec_sets)]
    rec_jacc = []
    for r in pairs.itertuples(index=False):
        rec_jacc.append(_jaccard(r.rec_set_i, r.rec_set_j))
    emb = np.column_stack([
        _norm(pairs['score_diff']),
        _norm(pairs['age_diff']),
        _norm(pairs['risk_diff']),
        _norm(rec_jacc),
    ])
    emb = emb / np.maximum(1e-9, np.sqrt((emb**2).sum(axis=1, keepdims=True)))
    sim = emb @ emb.T

    # Greedy facility location + caps
    order = np.argsort(-sim.sum(axis=1))
    selected_idx, covered = [], np.zeros(sim.shape[0])
    per = defaultdict(int)
    for idx in order:
        i, j = int(pairs.iloc[idx].patient_num_i), int(pairs.iloc[idx].patient_num_j)
        if per[i] >= max_pairs_per_patient or per[j] >= max_pairs_per_patient:
            continue
        gain = np.maximum(0, sim[:, idx] - covered).sum()
        if gain <= 0:
            continue
        selected_idx.append(idx)
        covered = np.maximum(covered, sim[:, idx])
        per[i]+=1; per[j]+=1
        if len(selected_idx) >= top_n:
            break

    selected = [(int(pairs.iloc[t].patient_num_i), int(pairs.iloc[t].patient_num_j)) for t in selected_idx]
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)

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
    """כמו XGB-7, אך עם 70/30 (עם rare-mask)."""
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    pairs, info = _build_candidate_pool_xgb1(
        model, df_train, rec_weight_dict, candidate_pool, min_score_diff,
        age_diff_thresh, risk_diff_thresh, patient_counter, iter_counter, max_global, max_per_iter,
        group_counter, max_group_uses, group_penalty_strength
    )
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    # מרכזיות כסיגנל exploitation
    rec_jacc = []
    for r in pairs.itertuples(index=False):
        rec_jacc.append(_jaccard(r.rec_set_i, r.rec_set_j))
    emb = np.column_stack([
        _norm(pairs['score_diff']),
        _norm(pairs['age_diff']),
        _norm(pairs['risk_diff']),
        _norm(rec_jacc),
    ])
    emb = emb / np.maximum(1e-9, np.sqrt((emb**2).sum(axis=1, keepdims=True)))
    sim = emb @ emb.T
    centrality = sim.sum(axis=1)
    pairs = pairs.assign(score_sel=centrality).sort_values('score_sel', ascending=False)

    # rare-mask
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = set([pid for pid, c in patient_counter.items() if c <= min_pc])
    rare_mask = (pairs['group_count'] <= 1) | \
                (pairs['patient_num_i'].isin(rare_pat)) | \
                (pairs['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)


# ──────────────────────────────────────────────────────────────────────────────
# 4) XGB-8 - Stability Under Perturbation (+ 70/30)
# ──────────────────────────────────────────────────────────────────────────────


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
    """
    “Stability”: מודדים כמה פעמים סימן (s_i - s_j) מתהפך תחת דילול עצים; בוחרים לפי שיעור ההיפוכים.
    """
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy()

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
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
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    per_tree = _per_tree_matrix(model, dmat)  # [T, N]
    T, N = per_tree.shape
    pid_to_pos = {pid: i for i, pid in enumerate(base['patient_num'].values)}
    base_margin = tmp.set_index('patient_num')['score']

    flips = np.zeros(len(pairs), dtype=float)
    for _ in range(num_trials):
        keep = rng.random(T) < tree_keep
        if not keep.any():                    # הבטחת “לפחות עץ אחד”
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
    pairs['score_sel'] = pairs['flip_rate']

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count'] / max_group_uses).clip(0, 1))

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
    """
    כמו Stability, אבל עם 70/30: 70% מהמקומות העליונים לפי flip_rate, ו-30% חקירה מזוגות “נדירים”.
    """
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy()

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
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
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    per_tree = _per_tree_matrix(model, dmat)   # [T, N]
    T, N = per_tree.shape
    pid_to_pos = {pid: i for i, pid in enumerate(base['patient_num'].values)}
    base_margin = tmp.set_index('patient_num')['score']

    flips = np.zeros(len(pairs), dtype=float)
    for _ in range(num_trials):
        keep = rng.random(T) < tree_keep
        if not keep.any():                    # הבטחת “לפחות עץ אחד”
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
    pairs['score_sel'] = pairs['flip_rate']

    # ענישת group + מיון
    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']  *= (1 - group_penalty_strength * (pairs['group_count'] / max_group_uses).clip(0, 1))

    pairs = pairs.sort_values('score_sel', ascending=False).reset_index(drop=True)

    # rare-mask על הרשימה המסודרת
    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = {pid for pid, c in patient_counter.items() if c <= min_pc}
    rare_mask = (pairs['group_count'] <= 1) | \
                pairs['patient_num_i'].isin(rare_pat) | \
                pairs['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)


# ──────────────────────────────────────────────────────────────────────────────
# 5) XGB-9 - Stratified Quotas (+ 70/30)
# ──────────────────────────────────────────────────────────────────────────────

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
    """
    חלוקת מכסות קשיחה לפי group_key (הפרשים לגיל/סיכון וסט ההמלצות), ובחירה פנימית לפי קריטריון משולב.
    """
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)

    pairs = tmp[['patient_num','age','risk','sum_weights','score','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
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
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['total_score'] = pairs['score_i'] + pairs['score_j']
    pairs['rec_div'] = pairs.apply(lambda r: _jaccard(r.rec_set_i, r.rec_set_j), axis=1)
    pairs['inner']   = 0.5 * (1 - _norm(pairs['score_diff'])) + 0.3 * _norm(pairs['total_score']) + 0.2 * _norm(pairs['rec_div'])

    # מכסות פרופורציונליות עם מינימום 1
    counts = pairs['group_key'].value_counts().to_dict()
    keys = list(counts.keys()); total = sum(counts.values())
    quotas = {k: max(1, int(round(top_n * counts[k] / total))) for k in keys}

    selected, per = [], defaultdict(int)
    for k in keys:
        sub = pairs[pairs['group_key'] == k].sort_values('inner', ascending=False)
        picked = 0
        for r in sub.itertuples(index=False):
            a, b = int(r.patient_num_i), int(r.patient_num_j)
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append((a, b)); per[a]+=1; per[b]+=1; picked += 1
                if picked >= quotas[k] or len(selected) >= top_n:
                    break
        if len(selected) >= top_n:
            break

    # מילוי גלובלי לפי inner (אם נותר מקום)
    if len(selected) < top_n:
        remaining = pairs.sort_values('inner', ascending=False)
        for r in remaining.itertuples(index=False):
            tup = (int(r.patient_num_i), int(r.patient_num_j))
            if tup in selected:
                continue
            a, b = tup
            if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
                selected.append(tup); per[a]+=1; per[b]+=1
                if len(selected) >= top_n:
                    break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)

def suggest_most_uncertain_pairs_xgb9_stratified_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3, group_penalty_strength: float = 0.0,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None,
):
    """כמו XGB-9, אך עם 70/30 (עם rare-mask)."""
    rng = rng or np.random.default_rng(123)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter()
    iter_counter    = iter_counter    or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)

    pairs = tmp[['patient_num','age','risk','sum_weights','score','rec_set']]
    pairs = pairs.merge(pairs, how='cross', suffixes=('_i','_j'))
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
    if pairs.empty:
        return [], patient_counter, iter_counter, group_counter

    pairs['group_key']   = pairs.apply(lambda r: _group_key(r, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['total_score'] = pairs['score_i'] + pairs['score_j']
    pairs['rec_div']     = pairs.apply(lambda r: _jaccard(r.rec_set_i, r.rec_set_j), axis=1)
    pairs['inner']       = 0.5 * (1 - _norm(pairs['score_diff'])) + 0.3 * _norm(pairs['total_score']) + 0.2 * _norm(pairs['rec_div'])

    pairs = pairs.sort_values('inner', ascending=False)

    min_pc = min(patient_counter.values()) if len(patient_counter) > 0 else 0
    rare_pat = set([pid for pid, c in patient_counter.items() if c <= min_pc])
    rare_mask = (pairs['group_count'] <= 1) | \
                (pairs['patient_num_i'].isin(rare_pat)) | \
                (pairs['patient_num_j'].isin(rare_pat))

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)


# ──────────────────────────────────────────────────────────────────────────────
# 6) XGB-10 - Expected DCG Gain (EDG)  +  70/30
# ──────────────────────────────────────────────────────────────────────────────

def suggest_most_uncertain_pairs_xgb10_edg(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 50, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    """
    בוחר זוגות שממקסמים את העלייה הצפויה ב-DCG@K (EDG). rel_i = sum_weights (משמעות קלינית).
    """
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)

    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy()
    sc = sc.sort_values('score', ascending=False).reset_index(drop=True)
    ranks = {pid: i+1 for i,pid in enumerate(sc['patient_num'])}  # 1-based
    rel   = sc.set_index('patient_num')['sum_weights'].to_dict()
    score = sc.set_index('patient_num')['score'].to_dict()

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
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
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    def disc(r): return 1.0 / math.log2(r + 1.0)
    def p_ij(si, sj): return 1.0 / (1.0 + math.exp(-(si - sj)))

    def edg_row(r):
        i, j = int(r.patient_num_i), int(r.patient_num_j)
        ri, rj = ranks[i], ranks[j]
        si, sj = score[i], score[j]
        reli, relj = rel[i], rel[j]
        wi = disc(ri) if ri <= K else 0.0
        wj = disc(rj) if rj <= K else 0.0
        if wi==0 and wj==0: return 0.0
        dcg_now  = reli*wi + relj*wj
        dcg_swap = reli*wj + relj*wi
        delta = dcg_swap - dcg_now
        pij = p_ij(si, sj)
        return abs(pij*delta + (1.0 - pij)*(-delta))

    pairs['edg'] = pairs.apply(edg_row, axis=1)
    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    penalty = (pairs['group_count'] / max_group_uses).clip(0,1)
    pairs['score_sel'] = pairs['edg'] * (1 - group_penalty_strength*penalty)

    pairs = pairs.sort_values('score_sel', ascending=False)

    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)

def suggest_most_uncertain_pairs_xgb10_edg_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 50, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    """EDG עם 70/30 (עם rare-mask)."""
    rng = rng or np.random.default_rng(123)

    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()
    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy().sort_values('score', ascending=False)
    sc = sc.reset_index(drop=True)
    ranks = {pid:i+1 for i,pid in enumerate(sc['patient_num'])}
    rel   = sc.set_index('patient_num')['sum_weights'].to_dict()
    score = sc.set_index('patient_num')['score'].to_dict()

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs = pairs[
        (pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&
        (pairs['score_diff']>=min_score_diff)&
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']),int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    def disc(r): return 1.0 / math.log2(r + 1.0)
    def p_ij(si, sj): return 1.0 / (1.0 + math.exp(-(si - sj)))
    def edg_row(r):
        i, j = int(r.patient_num_i), int(r.patient_num_j)
        ri, rj = ranks[i], ranks[j]
        si, sj = score[i], score[j]
        reli, relj = rel[i], rel[j]
        wi = disc(ri) if ri <= K else 0.0
        wj = disc(rj) if rj <= K else 0.0
        if wi==0 and wj==0: return 0.0
        dcg_now  = reli*wi + relj*wj
        dcg_swap = reli*wj + relj*wi
        delta = dcg_swap - dcg_now
        pij = p_ij(si, sj)
        return abs(pij*delta + (1-pij)*(-delta))
    pairs['edg'] = pairs.apply(edg_row, axis=1)

    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    penalty = (pairs['group_count']/max_group_uses).clip(0,1)
    pairs['score_sel'] = pairs['edg'] * (1 - group_penalty_strength*penalty)
    pairs = pairs.sort_values('score_sel', ascending=False)

    # rare-mask
    min_pc = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = set([pid for pid,c in patient_counter.items() if c <= min_pc])
    rare_mask = (pairs['group_count']<=1) | pairs['patient_num_i'].isin(rare_pat) | pairs['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)


# ──────────────────────────────────────────────────────────────────────────────
# 7) XGB-11 - Expected Loss Reduction (ELR)  +  70/30
# ──────────────────────────────────────────────────────────────────────────────

def suggest_most_uncertain_pairs_xgb11_elr(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 50, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    """
    p = σ(s_i - s_j); ניקוד: p(1-p) עם משקל-מיקום לטופ-K.
    """
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy().sort_values('score', ascending=False)
    sc = sc.reset_index(drop=True)
    ranks = {pid:i+1 for i,pid in enumerate(sc['patient_num'])}
    score = sc.set_index('patient_num')['score'].to_dict()

    def disc(r): return 1.0 / math.log2(r + 1.0)

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs = pairs[
        (pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&
        (pairs['score_diff']>=min_score_diff)&
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']),int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    si = pairs['score_i'].to_numpy(); sj = pairs['score_j'].to_numpy()
    p  = 1.0 / (1.0 + np.exp(-(si - sj)))
    rwi = pairs['patient_num_i'].map(lambda pid: disc(ranks[int(pid)]) if ranks[int(pid)]<=K else 0.0).to_numpy()
    rwj = pairs['patient_num_j'].map(lambda pid: disc(ranks[int(pid)]) if ranks[int(pid)]<=K else 0.0).to_numpy()
    top_w = rwi + rwj
    pairs['elr'] = p*(1.0 - p) * (1.0 + top_w)

    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    penalty = (pairs['group_count']/max_group_uses).clip(0,1)
    pairs['score_sel'] = pairs['elr'] * (1 - group_penalty_strength*penalty)

    pairs = pairs.sort_values('score_sel', ascending=False)
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)

def suggest_most_uncertain_pairs_xgb11_elr_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, K: int = 50, min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    """ELR עם 70/30 (עם rare-mask)."""
    rng = rng or np.random.default_rng(123)

    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()
    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy().sort_values('score', ascending=False)
    sc = sc.reset_index(drop=True)
    ranks = {pid:i+1 for i,pid in enumerate(sc['patient_num'])}
    def disc(r): return 1.0 / math.log2(r + 1.0)

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs = pairs[
        (pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&
        (pairs['score_diff']>=min_score_diff)&
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']),int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    si = pairs['score_i'].to_numpy(); sj = pairs['score_j'].to_numpy()
    p  = 1.0 / (1.0 + np.exp(-(si - sj)))
    rwi = pairs['patient_num_i'].map(lambda pid: disc(ranks[int(pid)]) if ranks[int(pid)]<=K else 0.0).to_numpy()
    rwj = pairs['patient_num_j'].map(lambda pid: disc(ranks[int(pid)]) if ranks[int(pid)]<=K else 0.0).to_numpy()
    top_w = rwi + rwj
    pairs['elr'] = p*(1.0 - p) * (1.0 + top_w)

    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    penalty = (pairs['group_count']/max_group_uses).clip(0,1)
    pairs['score_sel'] = pairs['elr'] * (1 - group_penalty_strength*penalty)
    pairs = pairs.sort_values('score_sel', ascending=False)

    min_pc = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = set([pid for pid,c in patient_counter.items() if c <= min_pc])
    rare_mask = (pairs['group_count']<=1) | pairs['patient_num_i'].isin(rare_pat) | pairs['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)


# ──────────────────────────────────────────────────────────────────────────────
# 8) XGB-12 - Leaf-Variance Uncertainty  +  70/30
# ──────────────────────────────────────────────────────────────────────────────

def suggest_most_uncertain_pairs_xgb12_leafvar(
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
    """score_diff קטן + var_i+var_j גבוה (אי־ודאות מבנית בעצי המודל)."""
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    per_tree = _per_tree_matrix(model, dmat)  # [T,N]
    vari = per_tree.var(axis=0)
    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy()
    sc['var'] = vari

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs['unc_sum']    = pairs['var_i'] + pairs['var_j']

    pairs = pairs[
        (pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&
        (pairs['score_diff']>=min_score_diff)&
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']),int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    pairs['combined'] = 0.5*(1 - _norm(pairs['score_diff'])) + 0.5*_norm(pairs['unc_sum'])
    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['combined']   *= (1 - group_penalty_strength * (pairs['group_count']/max_group_uses).clip(0,1))

    pairs = pairs.sort_values('combined', ascending=False)
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)

def suggest_most_uncertain_pairs_xgb12_leafvar_7030(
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
    """כמו Leaf-Variance, עם 70/30 (עם rare-mask)."""
    rng = rng or np.random.default_rng(123)

    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    per_tree = _per_tree_matrix(model, dmat)
    vari = per_tree.var(axis=0)
    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy()
    sc['var'] = vari

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs['unc_sum']    = pairs['var_i'] + pairs['var_j']

    pairs = pairs[
        (pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&
        (pairs['score_diff']>=min_score_diff)&
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']),int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    pairs['combined'] = 0.5*(1 - _norm(pairs['score_diff'])) + 0.5*_norm(pairs['unc_sum'])
    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['combined']   *= (1 - group_penalty_strength * (pairs['group_count']/max_group_uses).clip(0,1))
    pairs = pairs.sort_values('combined', ascending=False)

    min_pc = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = set([pid for pid,c in patient_counter.items() if c <= min_pc])
    rare_mask = (pairs['group_count']<=1) | pairs['patient_num_i'].isin(rare_pat) | pairs['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)


# ──────────────────────────────────────────────────────────────────────────────
# 9) XGB-13 - Bootstrapped QBC (tree dropout)  +  70/30
# ──────────────────────────────────────────────────────────────────────────────

def suggest_most_uncertain_pairs_xgb13_qbc_boot(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, committee_size: int = 9, tree_keep: float = 0.6,
    min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    """
    QBC ללא אימון מחדש: כל חבר ועדה = סכום תתי-עצים אקראיים (tree_keep).
    ניקוד זוג: שיעור היפוך סימן של (s_i - s_j) בין חברי הוועדה (דיסאגרימנט).
    """
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat_full, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    per_tree = _per_tree_matrix(model, dmat_full)  # [T,N]
    T, N = per_tree.shape

    # committee margins [C,N] באמצעות tree-dropout
    committee = []
    for _ in range(committee_size):
        keep_trees = rng.random(T) < tree_keep
        contrib = per_tree[keep_trees].sum(axis=0)
        committee.append(contrib)
    committee = np.vstack(committee)  # [C,N]

    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy()
    pid_to_pos = {pid:i for i,pid in enumerate(sc['patient_num'].values)}

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs = pairs[
        (pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&
        (pairs['score_diff']>=min_score_diff)&
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']),int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    base_margin = sc['score'].to_numpy()
    pos_i = pairs['patient_num_i'].map(pid_to_pos).to_numpy()
    pos_j = pairs['patient_num_j'].map(pid_to_pos).to_numpy()
    base_sign = np.sign(base_margin[pos_i] - base_margin[pos_j])

    flips = []
    for k in range(committee.shape[0]):
        pred = committee[k]
        sign_k = np.sign(pred[pos_i] - pred[pos_j])
        flips.append((sign_k != base_sign).astype(float))
    flips = np.vstack(flips).mean(axis=0)  # flip rate
    pairs['qbc_disagree'] = flips

    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']   = pairs['qbc_disagree'] * (1 - group_penalty_strength*(pairs['group_count']/max_group_uses).clip(0,1))

    pairs = pairs.sort_values('score_sel', ascending=False)
    selected, per = [], defaultdict(int)
    for r in pairs.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
            if len(selected) >= top_n: break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)

def suggest_most_uncertain_pairs_xgb13_qbc_boot_7030(
    model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
    *, committee_size: int = 9, tree_keep: float = 0.6,
    min_score_diff: float = 0.02, max_pairs_per_patient: int = 3,
    age_diff_thresh: float = 5, risk_diff_thresh: float = 2,
    df_train: pd.DataFrame | None = None,
    patient_counter: Counter | None = None, iter_counter: Counter | None = None,
    max_global: int = 4, max_per_iter: int = 2,
    group_counter: Counter | None = None, max_group_uses: int = 3,
    group_penalty_strength: float = 0.3, group_bonus_strength: float = 0.5,
    group_age_bin: float = 10, group_risk_bin: float = 3, rng: np.random.Generator | None = None
):
    """QBC-boot עם 70/30 (עם rare-mask)."""
    rng = rng or np.random.default_rng(123)

    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat_full, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    per_tree = _per_tree_matrix(model, dmat_full)
    T, N = per_tree.shape

    committee = []
    for _ in range(committee_size):
        keep_trees = rng.random(T) < tree_keep
        contrib = per_tree[keep_trees].sum(axis=0)
        committee.append(contrib)
    committee = np.vstack(committee)

    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy()
    pid_to_pos = {pid:i for i,pid in enumerate(sc['patient_num'].values)}

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs = pairs[
        (pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&
        (pairs['score_diff']>=min_score_diff)&
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']),int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    base_margin = sc['score'].to_numpy()
    pos_i = pairs['patient_num_i'].map(pid_to_pos).to_numpy()
    pos_j = pairs['patient_num_j'].map(pid_to_pos).to_numpy()
    base_sign = np.sign(base_margin[pos_i] - base_margin[pos_j])
    flips = []
    for k in range(committee.shape[0]):
        pred = committee[k]
        sign_k = np.sign(pred[pos_i] - pred[pos_j])
        flips.append((sign_k != base_sign).astype(float))
    flips = np.vstack(flips).mean(axis=0)
    pairs['qbc_disagree'] = flips

    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    pairs['score_sel']   = pairs['qbc_disagree'] * (1 - group_penalty_strength*(pairs['group_count']/max_group_uses).clip(0,1))
    pairs = pairs.sort_values('score_sel', ascending=False)

    min_pc = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = set([pid for pid,c in patient_counter.items() if c <= min_pc])
    rare_mask = (pairs['group_count']<=1) | pairs['patient_num_i'].isin(rare_pat) | pairs['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(pairs, top_n, max_pairs_per_patient, rng, rare_mask)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)


# ──────────────────────────────────────────────────────────────────────────────
# 10) XGB-14 - DPP Batch (Determinantal Point Process)  +  70/30
# ──────────────────────────────────────────────────────────────────────────────

def _pair_embedding_for_dpp(pairs: pd.DataFrame) -> np.ndarray:
    # embedding לזוג: margin closeness, age_diff, risk_diff, rec_diversity
    rec_div = []
    for r in pairs.itertuples(index=False):
        rec_div.append(_jaccard(r.rec_set_i, r.rec_set_j))
    emb = np.column_stack([
        1 - _norm(pairs['score_diff']),   # אי-ודאות לפי מרג'ין (קטן→גבוה)
        _norm(pairs['age_diff']),
        _norm(pairs['risk_diff']),
        _norm(rec_div)
    ])
    # נורמליזציה ליחידה
    emb = emb / np.maximum(1e-9, np.sqrt((emb**2).sum(axis=1, keepdims=True)))
    return emb

def _dpp_greedy_map(emb: np.ndarray, weights: np.ndarray, k: int, rng: np.random.Generator) -> List[int]:
    Phi = emb * weights[:, None]
    N, d = Phi.shape
    selected, U = [], np.zeros((0, d))
    scores = (Phi @ Phi.T).diagonal().copy()
    order = list(np.argsort(-scores))
    while len(selected) < min(k, N) and order:
        idx = order.pop(0)
        v = Phi[idx]
        if U.shape[0] > 0:
            # תיקון: הקרנה נכונה על המרחק שנפרש ע״י U
            v_res = v - U.T @ (U @ v)
        else:
            v_res = v
        gain = float(v_res @ v_res)
        if gain <= 1e-12:
            continue
        U = np.vstack([U, v_res / math.sqrt(gain)])
        selected.append(idx)
    return selected

def suggest_most_uncertain_pairs_xgb14_dpp(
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
    """
    DPP-Greedy: batch מגוון גלובלית לפי אמבדינג של זוגות, משוקלל באי-ודאות (margin closeness) + משמעות קלינית.
    """
    rng = rng or np.random.default_rng(42)
    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy()

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs = pairs[
        (pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&
        (pairs['score_diff']>=min_score_diff)&
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']),int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    emb = _pair_embedding_for_dpp(pairs)
    unc = 1 - _norm(pairs['score_diff'])
    clin = _norm(pairs['sum_weights_i'] + pairs['sum_weights_j'])
    weights = 0.6*unc + 0.4*clin

    # ענישת קבוצות ישנות
    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    penalty = (pairs['group_count']/max_group_uses).clip(0,1)
    weights = weights * (1 - group_penalty_strength*penalty)

    # Greedy DPP
    idxs = _dpp_greedy_map(emb, weights, top_n*3, rng)  # עודף מועמדים לריכוך caps
    if not idxs: return [], patient_counter, iter_counter, group_counter
    cand = pairs.iloc[idxs].copy()

    # caps לזוג/מטופל
    cand = cand.sort_values('score_diff', ascending=True)  # מקרב מרג'ין
    selected, per = [], defaultdict(int)
    for r in cand.itertuples(index=False):
        a, b = int(r.patient_num_i), int(r.patient_num_j)
        if per[a] < max_pairs_per_patient and per[b] < max_pairs_per_patient:
            selected.append((a,b)); per[a]+=1; per[b]+=1
        if len(selected) >= top_n: break

    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)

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
    """DPP-Greedy עם 70/30 (עם rare-mask מיושר אחרי המיון)."""
    rng = rng or np.random.default_rng(123)

    df_train = patient_df if df_train is None else df_train
    patient_counter = patient_counter or Counter(); iter_counter = iter_counter or Counter()
    group_counter   = group_counter   or Counter()

    base, dmat, tmp = _build_tmp_df_xgb(model, df_train, rec_weight_dict)
    sc = tmp[['patient_num','age','risk','sum_weights','score','rec_set']].copy()

    pairs = sc.merge(sc, how='cross', suffixes=('_i','_j'))
    pairs = pairs[pairs['patient_num_i'] < pairs['patient_num_j']]
    pairs['age_diff']   = (pairs['age_i']  - pairs['age_j']).abs()
    pairs['risk_diff']  = (pairs['risk_i'] - pairs['risk_j']).abs()
    pairs['score_diff'] = (pairs['score_i'] - pairs['score_j']).abs()
    pairs = pairs[
        (pairs['sum_weights_i']>0)&(pairs['sum_weights_j']>0)&
        (pairs['score_diff']>=min_score_diff)&
        pairs.apply(lambda r: _allowed(int(r['patient_num_i']),int(r['patient_num_j']),
                                       patient_counter, iter_counter, max_global, max_per_iter), axis=1)
    ]
    if pairs.empty: return [], patient_counter, iter_counter, group_counter

    emb  = _pair_embedding_for_dpp(pairs)
    unc  = 1 - _norm(pairs['score_diff'])
    clin = _norm(pairs['sum_weights_i'] + pairs['sum_weights_j'])
    weights = 0.6*unc + 0.4*clin

    pairs['group_key']   = pairs.apply(lambda x: _group_key(x, age_bin=age_diff_thresh, risk_bin=risk_diff_thresh), axis=1)
    pairs['group_count'] = pairs['group_key'].map(group_counter).fillna(0).astype(int)
    penalty = (pairs['group_count']/max_group_uses).clip(0,1)
    weights = weights * (1 - group_penalty_strength*penalty)

    idxs = _dpp_greedy_map(emb, weights, max(top_n, 1)*3, rng)
    if not idxs: return [], patient_counter, iter_counter, group_counter
    cand = pairs.iloc[idxs].copy()

    # סדר exploitation לפי אי-ודאות+קליני
    cand = cand.assign(score_sel=(0.6*unc.iloc[idxs].values + 0.4*clin.iloc[idxs].values))
    cand = cand.sort_values('score_sel', ascending=False)

    # df_sorted מלא (cand למעלה, השאר אחריו)
    others = pairs.drop(index=cand.index, errors='ignore').copy()
   # במקום השורה הבעייתית:
    others = others.assign(score_sel=(0.6*unc.loc[others.index] + 0.4*clin.loc[others.index]))

    df_sorted = pd.concat([cand, others], axis=0, ignore_index=True).sort_values('score_sel', ascending=False)

    # rare-mask מחושב **על df_sorted** כדי לשמור על יישור פוזיציוני נכון
    min_pc = min(patient_counter.values()) if len(patient_counter)>0 else 0
    rare_pat = set([pid for pid,c in patient_counter.items() if c <= min_pc])
    rare_mask_sorted = (df_sorted['group_count']<=1) | \
                       df_sorted['patient_num_i'].isin(rare_pat) | \
                       df_sorted['patient_num_j'].isin(rare_pat)

    selected = _select_exploit_explore_7030(df_sorted, top_n, max_pairs_per_patient, rng, rare_mask_sorted)
    return _finalize_and_update_counters(selected, pairs, patient_counter, iter_counter, group_counter,
                                         age_diff_thresh, risk_diff_thresh)


# ──────────────────────────────────────────────────────────────────────────────
# Dispatcher נוח לשימוש
# ──────────────────────────────────────────────────────────────────────────────

STRATEGY_REGISTRY: Dict[str, Any] = {
    # XGB-5
    "xgb5": suggest_most_uncertain_pairs_xgb5_topk,
    "xgb5_7030": suggest_most_uncertain_pairs_xgb5_topk_7030,
    # XGB-6
    "xgb6": suggest_most_uncertain_pairs_xgb6_shap,
    "xgb6_7030": suggest_most_uncertain_pairs_xgb6_shap_7030,
    # XGB-7
    "xgb7": suggest_most_uncertain_pairs_xgb7_facility,
    "xgb7_7030": suggest_most_uncertain_pairs_xgb7_facility_7030,
    # XGB-8
    "xgb8": suggest_most_uncertain_pairs_xgb8_stability,
    "xgb8_7030": suggest_most_uncertain_pairs_xgb8_stability_7030,
    # XGB-9
    "xgb9": suggest_most_uncertain_pairs_xgb9_stratified,
    "xgb9_7030": suggest_most_uncertain_pairs_xgb9_stratified_7030,
    # XGB-10
    "xgb10": suggest_most_uncertain_pairs_xgb10_edg,
    "xgb10_7030": suggest_most_uncertain_pairs_xgb10_edg_7030,
    # XGB-11
    "xgb11": suggest_most_uncertain_pairs_xgb11_elr,
    "xgb11_7030": suggest_most_uncertain_pairs_xgb11_elr_7030,
    # XGB-12
    "xgb12": suggest_most_uncertain_pairs_xgb12_leafvar,
    "xgb12_7030": suggest_most_uncertain_pairs_xgb12_leafvar_7030,
    # XGB-13
    "xgb13": suggest_most_uncertain_pairs_xgb13_qbc_boot,
    "xgb13_7030": suggest_most_uncertain_pairs_xgb13_qbc_boot_7030,
    # XGB-14
    "xgb14": suggest_most_uncertain_pairs_xgb14_dpp,
    "xgb14_7030": suggest_most_uncertain_pairs_xgb14_dpp_7030,
}

def suggest_pairs(strategy: str,
                  model, patient_df: pd.DataFrame, rec_weight_dict: dict, top_n: int,
                  **kwargs):
    """
    Dispatcher: מריץ שיטה לפי שם strategy מתוך STRATEGY_REGISTRY.
    דוגמה:
        selected, patient_counter, iter_counter, group_counter = suggest_pairs(
            "xgb10_7030", model, df, rec_weight_dict, top_n=50, K=30
        )
    """
    fn = STRATEGY_REGISTRY.get(strategy.lower())
    if fn is None:
        raise ValueError(f"Unknown strategy: {strategy}. Available: {sorted(STRATEGY_REGISTRY.keys())}")
    return fn(model, patient_df, rec_weight_dict, top_n, **kwargs)
