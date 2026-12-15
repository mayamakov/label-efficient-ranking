# -----------------------------------------------------------------------------
# Plotting utilities for the trial_results_* folders.
# - Loads per-doctor PKL checkpoints from each model folder
# - Infers:
#       * model name from folder (e.g., 'trial_results_logistic_... ' → 'logistic')
#       * selection method from chunk id and alpha_set prefix
#       * number of pairs from alpha_set trailing digits (e.g., KMEANS900 → 900)
# - Plots:
#       1) Per model: avg across doctors and/or per-doctor, lines = selection methods
#       2) Per selection method: compare models, avg across doctors and/or per-doctor
#
# Matplotlib only (no seaborn), one chart per figure, default colors.
# -----------------------------------------------------------------------------

from __future__ import annotations
import os, re, json, pickle, math
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────────────
# Regexes and basic helpers
# ─────────────────────────────────────────────────────────────────────────────
_RX_MODEL = re.compile(r"trial_results_([A-Za-z0-9]+)_")
_RX_CHUNK = re.compile(r"chunk(\d+)\.(json|pkl)$")
_RX_PAIRS = re.compile(r"(\d+)$")

def _model_from_dir(p: Path) -> str:
    """Extract model key from a folder name like 'trial_results_logistic_20250803...'."""
    m = _RX_MODEL.search(p.name)
    return m.group(1) if m else p.name

def _chunk_from_file(p: Path) -> int:
    """Extract chunk number from filenames like '..._chunk7.pkl'."""
    m = _RX_CHUNK.search(p.name)
    return int(m.group(1)) if m else -1

def _to_float(x: Any):
    """Convert numpy scalars to plain Python numbers for clean DataFrames/CSVs."""
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x

def _pairs_from_alpha(alpha_name: str | None) -> Optional[int]:
    """Parse trailing integer from alpha_set to use as 'number of pairs' (e.g., 'KMEANS900' → 900)."""
    if not alpha_name:
        return None
    m = _RX_PAIRS.search(str(alpha_name))
    return int(m.group(1)) if m else None

def _method_label_from_alpha(alpha_name: str | None) -> str:
    """Infer method label from alpha_set by stripping trailing digits; uppercase the prefix."""
    if not alpha_name:
        return "METHOD"
    s = str(alpha_name)
    i = len(s)
    while i > 0 and s[i-1].isdigit():
        i -= 1
    label = s[:i].strip().upper()
    return label or "METHOD"

# ─────────────────────────────────────────────────────────────────────────────
# Robust PKL loader
# ─────────────────────────────────────────────────────────────────────────────
def load_perdoctor_pkls(model_dir: Path, verbose: bool = False) -> pd.DataFrame:
    """
    Robustly loads checkpoint_per_doctor_results_chunk*.pkl files.

    Accepts PKLs shaped like:
      • (alpha_list, per_doc)
      • (alpha_list, per_doc, last_idx)
      • (alpha_list, per_doc, last_idx, last_doctor)
      • longer tuples/lists (we’ll search for the right pieces)
      • dicts that either ARE the per_doc or CONTAIN it (e.g. {'per_doctor_results': {...}})

    Returns a tidy DataFrame with columns:
      [model, chunk, doctor, alpha_set, pairs, method, <metrics...>]
    """
    rows: List[Dict[str, Any]] = []
    model = _model_from_dir(model_dir)

    def _find_per_doc(obj):
        # If obj itself looks like per_doc (doctor keys; each value has 'alpha_set' list):
        if isinstance(obj, dict):
            if obj and all(isinstance(k, str) for k in obj.keys()):
                sample_val = next(iter(obj.values()))
                if isinstance(sample_val, dict) and "alpha_set" in sample_val:
                    return obj
            # maybe nested under a key (e.g., 'per_doctor_results')
            for k, v in obj.items():
                if isinstance(v, dict) and v:
                    sv = next(iter(v.values()))
                    if isinstance(sv, dict) and "alpha_set" in sv:
                        return v
        # If tuple/list, search inside
        if isinstance(obj, (list, tuple)):
            for el in obj:
                if isinstance(el, dict) and el:
                    sv = next(iter(el.values()))
                    if isinstance(sv, dict) and "alpha_set" in sv:
                        return el
        return None

    for f in sorted(model_dir.glob("checkpoint_per_doctor_results_chunk*.pkl")):
        chunk = _chunk_from_file(f)
        with open(f, "rb") as fh:
            obj = pickle.load(fh)

        per_doc = _find_per_doc(obj)
        if per_doc is None:
            raise ValueError(
                f"Could not locate per-doctor dict in {f}. "
                f"Type={type(obj)}; keys={list(obj.keys()) if isinstance(obj, dict) else 'n/a'}"
            )
        if verbose:
            shape_info = (
                f"dict({len(per_doc)})" if isinstance(obj, dict)
                else f"{type(obj).__name__}[{len(obj)}]"
            )
            print(f"[{model}] chunk {chunk}: loaded {f.name} ({shape_info}); doctors={len(per_doc)}")

        # Expand per_doc into tidy rows
        for doctor, d in per_doc.items():
            alpha_names = d.get("alpha_set", []) or []
            n = len(alpha_names)
            metric_keys = [k for k in d.keys() if k != "alpha_set"]
            for i in range(n):
                a = alpha_names[i]
                rec = {
                    "model": model.lower(),
                    "chunk": int(chunk),
                    "doctor": doctor,
                    "alpha_set": a,
                    "pairs": _pairs_from_alpha(a),
                    "method": _method_label_from_alpha(a),
                }
                for mk in metric_keys:
                    vals = d.get(mk, [])
                    rec[mk] = _to_float(vals[i]) if (isinstance(vals, list) and i < len(vals)) else (math.nan if vals is not None else math.nan)
                rows.append(rec)

    return pd.DataFrame(rows)

def load_all_perdoctor(results_root: Path) -> pd.DataFrame:
    """Concatenate per-doctor rows from all 'trial_results_*' subfolders."""
    model_dirs = [p for p in Path(results_root).iterdir()
                  if p.is_dir() and p.name.startswith("trial_results_")]
    frames = [load_perdoctor_pkls(mdir) for mdir in model_dirs]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

# ─────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────────────────────
def _prepare_outdir(save_dir, results_root) -> Optional[Path]:
    """Return a writable Path (or None). If relative, create under results_root."""
    if not save_dir:
        return None
    p = Path(save_dir).expanduser()
    if not p.is_absolute():
        p = Path(results_root) / p
    try:
        p.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        p = Path(results_root) / "plots"
        p.mkdir(parents=True, exist_ok=True)
    return p

def _normalize_metrics(df: pd.DataFrame, metrics) -> List[str]:
    """Accept a string, list, or 'all' → list of valid metric columns."""
    if metrics is None:
        raise ValueError("Provide at least one metric (e.g., 'test_accuracy').")
    if isinstance(metrics, str):
        if metrics.lower() == "all":
            cand = [c for c in df.columns if c.startswith(("train_", "test_"))]
            if not cand:
                raise ValueError("No train_/test_ metric columns found.")
            return cand
        if metrics not in df.columns:
            raise ValueError(f"Metric '{metrics}' not found. Available: "
                             f"{[c for c in df.columns if c.startswith(('train_','test_'))]}")
        return [metrics]
    # list/tuple
    out = []
    for m in metrics:
        if m not in df.columns:
            raise ValueError(f"Metric '{m}' not found. Available: "
                             f"{[c for c in df.columns if c.startswith(('train_','test_'))]}")
        out.append(m)
    return out

def _method_names_by_chunk(df: pd.DataFrame) -> Dict[int, str]:
    """Map each chunk to a friendly method label from alpha_set prefix."""
    out: Dict[int, str] = {}
    for chunk, g in df.groupby("chunk"):
        s = (g["method"].dropna().astype(str).str.strip()
             .replace("", np.nan).dropna())
        out[int(chunk)] = s.iloc[0] if not s.empty else f"method{chunk}"
    return out

# ─────────────────────────────────────────────────────────────────────────────
# 1) Per-model plots (avg across doctors and/or per-doctor)
# ─────────────────────────────────────────────────────────────────────────────
def plot_model_results(
    results_root: str | Path,
    metrics: str | List[str] = "test_accuracy",
    models: Optional[List[str]] = None,
    doctors: Optional[List[str]] = None,
    *,
    avg: bool = True,
    per_doctor: bool = False,
    save_dir: Optional[str | Path] = None,
):
    """
    For each model:
      • If avg=True: one figure per metric averaging across doctors; lines = selection methods (chunks), x=pairs.
      • If per_doctor=True: one figure per doctor per metric; lines = selection methods (chunks), x=pairs.

    Args:
        results_root: path to directory containing 'trial_results_*' folders
        metrics: a metric name, a list of names, or 'all'
        models: optional filter of model keys (e.g., ['logistic','ranknet','xgb'])
        doctors: optional filter of doctors (e.g., ['doctor1','doctor3'])
        avg: plot average across doctors
        per_doctor: plot per doctor
        save_dir: directory to save figures (optional); if relative, created under results_root
    """
    if not (avg or per_doctor):
        raise ValueError("Set at least one of avg=True or per_doctor=True.")

    results_root = Path(results_root)
    df = load_all_perdoctor(results_root)
    if df.empty:
        raise RuntimeError(f"No results found under {results_root}")

    # Filters
    df["model"] = df["model"].str.lower()
    if models:
        df = df[df["model"].isin([m.lower() for m in models])]
    if doctors:
        df = df[df["doctor"].isin(doctors)]
    df = df.dropna(subset=["pairs"])

    metric_list = _normalize_metrics(df, metrics)
    outdir = _prepare_outdir(save_dir, results_root)

    # Per-model loop
    for model, dm in df.groupby("model"):
        chunk2name = _method_names_by_chunk(dm)

        for metric in metric_list:
            # (A) Average across doctors
            if avg:
                avg_df = (dm.groupby(["chunk", "alpha_set", "pairs"], as_index=False)[metric]
                            .mean()
                            .sort_values(["chunk", "pairs"]))
                plt.figure(figsize=(8, 5))
                for chunk, g in avg_df.groupby("chunk"):
                    g = g.sort_values("pairs")
                    label = chunk2name.get(int(chunk), f"method{chunk}")
                    plt.plot(g["pairs"], g[metric], marker="o", label=label)
                plt.xlabel("Number of pairs")
                plt.ylabel(metric)
                plt.title(f"{model} - {metric} (avg across doctors) by selection method")
                plt.legend()
                plt.tight_layout()
                if outdir:
                    plt.savefig(outdir / f"{model}_{metric}_AVG.png", dpi=160)
                plt.show()

            # (B) Per-doctor
            if per_doctor:
                for doctor, dd in dm.groupby("doctor"):
                    perdoc = (dd.groupby(["chunk", "alpha_set", "pairs"], as_index=False)[metric]
                                .mean()
                                .sort_values(["chunk", "pairs"]))
                    plt.figure(figsize=(8, 5))
                    for chunk, g in perdoc.groupby("chunk"):
                        g = g.sort_values("pairs")
                        label = chunk2name.get(int(chunk), f"method{chunk}")
                        plt.plot(g["pairs"], g[metric], marker="o", label=label)
                    plt.xlabel("Number of pairs")
                    plt.ylabel(metric)
                    plt.title(f"{model} - {doctor} - {metric} by selection method")
                    plt.legend()
                    plt.tight_layout()
                    if outdir:
                        safe_doc = str(doctor).replace(":", "_")
                        plt.savefig(outdir / f"{model}_{safe_doc}_{metric}.png", dpi=160)
                    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 2) Model-to-model comparison per selection method (chunk)
# ─────────────────────────────────────────────────────────────────────────────
def plot_model_comparison_by_method(
    results_root: str | Path,
    metrics: str | List[str] = "test_accuracy",
    selection_methods: Optional[List[int]] = None,  # chunk IDs (None → all)
    models: Optional[List[str]] = None,              # e.g., ['logistic','ranknet','xgb']
    doctors: Optional[List[str]] = None,
    *,
    avg: bool = True,
    per_doctor: bool = False,
    save_dir: Optional[str | Path] = None,
):
    """
    For each selection method (chunk):
      • If avg=True: one figure per metric averaging across doctors; lines = MODELS, x=pairs.
      • If per_doctor=True: one figure per doctor per metric; lines = MODELS, x=pairs.
    """
    if not (avg or per_doctor):
        raise ValueError("Set at least one of avg=True or per_doctor=True.")

    results_root = Path(results_root)
    df = load_all_perdoctor(results_root)
    if df.empty:
        raise RuntimeError(f"No results found under {results_root}")

    df["model"] = df["model"].str.lower()
    if models:
        df = df[df["model"].isin([m.lower() for m in models])]
    if doctors:
        df = df[df["doctor"].isin(doctors)]
    df = df.dropna(subset=["pairs"])

    metric_list = _normalize_metrics(df, metrics)
    chunks = sorted(df["chunk"].dropna().astype(int).unique().tolist())
    if selection_methods:
        chunks = [c for c in chunks if c in set(selection_methods)]
    outdir = _prepare_outdir(save_dir, results_root)
    chunk2name_all = _method_names_by_chunk(df)

    for chunk in chunks:
        label = chunk2name_all.get(int(chunk), f"method{chunk}")
        sub = df[df["chunk"] == chunk]

        for metric in metric_list:
            # (A) averaged across doctors → lines = models
            if avg:
                avg_tbl = (sub.groupby(["model", "alpha_set", "pairs"], as_index=False)[metric]
                             .mean())
                # collapse duplicates at same (model, pairs)
                avg_compact = (avg_tbl.groupby(["model", "pairs"], as_index=False)[metric]
                                     .mean())
                plt.figure(figsize=(8, 5))
                for model, g in avg_compact.groupby("model"):
                    g = g.sort_values("pairs")
                    plt.plot(g["pairs"], g[metric], marker="o", label=model)
                plt.xlabel("Number of pairs")
                plt.ylabel(metric)
                plt.title(f"Selection method: {label} (chunk {chunk}) - {metric} (avg across doctors)")
                plt.legend()
                plt.tight_layout()
                if outdir:
                    plt.savefig(outdir / f"BY_METHOD_chunk{chunk}_{label}_{metric}_AVG.png", dpi=160)
                plt.show()

            # (B) per doctor → lines = models
            if per_doctor:
                for doctor, gd in sub.groupby("doctor"):
                    tbl = (gd.groupby(["model", "alpha_set", "pairs"], as_index=False)[metric]
                             .mean())
                    compact = (tbl.groupby(["model", "pairs"], as_index=False)[metric]
                                  .mean())
                    plt.figure(figsize=(8, 5))
                    for model, g in compact.groupby("model"):
                        g = g.sort_values("pairs")
                        plt.plot(g["pairs"], g[metric], marker="o", label=model)
                    plt.xlabel("Number of pairs")
                    plt.ylabel(metric)
                    plt.title(f"Selection method: {label} (chunk {chunk}) - {doctor} - {metric}")
                    plt.legend()
                    plt.tight_layout()
                    if outdir:
                        safe_doc = str(doctor).replace(":", "_")
                        plt.savefig(outdir / f"BY_METHOD_chunk{chunk}_{label}_{safe_doc}_{metric}.png", dpi=160)
                    plt.show()



# Best-method selection 
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def _score_best_methods_avg(
    df: pd.DataFrame,
    metric: str,
    criterion: str = "mean",  # "mean" or "max" over pairs
) -> pd.DataFrame:
    """
    Compute a selection score per (model, chunk) for the AVG view.
    Steps:
      1) average over doctors → per (model, chunk, pairs) metric
      2) aggregate across pairs with criterion ('mean' or 'max') → selection score
    Returns DataFrame: [model, chunk, score]
    """
    by_pairs = (
        df.groupby(["model", "chunk", "pairs"], as_index=False)[metric]
          .mean()  # across doctors
    )
    if criterion == "mean":
        pick = by_pairs.groupby(["model", "chunk"], as_index=False)[metric].mean()
    elif criterion == "max":
        pick = by_pairs.groupby(["model", "chunk"], as_index=False)[metric].max()
    else:
        raise ValueError("criterion must be 'mean' or 'max'")
    pick = pick.rename(columns={metric: "score"})
    return pick

def _score_best_methods_per_doctor(
    df: pd.DataFrame,
    metric: str,
    criterion: str = "mean",  # "mean" or "max" over pairs
) -> pd.DataFrame:
    """
    Compute a selection score per (model, doctor, chunk) for the PER-DOCTOR view.
    Steps:
      1) per (model, doctor, chunk, pairs) metric (already per doctor)
      2) aggregate across pairs with criterion ('mean' or 'max') → selection score
    Returns DataFrame: [model, doctor, chunk, score]
    """
    if criterion == "mean":
        pick = (df.groupby(["model", "doctor", "chunk"], as_index=False)[metric].mean())
    elif criterion == "max":
        pick = (df.groupby(["model", "doctor", "chunk"], as_index=False)[metric].max())
    else:
        raise ValueError("criterion must be 'mean' or 'max'")
    pick = pick.rename(columns={metric: "score"})
    return pick

def _topk_chunks_per_group(
    scores: pd.DataFrame,
    group_cols: List[str],
    k: int
) -> pd.DataFrame:
    """Return top-k rows per group by 'score' (descending)."""
    scores = scores.sort_values(group_cols + ["score"], ascending=[True]*len(group_cols) + [False])
    return scores.groupby(group_cols, as_index=False).head(k)

# ─────────────────────────────────────────────────────────────────────────────
# NEW: Compare models using each model's own best selection methods
# ─────────────────────────────────────────────────────────────────────────────
def plot_best_method_comparison(
    results_root: str | Path,
    metrics: str | List[str] = "test_accuracy",
    models: Optional[List[str]] = None,           # filter models (e.g., ["logistic","ranknet","xgb"])
    doctors: Optional[List[str]] = None,          # filter doctors or None for all
    *,
    avg: bool = True,                             # average across doctors (pick best method per model globally)
    per_doctor: bool = False,                     # per doctor view (pick best method per (model, doctor))
    top_k: int = 1,                               # show top-k methods per model (or per (model,doctor))
    selection_criterion: str = "mean",            # "mean" or "max" across pairs for choosing best method(s)
    save_dir: Optional[str | Path] = None,
):
    """
    Compare models on the same axes, but each model is shown with the selection method(s)
    that perform best *for that model* (or for that model+doctor in per-doctor view).

    Plots:
      • If avg=True: one figure per metric, lines = (model, best_method_i), x = pairs (avg over doctors).
      • If per_doctor=True: for every doctor and metric, lines = (model, best_method_i for that doctor).
    """
    if not (avg or per_doctor):
        raise ValueError("Set at least one of avg=True or per_doctor=True.")
    if top_k < 1:
        raise ValueError("top_k must be ≥ 1.")
    if selection_criterion not in ("mean", "max"):
        raise ValueError("selection_criterion must be 'mean' or 'max'.")

    results_root = Path(results_root)
    df = load_all_perdoctor(results_root)
    if df.empty:
        raise RuntimeError(f"No results found under {results_root}")

    df["model"] = df["model"].str.lower()
    if models:
        df = df[df["model"].isin([m.lower() for m in models])]
    if doctors:
        df = df[df["doctor"].isin(doctors)]
    df = df.dropna(subset=["pairs"])

    metric_list = _normalize_metrics(df, metrics)
    outdir = _prepare_outdir(save_dir, results_root)
    chunk2name_all = _method_names_by_chunk(df)

    for metric in metric_list:
        # ---------- AVG view: pick top-k chunks per model ----------
        if avg:
            # (1) compute selection score per (model, chunk)
            scores = _score_best_methods_avg(df, metric, criterion=selection_criterion)
            best = _topk_chunks_per_group(scores, ["model"], top_k)   # [model, chunk, score]

            # (2) data to plot: average across doctors → per (model, chunk, pairs)
            by_pairs = (
                df.groupby(["model", "chunk", "pairs"], as_index=False)[metric]
                  .mean()  # across doctors
            )
            # keep only best chunks per model
            to_plot = by_pairs.merge(best[["model", "chunk"]], on=["model", "chunk"], how="inner")

            # (3) plot
            plt.figure(figsize=(8, 5))
            for (model, chunk), g in to_plot.groupby(["model", "chunk"]):
                g = g.sort_values("pairs")
                label = f"{model} · {chunk2name_all.get(int(chunk), f'method{chunk}')}"
                plt.plot(g["pairs"], g[metric], marker="o", label=label)
            plt.xlabel("Number of pairs")
            plt.ylabel(metric)
            plt.title(f"Best selection methods per model - {metric} (avg across doctors) [{selection_criterion} over pairs]")
            plt.legend()
            plt.tight_layout()
            if outdir:
                fname = f"BEST_METHODS_PER_MODEL_{metric}_AVG_top{top_k}_{selection_criterion}.png"
                plt.savefig(outdir / fname, dpi=160)
            plt.show()

        # ---------- PER-DOCTOR view: pick top-k chunks per (model, doctor) ----------
        if per_doctor:
            # compute selection score per (model, doctor, chunk)
            scores = _score_best_methods_per_doctor(df, metric, criterion=selection_criterion)
            best = _topk_chunks_per_group(scores, ["model", "doctor"], top_k)  # [model, doctor, chunk, score]

            # per-doctor lines use doctor's own metric (no averaging across doctors)
            by_pairs = df.groupby(["model", "doctor", "chunk", "pairs"], as_index=False)[metric].mean()

            # For each doctor: plot lines for (model, best_chunk_i for that doctor)
            for doctor in sorted(by_pairs["doctor"].unique()):
                sub_best = best[best["doctor"] == doctor]
                sub_pairs = by_pairs[by_pairs["doctor"] == doctor]
                to_plot = sub_pairs.merge(sub_best[["model", "doctor", "chunk"]],
                                          on=["model", "doctor", "chunk"], how="inner")
                plt.figure(figsize=(8, 5))
                for (model, chunk), g in to_plot.groupby(["model", "chunk"]):
                    g = g.sort_values("pairs")
                    label = f"{model} · {chunk2name_all.get(int(chunk), f'method{chunk}')}"
                    plt.plot(g["pairs"], g[metric], marker="o", label=label)
                plt.xlabel("Number of pairs")
                plt.ylabel(metric)
                plt.title(f"Best selection methods per model - {doctor} - {metric} [{selection_criterion} over pairs]")
                plt.legend()
                plt.tight_layout()
                if outdir:
                    safe_doc = str(doctor).replace(":", "_")
                    fname = f"BEST_METHODS_PER_MODEL_{safe_doc}_{metric}_top{top_k}_{selection_criterion}.png"
                    plt.savefig(outdir / fname, dpi=160)
                plt.show()