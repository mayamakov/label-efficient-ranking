# plotting_runs.py
# ---------------------------------------------------------------------
#  Utilities for loading checkpoint pickles and plotting performance
#  curves for multiple models / AL-variants.
# ---------------------------------------------------------------------
import glob
import math
import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
#  ----------  Loading helpers  ---------------------------------------
# ---------------------------------------------------------------------


def _safe_float(x: Any) -> float:
    """Robust conversion to float; returns np.nan on failure."""
    if x is None:
        return np.nan
    try:
        return float(x)
    except Exception:
        try:
            # numpy scalar or weird object
            return float(np.asarray(x))
        except Exception:
            return np.nan


def _extract_timestamp_from_name(name: str) -> Optional[str]:
    """
    Parse YYYYMMDD_HHMMSS from file name, e.g.
    'xgb_AL1_final_20250804_171155.pkl' -> '20250804_171155'
    """
    m = re.search(r"(\d{8}_\d{6})", name)
    return m.group(1) if m else None


def _coerce_checkpoint_to_struct(
    obj: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    All pickles become (`meta`, `data`) regardless of original schema.

    Expected shapes:
      • {'meta': {...}, 'data': {...}}
      • flat dict containing keys like 'model_type', 'al_variant', 'doctors_metrics'
    """
    if isinstance(obj, dict) and "meta" in obj and "data" in obj:
        return obj["meta"], obj["data"]

    # Fallback: build a minimal meta dict
    meta_keys = ("model_type", "al_variant")
    meta = {k: obj.get(k) for k in meta_keys if k in obj}
    meta.setdefault("model_type", obj.get("model_type", "unknown"))
    meta.setdefault("al_variant", obj.get("al_variant", -1))
    return meta, obj


def load_checkpoints_to_tidy_df(checkpoint_dir: str) -> pd.DataFrame:
    """
    Scan `checkpoint_dir` for *.pkl and return a tidy DataFrame with columns

    ['run_file', 'timestamp', 'model_type', 'al_variant', 'doctor',
     'iteration', 'pair_count', 'metric', 'value']
    """
    files = sorted(Path(checkpoint_dir).glob("*.pkl"))
    rows: list[dict] = []

    for fp in files:
        try:
            with open(fp, "rb") as f:
                obj = pickle.load(f)
        except Exception as err:
            print(f"[skip] {fp.name}: {err}")
            continue

        meta, data = _coerce_checkpoint_to_struct(obj)
        model_type = meta.get("model_type", "unknown")
        al_variant = meta.get("al_variant", -1)

        dm = data.get("doctors_metrics") or obj.get("doctors_metrics")
        if not isinstance(dm, dict):
            continue  # nothing usable

        for doctor, md in dm.items():
            if not isinstance(md, dict):
                continue

            iters = list(md.get("iteration_indices", []))
            pairs = list(md.get("pair_counts", []))
            L = min(len(iters), len(pairs))
            iters, pairs = iters[:L], pairs[:L]

            metric_keys = [
                k for k in md if k not in ("iteration_indices", "pair_counts")
            ]
            for mk in metric_keys:
                vals = list(md.get(mk, []))[:L]  # align length
                vals += [np.nan] * (L - len(vals))
                for t, pc, v in zip(iters, pairs, vals):
                    rows.append(
                        {
                            "run_file": fp.name,
                            "timestamp": _extract_timestamp_from_name(fp.name),
                            "model_type": model_type,
                            "al_variant": int(al_variant),
                            "doctor": doctor,
                            "iteration": int(t) if pd.notna(t) else np.nan,
                            "pair_count": int(pc) if pd.notna(pc) else np.nan,
                            "metric": str(mk),
                            "value": _safe_float(v),
                        }
                    )

    df = pd.DataFrame(rows)
    if df.empty:
        print("[warn] No data loaded from checkpoints.")
        return df

    df.sort_values(
        ["model_type", "al_variant", "doctor", "pair_count", "metric"],
        inplace=True,
        ignore_index=True,
    )
    return df


# ---------------------------------------------------------------------
#  ----------  Aggregation helpers  -----------------------------------
# ---------------------------------------------------------------------


def _bin_pair_counts(series: pd.Series, tolerance: int = 5) -> pd.Series:
    """
    Bin pair_count into ±tolerance buckets (width = 2*tolerance).
    Example with tolerance=5 → width=10:
      95..104 → 100, 105..114 → 110, etc.
    """
    width = 2 * tolerance
    return (np.round(series.astype(float) / width) * width).astype("Int64")


def _agg_mean_ci_frame(
    df: pd.DataFrame,
    value_col: str = "value",
    pair_col: str = "pair_count",
    tolerance: int = 5,
) -> pd.DataFrame:
    """
    Aggregate values by binned `pair_count` and return
    ['pair_bin','mean','lo','hi','n'] with 95 % CI (normal approximation).
    """
    g = df.copy()
    g["pair_bin"] = _bin_pair_counts(g[pair_col], tolerance)
    agg = (
        g.groupby("pair_bin")[value_col]
        .agg(mean="mean", n="count", std="std")
        .reset_index()
    )
    agg["sem"] = agg["std"] / np.sqrt(agg["n"].clip(lower=1))
    agg["ci"] = 1.96 * agg["sem"]
    agg["lo"] = agg["mean"] - agg["ci"]
    agg["hi"] = agg["mean"] + agg["ci"]
    return agg[["pair_bin", "mean", "lo", "hi", "n"]].sort_values("pair_bin")


# ---------------------------------------------------------------------
#  ----------  Plotting functions  ------------------------------------
# ---------------------------------------------------------------------


def plot_metric_by_pairs(
    df: pd.DataFrame,
    metric: str,
    models: Optional[Iterable[str]] = None,
    variants: Optional[Iterable[int]] = None,
    doctors: Optional[Iterable[str]] = None,
    *,
    aggregate: bool = True,
    with_ci: bool = True,
    tolerance: int = 5,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
    alpha_ci: float = 0.15,
    lw: float = 2.0,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Draw metric-vs-#pairs curves.

    • aggregate=True  → average across doctors per (model, variant) at each binned pair count.
    • aggregate=False → one curve per doctor.

    CI bands shown when aggregate=True and ≥2 doctors in that bin.
    """
    if df.empty:
        raise ValueError("Empty DataFrame – load checkpoints first.")

    gdf = df.loc[df["metric"] == metric].copy()
    if models is not None:
        gdf = gdf[gdf["model_type"].isin(models)]
    if variants is not None:
        gdf = gdf[gdf["al_variant"].isin(list(variants))]
    if doctors is not None:
        gdf = gdf[gdf["doctor"].isin(list(doctors))]

    if gdf.empty:
        raise ValueError("No data after filtering.")

    fig, ax = plt.subplots(figsize=figsize)

    for (m, v), g in gdf.groupby(["model_type", "al_variant"]):
        label = f"{m} · AL{v}"
        if aggregate:
            agg = _agg_mean_ci_frame(g, tolerance=tolerance)
            ax.plot(agg["pair_bin"], agg["mean"], label=label, linewidth=lw)
            if with_ci:
                mask = agg["n"] >= 2
                ax.fill_between(
                    agg.loc[mask, "pair_bin"],
                    agg.loc[mask, "lo"],
                    agg.loc[mask, "hi"],
                    alpha=alpha_ci,
                )
        else:
            for doc, gd in g.groupby("doctor"):
                gd = gd.sort_values("pair_count")
                ax.plot(
                    gd["pair_count"],
                    gd["value"],
                    linewidth=1.5,
                    alpha=0.8,
                    label=f"{m} · AL{v} · {doc}",
                )

    xlabel = f"# pairs (binned ±{tolerance})" if aggregate else "# pairs"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(metric)
    ax.set_title(title or f"{metric} vs #pairs")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(ncols=2, fontsize=9)
    plt.tight_layout()
    return fig, ax


def plot_metrics_grid(
    df: pd.DataFrame,
    metrics: List[str],
    models: Optional[Iterable[str]] = None,
    variants: Optional[Iterable[int]] = None,
    doctors: Optional[Iterable[str]] = None,
    *,
    aggregate: bool = True,
    with_ci: bool = True,
    tolerance: int = 5,
    ncols: int = 3,
    figsize_per_plot: Tuple[int, int] = (5, 4),
    alpha_ci: float = 0.15,
    lw: float = 2.0,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Grid of metric plots (each like `plot_metric_by_pairs`).
    """
    if df.empty:
        raise ValueError("Empty DataFrame – load checkpoints first.")

    M = len(metrics)
    ncols = max(1, ncols)
    nrows = math.ceil(M / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        squeeze=False,
    )

    for idx, metric in enumerate(metrics):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]

        gdf = df[df["metric"] == metric].copy()
        if models is not None:
            gdf = gdf[gdf["model_type"].isin(models)]
        if variants is not None:
            gdf = gdf[gdf["al_variant"].isin(list(variants))]
        if doctors is not None:
            gdf = gdf[gdf["doctor"].isin(list(doctors))]

        if gdf.empty:
            ax.set_visible(False)
            continue

        for (m, v), g in gdf.groupby(["model_type", "al_variant"]):
            label = f"{m} · AL{v}"
            if aggregate:
                agg = _agg_mean_ci_frame(g, tolerance=tolerance)
                ax.plot(agg["pair_bin"], agg["mean"], label=label, linewidth=lw)
                if with_ci:
                    mask = agg["n"] >= 2
                    ax.fill_between(
                        agg.loc[mask, "pair_bin"],
                        agg.loc[mask, "lo"],
                        agg.loc[mask, "hi"],
                        alpha=alpha_ci,
                    )
            else:
                for doc, gd in g.groupby("doctor"):
                    gd = gd.sort_values("pair_count")
                    ax.plot(
                        gd["pair_count"],
                        gd["value"],
                        linewidth=1.5,
                        alpha=0.8,
                        label=f"{m} · AL{v} · {doc}",
                    )

        ax.set_title(metric)
        ax.set_xlabel(
            f"# pairs (binned ±{tolerance})" if aggregate else "# pairs"
        )
        ax.grid(True, linestyle="--", alpha=0.3)

        if r == 0 and c == ncols - 1:
            ax.legend(ncols=2, fontsize=8)

    # Hide unused axes
    for j in range(M, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].set_visible(False)

    plt.tight_layout()
    return fig, axes


def plot_doctor_panel(
    df: pd.DataFrame,
    metric: str,
    doctor: str,
    *,
    models: Optional[Iterable[str]] = None,
    variants: Optional[Iterable[int]] = None,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 5),
    lw: float = 2.0,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot all (model, AL-variant) curves for a single doctor (no aggregation).
    """
    gdf = df[(df["metric"] == metric) & (df["doctor"] == doctor)].copy()
    if models is not None:
        gdf = gdf[gdf["model_type"].isin(models)]
    if variants is not None:
        gdf = gdf[gdf["al_variant"].isin(list(variants))]

    if gdf.empty:
        raise ValueError("No data for the given doctor/metric.")

    fig, ax = plt.subplots(figsize=figsize)
    for (m, v), gd in gdf.groupby(["model_type", "al_variant"]):
        gd = gd.sort_values("pair_count")
        ax.plot(gd["pair_count"], gd["value"], linewidth=lw, label=f"{m} · AL{v}")

    ax.set_xlabel("# pairs")
    ax.set_ylabel(metric)
    ax.set_title(title or f"{metric} vs #pairs - {doctor}")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(ncols=2, fontsize=9)
    plt.tight_layout()
    return fig, ax
