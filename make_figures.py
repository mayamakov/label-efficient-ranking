"""
Figures 2-5 of the article (static, print). Run from the repo root on a compute node:
    python make_figures.py --out figures
Sources (all in results/ or reports/, 9 replicates = 3 splits x 3 seeds, robust configs, priors off):
  Fig 2  results/robust_eval (systematic, semi-random) + results/fixed_all (other five fixed samplers),
         Sims 1-10, no noise, + results/riskonly; table reports/fixed_samplers_all.csv
  Fig 3  reports/model_comparison_robust_by_sim.csv (complexity family 100-200)
  Fig 4  results/al_test (selected AL rule and random-AL control) + results/robust_eval (fixed samplers)
  Fig 5  reports/claude_labels_model_comparison.csv, reports/claude_labels_consistency.csv
Colours: reference palette slots 1-3 (validated all-pairs), plus marker/line-style redundancy.
"""
import os, glob, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODEL = {  # entity -> (label, colour, marker, linestyle); fixed across figures
    "ranknet": ("RankNet", "#2a78d6", "o", "-"),
    "xgb": ("XGBoost", "#eb6834", "s", "--"),
    "logistic_regression": ("Logistic regression", "#1baf7a", "^", "-."),
}
ARM = {  # Fig 3 arms, fixed slot order
    "AL_selected": ("Selected AL rule", "#2a78d6", "o", "-"),
    "AL_random": ("Random AL control", "#eb6834", "s", "--"),
    "fixed_systematic": ("Fixed: systematic", "#52514e", "^", "-."),
    "fixed_random": ("Fixed: semi-random", "#8a8984", "D", ":"),
}
REP = ["split_seed", "seed"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 300, "figure.dpi": 150,
})


def ci(v):
    v = np.asarray(v, float); m = v.mean()
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
    return m, m - h, m + h


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load(pattern):
    d = pd.concat([pd.read_csv(f) for f in glob.glob(pattern)], ignore_index=True)
    d = d[d.error.isna()].copy()
    d["noise"] = d["noise"].astype(str)
    return d


STRATEGY = [  # fixed samplers in the order of the submitted Fig 2 legend; names as in Supplementary Material 1
    ("systematic", "Systematic (category)"), ("random", "Semi-random"), ("kmeans", "K-means clustering"),
    ("conflict", "Conflict-based"), ("hamming", "Hamming-distance"), ("outlier", "Outlier-based"),
    ("graph_chain", "Graph/chain-based"),
]


def fig2(out):
    """One figure per metric (a NDCG@20, b Precision@20, c AUC); inside it one small panel per fixed sampler, the
    three models as lines with 95% t-CI bands over the 9 replicates (Sims 1-10 averaged within a replicate)."""
    fx = load("results/robust_eval/*.csv")
    fx = fx[(fx.simulator <= 10) & (fx.noise == "0.0") & fx.strategy.isin(["systematic", "random"])]
    fa = load("results/fixed_all/*.csv"); fa = fa[fa.simulator <= 10]
    fx = pd.concat([fx, fa], ignore_index=True)
    ro = load("results/riskonly/*.csv"); ro = ro[ro.model == "risk_only"]
    rows = []
    panels = [("elig_ndcg20", "NDCG@20"), ("elig_p20", "Precision@20"), ("elig_auc", "Pairwise AUC")]
    for k, (m, lab) in enumerate(panels):
        fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True, sharey=True)
        r = ro.groupby("split_seed")[m].mean().mean()
        for j, (st, sname) in enumerate(STRATEGY):
            ax = axs.flat[j]
            for mod, (name, col, mk, ls) in MODEL.items():
                per = fx[(fx.model == mod) & (fx.strategy == st)].groupby(["budget"] + REP)[m].mean().reset_index()
                pts = [(b, *ci(g[m]), len(g)) for b, g in per.groupby("budget")]
                b, mu, lo, hi, n = map(np.array, zip(*pts))
                rows += [dict(metric=m, strategy=st, model=mod, budget=int(bb), mean=round(x, 4), lo=round(l, 4),
                              hi=round(h, 4), n_rep=int(nn)) for bb, x, l, h, nn in zip(b, mu, lo, hi, n)]
                ax.fill_between(b, lo, hi, color=col, alpha=0.15, linewidth=0)
                ax.plot(b, mu, color=col, ls=ls, lw=1.6, marker=mk, ms=3.5, label=name,
                        markeredgecolor="white", markeredgewidth=0.6)
            ax.axhline(r, color=INK2, ls=(0, (4, 3)), lw=1.0, label="Risk-only ranking")
            ax.set_title(sname, loc="left", fontsize=8, fontweight="bold")
            ax.set_xscale("log"); ax.set_xticks([100, 400, 1000, 2000])
            ax.set_xticklabels(["100", "400", "1k", "2k"]); ax.minorticks_off()
            if m == "elig_auc":
                ax.set_ylim(0.65, 1.0)
        leg = axs.flat[7]; leg.axis("off")
        h, l = axs.flat[0].get_legend_handles_labels()
        leg.legend(h, l, frameon=False, loc="center", fontsize=7.5)
        for ax in list(axs[1, :3]) + [axs[0, 3]]:
            ax.set_xlabel("Labeled pairs"); ax.xaxis.set_tick_params(labelbottom=True)
        for ax in axs[:, 0]:
            ax.set_ylabel(lab)
        fig.suptitle(f"({'abc'[k]}) {lab} under the seven fixed sampling strategies", x=0.01, ha="left",
                     fontsize=9, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.6)
        save(fig, out, f"fig2{'abc'[k]}")
    pd.DataFrame(rows).to_csv("reports/fixed_samplers_all.csv", index=False)


def fig4(out):
    import selection as SEL
    al = load("results/al_test/*.csv"); al = al[(al.simulator <= 10) & (al.noise == "0.0")]
    fx = load("results/robust_eval/*.csv"); fx = fx[(fx.simulator <= 10) & (fx.noise == "0.0") & (fx.budget <= 1000)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
    for j, mod in enumerate(MODEL):
        arms = {
            "AL_selected": al[(al.model == mod) & SEL.selected_mask(al)],
            "AL_random": al[(al.model == mod) & (al.strategy == "al_random_pure")],
            "fixed_systematic": fx[(fx.model == mod) & (fx.strategy == "systematic")],
            "fixed_random": fx[(fx.model == mod) & (fx.strategy == "random")],
        }
        for i, (m, lab) in enumerate([("elig_ndcg20", "NDCG@20"), ("elig_auc", "Pairwise AUC")]):
            ax = axes[i, j]
            for arm, dd in arms.items():
                name, col, mk, ls = ARM[arm]
                per = dd.groupby(["budget"] + REP)[m].mean().reset_index()
                rows = [(b, *ci(g[m])) for b, g in per.groupby("budget")]
                b, mu, lo, hi = map(np.array, zip(*rows))
                ax.fill_between(b, lo, hi, color=col, alpha=0.13, linewidth=0)
                ax.plot(b, mu, color=col, ls=ls, lw=1.8, marker=mk, ms=4, label=name,
                        markeredgecolor="white", markeredgewidth=0.7)
            if i == 0:
                ax.set_title(f"({'abc'[j]}) {MODEL[mod][0]}", loc="left", fontweight="bold")
            if j == 0:
                ax.set_ylabel(lab)
            if i == 1:
                ax.set_xlabel("Labeled pairs")
                ax.set_xticks([100, 400, 700, 1000])
            ax.set_ylim((0.45, 0.92) if m == "elig_ndcg20" else (0.90, 0.99))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "fig4")


def fig5(out):
    mc = pd.read_csv("reports/claude_labels_model_comparison.csv")
    cs = pd.read_csv("reports/claude_labels_consistency.csv")
    raters = [("claude-haiku-5-5", "Claude Haiku 5.5"), ("claude-sonnet-5-5", "Claude Sonnet 5.5"), ("claude-opus-5-5", "Claude Opus 5.5")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    for j, (key, name) in enumerate(raters):
        ax = axes[j]
        rep = cs.loc[cs.labeller == key, ["agree_r1_r2", "agree_r1_r3", "agree_r2_r3"]].values.mean()
        ax.axhline(rep, color=INK2, ls=(0, (4, 3)), lw=1.1, label="Rater repeatability")
        for mod, (mname, col, mk, ls) in MODEL.items():
            dd = mc[(mc.labeller == key) & (mc.model == mod)].sort_values("budget")
            ax.plot(dd.budget, dd.acc_r1, color=col, ls=ls, lw=1.8, marker=mk, ms=4, label=mname,
                    markeredgecolor="white", markeredgewidth=0.7)
        ax.set_title(f"({'abc'[j]}) {name}", loc="left", fontweight="bold", fontsize=8.5)
        ax.set_xscale("log"); ax.minorticks_off()
        ax.set_xticks([100, 400, 1500]); ax.set_xticklabels(["100", "400", "1,500"])
        ax.set_ylim(0.80, 1.0); ax.set_xlabel("Labeled pairs")
        if j == 0:
            ax.set_ylabel("Held-out pairwise accuracy")
        else:
            ax.set_yticklabels([])
    ax = axes[3]
    labels = [n.replace("Claude ", "") for _, n in raters]
    repv = [cs.loc[cs.labeller == k, ["agree_r1_r2", "agree_r1_r3", "agree_r2_r3"]].values.mean() for k, _ in raters]
    revv = [cs.loc[cs.labeller == k, "agree_r1_rev"].values[0] for k, _ in raters]
    y = np.arange(3)
    for yy, a, b in zip(y, repv, revv):
        ax.plot([min(a, b), max(a, b)], [yy, yy], color=GRID, lw=2, zorder=1)
    ax.scatter(repv, y, s=36, color=INK, marker="o", label="Repeated query", zorder=3)
    ax.scatter(revv, y, s=40, facecolor="white", edgecolor=INK, marker="D", label="Order reversed", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlim(0.90, 1.0); ax.set_xlabel("Agreement with first run"); ax.set_ylim(2.5, -0.5)
    ax.set_title("(d) Rater consistency", loc="left", fontweight="bold", fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = ax.get_legend_handles_labels()
    fig.legend(h[1:] + h[:1] + h2, l[1:] + l[:1] + l2, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.08), fontsize=7.5, handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, out, "fig5")


def fig3(out):
    r = pd.read_csv("reports/model_comparison_robust_by_sim.csv")
    r = r[(r.family == "all") & (r.simulator >= 100) & (r.metric == "elig_ndcg20") &
          (r.contrast == "ranknet-logistic_regression")].copy()
    r["noise"] = r.noise.astype(str)
    conds = [("0.0", "(a) No label noise\n"), ("t0.1", "(b) Margin-dependent\nnoise, 10%"), ("0.1", "(c) Uniform\nnoise, 10%")]
    r2 = {100: "1.00", 125: "0.97", 150: "0.88", 175: "0.74", 200: "0.60"}
    cmap = LinearSegmentedColormap.from_list("div", ["#d03b3b", "#e98a85", "#f0efec", "#86b6ef", "#1c5cab"])
    norm = TwoSlopeNorm(vmin=-0.16, vcenter=0.0, vmax=0.16)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for j, (nz, title) in enumerate(conds):
        ax = axes[j]
        m = r[r.noise == nz].pivot(index="simulator", columns="budget", values="mean").sort_index()
        im = ax.imshow(m.values, cmap=cmap, norm=norm, aspect="auto")
        for (ii, jj), v in np.ndenumerate(m.values):
            ax.text(jj, ii, "0.00" if abs(v) < 0.005 else f"{v:+.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.11 else INK)
        ax.set_xticks(range(m.shape[1])); ax.set_xticklabels([f"{b:,}" for b in m.columns])
        ax.set_yticks(range(m.shape[0])); ax.set_yticklabels([f"w={(s-100)/100:.2f}  (R²={r2[s]})" for s in m.index])
        ax.set_xlabel("Labeled pairs"); ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5, m.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, m.shape[0]), minor=True)
        ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    axes[0].set_ylabel("Policy non-linearity")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("NDCG@20: RankNet − logistic regression", fontsize=7.5); cb.outline.set_visible(False)
    save(fig, out, "fig3")


def figS1(out):
    import selection as SEL
    al = load("results/al_test/*.csv"); al = al[(al.simulator <= 10) & (al.noise == "0.0")]
    fx = load("results/robust_eval/*.csv"); fx = fx[(fx.simulator <= 10) & (fx.noise == "0.0") & (fx.strategy == "systematic")]
    mets = [("elig_auc", "Pairwise AUC"), ("elig_ndcg20", "NDCG@20"), ("elig_map20", "MAP@20"), ("elig_p20", "Precision@20")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    ylabels = []
    for j, (m, lab) in enumerate(mets):
        ax = axes[j]
        y = 0
        for mod, (name, col, mk, _) in MODEL.items():
            for b in (400, 1000):
                for arm, dd, filled in (("Fixed (systematic)", fx[(fx.model == mod) & (fx.budget == b)], False),
                                        ("Selected AL rule", al[(al.model == mod) & SEL.selected_mask(al) & (al.budget == b)], True)):
                    per = dd.groupby(REP)[m].mean()
                    mu, lo, hi = ci(per.values)
                    ax.plot([lo, hi], [y, y], color=col, lw=1.6)
                    ax.scatter([mu], [y], s=30, marker=mk, color=col if filled else "white", edgecolor=col, linewidth=1.3, zorder=3)
                    if j == 0:
                        ylabels.append(f"{name}, {b:,} – {'AL' if filled else 'fixed'}")
                    y += 1
                y += 0.6
        ax.set_title(lab, loc="left", fontweight="bold", fontsize=8.5)
        ax.grid(axis="y", visible=False)
    ticks = []
    y = 0
    for mod in MODEL:
        for b in (400, 1000):
            ticks += [y, y + 1]; y += 2.6
    axes[0].set_yticks(ticks); axes[0].set_yticklabels(ylabels, fontsize=7); axes[0].invert_yaxis()
    fig.text(0.99, 0.01, "open marker = systematic fixed sampling; filled = AL rule selected in each split; lines = 95% CI",
             ha="right", fontsize=6.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "figS1")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", default=None, help="draw one figure, e.g. fig2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.only:
        globals()[a.only](a.out); raise SystemExit
    fig2(a.out); fig3(a.out); fig4(a.out); fig5(a.out); figS1(a.out)
    print("figures written to", a.out)
