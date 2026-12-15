"""Figure 1: study workflow (drawn with matplotlib; 7.5 x 4.5 in, 600 dpi PNG and vector PDF)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams["font.family"] = "Arial"
FS = 7.6
INK = "#222222"
fig = plt.figure(figsize=(7.5, 4.5))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")


def panel(x0, y0, x1, y1, title, fc):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=fc, ec="none", zorder=0))
    ax.text((x0 + x1) / 2, y1 - 1.6, title, ha="center", va="top", fontsize=8.4, fontweight="bold", color=INK)


def box(x, y, w, h, text, fc="white", align="center", fs=FS):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.6",
                                fc=fc, ec=INK, lw=0.7, zorder=2))
    if align == "center":
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, zorder=3, linespacing=1.25)
    else:
        ax.text(x - w / 2 + 1.2, y + h / 2 - 1.3, text, ha="left", va="top", fontsize=fs, color=INK, zorder=3,
                linespacing=1.3)


def arrow(points, color=INK, ls="-"):
    xs, ys = zip(*points)
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=0.9, ls=ls, zorder=1, solid_capstyle="butt")
    ax.annotate("", xy=points[-1], xytext=points[-2], zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, ls=ls, mutation_scale=8, shrinkA=0, shrinkB=0))


panel(1, 1, 25, 59, "Phase 1: Data preparation", "#EAF3FB")
panel(27, 31, 99, 59, "Phase 2: Pair selection, labeling and training", "#EEF5E8")
panel(27, 1, 99, 29, "Phase 3: Evaluation on held-out patients", "#F4EAF8")

box(13, 50, 20, 8, "Synthetic cohort\n1,000 patients: age, risk proxy,\nrecommendation indicators")
box(13, 41, 18, 4.6, "Split by patient (50:50)")
box(13, 33.5, 16, 5, "Training set\n(500 patients)")
box(13, 23, 20, 9, "Tuning (350) and validation\n(150) patients: selection of\nmodel configurations and\nactive-learning rules", fs=7.2)
box(13, 9, 18, 7, "Held-out test set\n(500 patients)\nfinal evaluation only")
arrow([(13, 46), (13, 43.3)]); arrow([(13, 38.7), (13, 36)]); arrow([(13, 31), (13, 27.5)], ls="--")
arrow([(4, 41), (2.4, 41), (2.4, 9), (4, 9)])

box(40, 50, 19, 6, "Fixed pair sampling\n(seven strategies)", "#DDE9C8")
box(40, 39.5, 19, 7.4, "Active learning\n(five selection rules,\nrounds of 100 pairs)", "#DDE9C8")
box(64, 45, 20, 11, "Labeling of each pair:\npreferred patient and\nconfidence (1–5), by\npreference simulators\n(or LLM raters)", "#FFF3CF")
box(87, 45, 19, 8, "Learning-to-rank model\n(RankNet, XGBoost,\nlogistic regression)", "#FFE9A8")
arrow([(21, 33.5), (28.2, 33.5), (28.2, 50), (30.5, 50)]); arrow([(28.2, 39.5), (30.5, 39.5)])
arrow([(49.5, 50), (51.8, 50), (51.8, 47), (54, 47)]); arrow([(49.5, 39.5), (51.8, 39.5), (51.8, 43), (54, 43)])
arrow([(74, 45), (77.5, 45)])
arrow([(84, 41), (84, 33), (40, 33), (40, 35.8)], color="#2F7F7B")
ax.text(62, 33.6, "current model scores guide the next round", ha="center", va="bottom", fontsize=6.8, color="#2F7F7B")

box(42, 21, 20, 5.4, "Learned ranking\n(model scores)", "#BFE0DD")
box(42, 9, 20, 5.4, "Reference ranking\n(preference policy)", "#BFE0DD")
box(78, 14.5, 36, 19,
    "Evaluation metrics\n\nOrdering of all pairs:\n   pairwise Accuracy, pairwise AUC,\n   Kendall’s τ, RBO\n\n"
    "Head of the list:\n   NDCG@20, MAP@20,\n   Precision@k (k = 10, 20, 50)", "#E3EEFA", align="left")
arrow([(91, 41), (91, 30), (42, 30), (42, 23.7)])
arrow([(22, 9), (32, 9)])
arrow([(52, 21), (56, 21), (56, 17), (60, 17)]); arrow([(52, 9), (56, 9), (56, 12), (60, 12)])

out = sys.argv[1] if len(sys.argv) > 1 else "."
fig.savefig(out + "/fig1.png", dpi=600)
fig.savefig(out + "/fig1.pdf")
print("saved")
