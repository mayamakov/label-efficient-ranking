"""
Two sensitivity analyses on the reference cohort (3 train/test splits x 3 seeds, Simulators 1-10, priors off).

A. Reference ranking of the rule-based simulators (results/ref_elig_fixed, results/ref_elig_al; --ref-eligible).
   elig_*  : Copeland scores among all held-out patients, ranking restricted to the eligible ones (primary)
   eligc_* : Copeland scores among the eligible held-out patients only
   -> reports/reference_agreement.csv    agreement of the two reference rankings (per split and simulator)
      reports/reference_sensitivity.csv  model means and the two primary contrasts under both references
B. Binary versus confidence-weighted labels under margin-dependent noise (results/extra_noise; --noise t0.1,
   --conf on off) -> reports/conf_ablation_margin_noise.csv
C. The same for the controlled-complexity simulators (results/extra_noise_complexity), on which the effect of
   margin-dependent noise on the difference between RankNet and logistic regression is reported
   -> reports/conf_ablation_margin_noise_complexity.csv   (python sensitivity_checks.py complexity)

Usage: python sensitivity_checks.py
"""
import glob
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import kendalltau

import rev_data as D
import selection as SEL

MODELS = ["ranknet", "xgb", "logistic_regression"]
REP = ["split_seed", "seed"]
SIMS = list(range(1, 11))


def load(pattern, sims=SIMS):
    d = pd.concat([pd.read_csv(f) for f in glob.glob(pattern)], ignore_index=True)
    d = d[d.error.isna() & d.simulator.isin(sims)].copy()
    d["noise"] = d["noise"].astype(str)
    return d


def ci(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return dict(mean=v.mean(), ci_lo=v.mean() - h, ci_hi=v.mean() + h, n_rep=len(v), wins=int((v > 0).sum()))


def agreement():
    df = D.load_cohort("synthetic_data (7).xlsx")
    ids, W = D.simulator_labels(df)
    P = D.patient_dicts(df)
    rows = []
    for split in (42, 1, 2):
        _, df_test, _, _, _ = D.split_and_scale(df, split)
        test_ids = sorted(int(x) for x in df_test["patient_num"])
        elig = [p for p in test_ids if P[p]["rec_sum"] > 0]
        es = set(elig)
        for k in range(1, 6):
            a = [p for p, _ in D.reference_ranking(k, test_ids, ids, W[k], P) if p in es]
            b = [p for p, _ in D.reference_ranking(k, elig, ids, W[k], P)]
            rb = {p: i for i, p in enumerate(b)}
            rows.append(dict(split_seed=split, simulator=k, n_eligible=len(elig), n_test=len(test_ids),
                             kendall_tau=kendalltau(range(len(a)), [rb[p] for p in a])[0],
                             top10_overlap=len(set(a[:10]) & set(b[:10])) / 10,
                             top20_overlap=len(set(a[:20]) & set(b[:20])) / 20,
                             top50_overlap=len(set(a[:50]) & set(b[:50])) / 50,
                             max_rank_shift_top20=max(abs(rb[p] - i) for i, p in enumerate(a[:20]))))
    r = pd.DataFrame(rows).round(4)
    r.to_csv("reports/reference_agreement.csv", index=False)
    print(r.to_string(index=False))


def reference():
    fx = load("results/ref_elig_fixed/*.csv")
    al = load("results/ref_elig_al/*.csv")
    al = al[SEL.selected_mask(al)]
    old = load("results/robust_eval/*.csv")
    old = old[(old.noise == "0.0")]
    key = ["split_seed", "seed", "simulator", "model", "strategy", "budget"]
    mg = fx.merge(old[key + ["elig_ndcg20", "elig_auc"]], on=key, suffixes=("", "_stored"))
    print(f"[check] {len(mg)} fixed-sampling runs matched to the stored results; largest absolute difference: "
          f"NDCG@20 {(mg.elig_ndcg20 - mg.elig_ndcg20_stored).abs().max():.2e}, "
          f"AUC {(mg.elig_auc - mg.elig_auc_stored).abs().max():.2e}")
    old_al = load("results/al_test/*.csv")
    old_al = old_al[old_al.noise == "0.0"]
    ma = al.merge(old_al[key + ["elig_ndcg20", "elig_auc"]], on=key, suffixes=("", "_stored"))
    print(f"[check] {len(ma)} active-learning evaluations matched to the stored results; largest absolute difference: "
          f"NDCG@20 {(ma.elig_ndcg20 - ma.elig_ndcg20_stored).abs().max():.2e}, "
          f"AUC {(ma.elig_auc - ma.elig_auc_stored).abs().max():.2e}")
    rows = []
    for sims, label in ((SIMS, "1-10"), (list(range(1, 6)), "1-5")):
        for b in (100, 400, 1000, 2000):
            for m in ("ndcg20", "p20", "map20", "tau"):
                for src, d, name in (("fixed", fx, "fixed (systematic, random)"), ("al", al, "selected active-learning rule")):
                    q = d[(d.budget == b) & d.simulator.isin(sims)]
                    if q.empty:
                        continue
                    for model in MODELS:
                        g = q[q.model == model].groupby(REP)[[f"elig_{m}", f"eligc_{m}"]].mean()
                        rows.append(dict(simulators=label, sampling=name, quantity=model, metric=m, budget=b,
                                         primary=g[f"elig_{m}"].mean(), eligible_only=g[f"eligc_{m}"].mean(),
                                         **{f"diff_{k}": v for k, v in ci(g[f"eligc_{m}"] - g[f"elig_{m}"]).items()}))
                if b in (400, 1000) and m == "ndcg20":
                    f = fx[(fx.budget == b) & fx.simulator.isin(sims)]
                    a = al[(al.budget == b) & al.simulator.isin(sims) & (al.model == "ranknet")]
                    for col, ref in ((f"elig_{m}", "primary"), (f"eligc_{m}", "eligible_only")):
                        rn = f[f.model == "ranknet"].groupby(REP)[col].mean()
                        lr = f[f.model == "logistic_regression"].groupby(REP)[col].mean()
                        sy = f[(f.model == "ranknet") & (f.strategy == "systematic")].groupby(REP)[col].mean()
                        for cname, v in (("C1 RankNet - LR", rn - lr), ("C2 RankNet AL - fixed systematic",
                                                                       a.groupby(REP)[col].mean() - sy)):
                            c = ci(v.dropna())
                            rows.append(dict(simulators=label, sampling="contrast", quantity=cname, metric=m, budget=b,
                                             **{ref: c["mean"]}, **{f"{ref}_{k}": x for k, x in c.items() if k != "mean"}))
    r = pd.DataFrame(rows).round(4)
    r.to_csv("reports/reference_sensitivity.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(r.to_string(index=False))


def confidence():
    ex = load("results/extra_noise/*.csv")
    ex = ex[ex.noise == "t0.1"]
    rows = []
    for b in (100, 400, 1000, 2000):
        for m in ("elig_ndcg20", "elig_p20", "elig_auc"):
            q = ex[ex.budget == b]
            per = {(mod, c): q[(q.model == mod) & (q.conf == c)].groupby(REP)[m].mean() for mod in MODELS for c in ("on", "off")}
            for mod in MODELS:
                rows.append(dict(budget=b, metric=m, quantity=f"{mod}: confidence-weighted - binary",
                                 weighted=per[(mod, "on")].mean(), binary=per[(mod, "off")].mean(),
                                 **ci((per[(mod, "on")] - per[(mod, "off")]).dropna())))
            for c in ("on", "off"):
                for other in ("logistic_regression", "xgb"):
                    rows.append(dict(budget=b, metric=m, quantity=f"ranknet - {other} ({'confidence-weighted' if c == 'on' else 'binary'} labels)",
                                     **ci((per[("ranknet", c)] - per[(other, c)]).dropna())))
    r = pd.DataFrame(rows).round(4)
    r.to_csv("reports/conf_ablation_margin_noise.csv", index=False)
    print(r.to_string(index=False))


def complexity():
    cs = [100, 125, 150, 175, 200]
    ex = load("results/extra_noise_complexity/*.csv", cs)
    old = load("results/complexity/*.csv", cs)
    key = ["split_seed", "seed", "simulator", "model", "strategy", "budget", "noise"]
    mg = ex[ex.conf == "on"].merge(old[key + ["elig_ndcg20", "elig_auc"]], on=key, suffixes=("", "_stored"))
    print(f"[check] {len(mg)} confidence-weighted runs matched to the stored results; largest absolute difference: "
          f"NDCG@20 {(mg.elig_ndcg20 - mg.elig_ndcg20_stored).abs().max():.2e}, "
          f"AUC {(mg.elig_auc - mg.elig_auc_stored).abs().max():.2e}")
    rows = []
    for noise in sorted(ex.noise.unique()):
        for sims, label in [([c], f"w={(c - 100) / 100:g}") for c in cs] + [(cs, "all five")]:
            for b in (100, 400, 1000, 2000):
                for m in ("elig_ndcg20", "elig_auc", "elig_accuracy"):
                    q = ex[(ex.noise == noise) & (ex.budget == b) & ex.simulator.isin(sims)]
                    per = {(mod, c): q[(q.model == mod) & (q.conf == c)].groupby(REP)[m].mean()
                           for mod in MODELS for c in ("on", "off")}
                    for c in ("on", "off"):
                        lab = "confidence-weighted" if c == "on" else "binary"
                        for other in ("logistic_regression", "xgb"):
                            rows.append(dict(noise=noise, policy=label, budget=b, metric=m,
                                             quantity=f"ranknet - {other}", labels=lab,
                                             **ci((per[("ranknet", c)] - per[(other, c)]).dropna())))
                    for mod in MODELS:
                        rows.append(dict(noise=noise, policy=label, budget=b, metric=m, quantity=mod,
                                         labels="confidence-weighted - binary", weighted=per[(mod, "on")].mean(),
                                         binary=per[(mod, "off")].mean(),
                                         **ci((per[(mod, "on")] - per[(mod, "off")]).dropna())))
    r = pd.DataFrame(rows).round(4)
    r.to_csv("reports/conf_ablation_margin_noise_complexity.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 2000)
    print(r[r.policy.isin(["w=0", "w=1", "all five"])].to_string(index=False))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["complexity"]:
        print("== C. binary vs confidence-weighted labels, controlled-complexity simulators =="); complexity()
        sys.exit()
    print("== A1. agreement of the two reference rankings =="); agreement()
    print("== A2. results under both reference rankings =="); reference()
    print("== B. binary vs confidence-weighted labels, margin-dependent noise =="); confidence()
