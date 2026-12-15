"""
Tables 1, 2, S11, S16 and S17 and the pooled numbers quoted in Results 3.1 and 3.5, computed from the raw results.

Conventions (as in the article): eligible test patients; Simulators 1-10 unless stated; no label noise; priors off;
unit = replicate (split seed x seed), metrics averaged over simulators within a replicate; mean [95% t-CI].
'fixed' = systematic and semi-random sampling pooled within a replicate; 'systematic' = systematic only;
'AL' = the rule selected on validation data inside each split (selection.py).

Inputs: results/robust_eval, results/al_test, results/priors_on, results/priors_on_tunedon, results/cohorts_fixed, results/cohorts_al,
        results/cohort_size_fixed, results/cohort_size_al
Output: reports/paper_numbers.json (and a readable summary on stdout)
Usage:  python paper_numbers.py
"""
import glob, json, os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = ["ranknet", "xgb", "logistic_regression"]
METRICS = ["elig_accuracy", "elig_auc", "elig_tau", "elig_map20", "elig_ndcg20", "elig_p20"]
SIMS10 = list(range(1, 11))
SIMS_S8 = SIMS10 + [100, 150, 200]
REF = "synthetic_data_(7)"


def load(pattern):
    files = glob.glob(os.path.join(ROOT, pattern))
    if not files:
        raise FileNotFoundError(pattern)
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d.error.isna()].copy() if "error" in d else d
    d["noise"] = d["noise"].astype(str)
    return d


def ci(v):
    v = np.asarray(v, float)
    m = v.mean()
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return [round(m, 4), round(m - h, 4), round(m + h, 4), int(len(v))]


def per_rep(d, metric, rep=("split_seed", "seed")):
    """replicate-level means (over simulators, and over samplers if several)"""
    return d.groupby(list(rep))[metric].mean()


def sel(d, model=None, strategy=None, budget=None, sims=SIMS10, noise="0.0", priors="off", cohort=None):
    q = d[d.simulator.isin(sims) & (d.noise == noise)]
    if "priors" in q:
        q = q[q.priors == priors]
    if model is not None:
        q = q[q.model == model]
    if strategy is not None:
        q = q[q.strategy.isin(strategy if isinstance(strategy, (list, tuple)) else [strategy])]
    if budget is not None:
        q = q[q.budget == budget]
    if cohort is not None:
        q = q[q.cohort == cohort]
    if "conf" in q:
        q = q[q.conf == "on"]
    return q


def main():
    out = {}
    import selection as SEL
    fx = load("results/robust_eval/*.csv")
    al_all = load("results/al_test/*.csv")
    al = al_all[SEL.selected_mask(al_all)]           # primary: the AL rule selected on validation in each split
    tk = al_all[SEL.topk_mask(al_all)]               # secondary: the best Top-of-List variant in each split
    FIX = ["systematic", "random"]

    # ---- Tables 1 and 2: systematic vs selected AL and vs Top-of-List (Simulators 1-10) ----
    t1 = {}
    for m in MODELS:
        for arm, d in (("systematic", sel(fx, m, "systematic")), ("AL", sel(al, m)), ("TopOfList", sel(tk, m))):
            for b in (400, 1000):
                db = d[d.budget == b]
                t1[f"{m}|{arm}|{b}"] = {k: ci(per_rep(db, k)) for k in METRICS}
        # paired AL - systematic at 400
        a = per_rep(sel(al, m, None, 400), "elig_ndcg20"); s = per_rep(sel(fx, m, "systematic", 400), "elig_ndcg20")
        t1[f"{m}|AL-systematic|400|ndcg20"] = ci((a - s).dropna())
        for k in METRICS:
            for b in (400, 1000):
                s = per_rep(sel(fx, m, "systematic", b), k)
                for arm, d in (("AL", al), ("TopOfList", tk)):
                    a = per_rep(sel(d, m, None, b), k)
                    t1[f"{m}|{arm}-systematic|{b}|{k}"] = ci((a - s).dropna()) + [int(((a - s) > 0).sum())]
        for split in (42, 1, 2):                       # per-split AL gain at 400 pairs (NDCG@20), primary and secondary
            s = per_rep(sel(fx[fx.split_seed == split], m, "systematic", 400), "elig_ndcg20")
            for arm, d in (("AL", al), ("TopOfList", tk)):
                a = per_rep(sel(d[d.split_seed == split], m, None, 400), "elig_ndcg20")
                t1[f"{m}|{arm}-systematic|400|ndcg20|split{split}"] = round(float((a - s).mean()), 4)
    out["table1_2"] = t1
    out["al_rules"] = {str(sp): {"selected": SEL.al_rules(sp), "top_of_list": SEL.topk_rules(sp)} for sp in (42, 1, 2)}

    # ---- Results 3.1: fixed sampling pooled over systematic and semi-random ----
    pooled = {}
    for m in MODELS:
        for b in (100, 400, 1000, 2000):
            d = sel(fx, m, FIX, b)
            pooled[f"{m}|{b}"] = {k: ci(per_rep(d, k)) for k in ("elig_auc", "elig_ndcg20", "elig_p20")}
    for b in (100, 400, 1000, 2000):
        for k in ("elig_auc", "elig_ndcg20"):
            r = per_rep(sel(fx, "ranknet", FIX, b), k); l = per_rep(sel(fx, "logistic_regression", FIX, b), k)
            pooled[f"RN-LR|{b}|{k}"] = ci((r - l).dropna()) + [int(((r - l) > 0).sum())]
    out["pooled_fixed"] = pooled

    # ---- Table S16: prior pairs (both arms with the configurations tuned without prior pairs) ----
    pr = load("results/priors_on/*.csv")             # configurations selected without prior pairs
    pt = load("results/priors_on_tunedon/*.csv")     # configurations selected with prior pairs (first tuning round)
    pt = pt[pt.split_seed == 42]                     # these configurations were selected in split 42 only
    s7 = {}
    for m in MODELS:
        for b in (100, 400, 1000):
            for arm, d in (("excluded", sel(fx, m, FIX, b)), ("included", sel(pr, m, FIX, b, priors="on")),
                           ("included_tuned_with", sel(pt, m, FIX, b, priors="on"))):
                s7[f"{m}|{arm}|{b}"] = {k: ci(per_rep(d, k)) for k in ("elig_auc", "elig_ndcg20")}
    out["table_s7"] = s7

    # ---- Table S17 and Results 3.5: replication across cohorts (Simulators 1-10 + w = 0, 0.5, 1) ----
    cf = pd.concat([load("results/cohorts_fixed/*.csv"), load("results/cohort_size_fixed/*.csv")], ignore_index=True)
    ca = pd.concat([load("results/cohorts_al/*.csv"), load("results/cohort_size_al/*.csv")], ignore_index=True)
    ca = ca[SEL.selected_mask(ca)]
    groups = {"original": None, "rho1": "rho1_", "rho0.5": "rho0.5_", "rho0": "rho0_", "n2000": "n2000_"}
    s8 = {}
    for g, prefix in groups.items():
        if g == "original":
            F = fx[fx.cohort == REF]; A = al[al.cohort == REF]; rep = ("split_seed", "seed")
        else:
            F = cf[cf.cohort.str.startswith(prefix)]; A = ca[ca.cohort.str.startswith(prefix)]; rep = ("cohort", "seed")
        row = {}
        for b in (100, 400, 1000, 2000):
            r = sel(F, "ranknet", FIX, b, sims=SIMS_S8); l = sel(F, "logistic_regression", FIX, b, sims=SIMS_S8)
            if len(r) == 0:
                continue
            for k in ("elig_ndcg20", "elig_auc"):
                dr = (per_rep(r, k, rep) - per_rep(l, k, rep)).dropna()
                row[f"RN-LR|{b}|{k}"] = ci(dr) + [int((dr > 0).sum())]
        for m in MODELS:
            for b in (400, 1000):
                a = sel(A, m, None, b, sims=SIMS_S8); s = sel(F, m, "systematic", b, sims=SIMS_S8)
                for k in ("elig_ndcg20", "elig_auc"):
                    dd = (per_rep(a, k, rep) - per_rep(s, k, rep)).dropna()     # paired on the AL seeds
                    if len(dd):
                        row[f"AL-sys|{m}|{b}|{k}"] = ci(dd) + [int((dd > 0).sum())]
        s8[g] = row
    out["table_s8"] = s8

    # ---- Results 3.2-3.3, Table S11: confidence ablation, linear baselines, captured utility, exposure caps ----
    ex = load("results/extra/*.csv")
    fam = {"tree": list(range(1, 6)), "formula": list(range(6, 11)), "complexity": [100, 125, 150, 175, 200]}
    extra = {}
    for m in MODELS:                                     # confidence-weighted minus binary labels (Simulators 1-10)
        for b in (100, 400, 1000, 2000):
            for k in ("elig_ndcg20", "elig_auc"):
                on = per_rep(sel(ex, m, FIX, b), k)
                off = per_rep(ex[(ex.model == m) & ex.strategy.isin(FIX) & (ex.budget == b) & ex.simulator.isin(SIMS10)
                                 & (ex.noise == "0.0") & (ex.conf == "off")], k)
                extra[f"conf_on-off|{m}|{b}|{k}"] = ci((on - off).dropna()) + [int(((on - off) > 0).sum())]
    for f, sims in fam.items():                          # RankNet vs engineered-feature and oracle linear models
        for b in (400, 1000, 2000):
            rn = per_rep(sel(ex, "ranknet", FIX, b, sims=sims), "elig_ndcg20")
            for base in ("lr_eng", "lr_oracle", "logistic_regression"):
                bb = per_rep(sel(ex, base, FIX, b, sims=sims), "elig_ndcg20")
                if len(bb):
                    extra[f"RN-{base}|{f}|{b}|ndcg20"] = ci((rn - bb).dropna()) + [int(((rn - bb) > 0).sum())]
                    extra[f"{base}|{f}|{b}|ndcg20"] = ci(bb)
            extra[f"ranknet|{f}|{b}|ndcg20"] = ci(rn)
    for f in ("formula", "complexity"):                  # share of attainable top-20 utility captured
        for m in MODELS + ["lr_eng"]:
            for b in (400, 1000):
                extra[f"util20|fixed|{m}|{f}|{b}"] = ci(per_rep(sel(ex, m, FIX, b, sims=fam[f]), "elig_util20"))
    ae = load("results/al_extra/*.csv")                  # AL with default and relaxed exposure caps (split 42)
    for m in MODELS:
        for b in (400, 1000):
            for tag in ("", "_caps4x12"):
                a = ae[(ae.model == m) & SEL.selected_mask(ae, tag) & (ae.budget == b) & (ae.noise == "0.0")]
                for k in ("elig_ndcg20", "elig_auc"):
                    extra[f"AL{tag or '_default'}|{m}|{b}|{k}|sims1-10+w0,.5,1"] = ci(per_rep(a[a.simulator.isin(SIMS_S8)], k))
            a = ae[(ae.model == m) & SEL.selected_mask(ae) & (ae.budget == 400) & (ae.noise == "0.0") & ae.simulator.isin(fam["formula"])]
            s = ex[(ex.model == m) & (ex.strategy == "systematic") & (ex.budget == 400) & (ex.noise == "0.0") & (ex.conf == "on")
                   & ex.simulator.isin(fam["formula"]) & (ex.split_seed == 42)]
            extra[f"util20|AL_vs_systematic_split42|{m}|formula|400"] = [ci(per_rep(a, "elig_util20"))[0], ci(per_rep(s, "elig_util20"))[0]]
    out["extra"] = extra

    json.dump(out, open(os.path.join(ROOT, "reports", "paper_numbers.json"), "w"), indent=1)
    # readable summary
    f3 = lambda v: f"{v[0]:.3f} [{v[1]:.3f}–{v[2]:.3f}]"
    print("== Table 1 (400 pairs): systematic | AL")
    for m in MODELS:
        print(m, " | ".join(f"{k[5:]} {f3(t1[f'{m}|systematic|400'][k])} / {f3(t1[f'{m}|AL|400'][k])}" for k in METRICS))
    print("== pooled fixed (AUC, NDCG@20)")
    for b in (100, 400, 1000, 2000):
        print(b, "  ".join(f"{m[:4]} {pooled[f'{m}|{b}']['elig_auc'][0]:.3f}/{pooled[f'{m}|{b}']['elig_ndcg20'][0]:.3f}" for m in MODELS),
              "| RN-LR ndcg", pooled[f"RN-LR|{b}|elig_ndcg20"], "auc", pooled[f"RN-LR|{b}|elig_auc"])
    print("== S7 (AUC/NDCG@20) excluded -> included")
    for m in MODELS:
        print(m, "  ".join(f"{b}: {s7[f'{m}|excluded|{b}']['elig_auc'][0]:.3f}/{s7[f'{m}|excluded|{b}']['elig_ndcg20'][0]:.3f} -> "
                           f"{s7[f'{m}|included|{b}']['elig_auc'][0]:.3f}/{s7[f'{m}|included|{b}']['elig_ndcg20'][0]:.3f}" for b in (100, 400, 1000)))
    print("== S8")
    for g, row in s8.items():
        print(g, {k: v for k, v in row.items()})


if __name__ == "__main__":
    main()
