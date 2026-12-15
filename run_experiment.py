"""
Fixed-sampling experiments: tuning on validation patients and test-set evaluation.

Mirrors the submitted pipeline (fixed.single_alpha_experiment -> single_doctor_experiment):
same samplers (pairs_selection.identify_candidate_pairs_for_stable_set), same models and
hyper-parameters (ranknet.py, xgb.py, logistic_regression.py), same 50/50 patient split and scaling.
What is new: seeds, any cohort file, a switch for the rule-derived prior pairs, a confidence
ablation, label noise, and the metrics in rev_metrics.py. One CSV row per run.

Example:
  python run_experiment.py --cohort "synthetic_data (7).xlsx" --seeds 0 1 2 \
      --models ranknet xgb logistic_regression --strategies systematic random \
      --budgets 100 200 400 1000 --priors off on --out results/fixed
"""
import os, sys, csv, time, zlib, random, argparse, warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import rev_data as D
import rev_metrics as M
import rev_models as RM
import rev_complex as RC

# alpha rows of the submitted notebooks: [N, kmeans, outlier, conflict, hamming, child, chain, random, systematic, inf, llm]
STRATEGIES = {
    "kmeans":      dict(alpha_kmeans_d=1),
    "outlier":     dict(alpha_outlier=1),
    "conflict":    dict(alpha_conflict=1),
    "hamming":     dict(alpha_pat=1),
    "graph_chain": dict(alpha_child=0.5, alpha_chain=0.5),
    "random":      dict(alpha_random=1),      # "semi-random" in the manuscript
    "systematic":  dict(alpha_sys=1),
}
XGB_PARAMS = {"objective": "rank:pairwise", "eta": 0.85, "max_depth": 8, "lambda": 1.7,
              "min_child_weight": 3, "gamma": 1.17, "random_state": 2, "verbosity": 0, "nthread": 1}
XGB_ROUNDS = 500
G = {}   # per-process globals (set once in the parent, inherited by fork)


# ----------------------------------------------------------------------------
# pair selection and labelling
# ----------------------------------------------------------------------------
def select_pairs(strategy, n_pairs, seed):
    from pairs_selection import identify_candidate_pairs_for_stable_set
    random.seed(seed); np.random.seed(seed)
    alphas = dict(alpha_kmeans_d=0, alpha_outlier=0, alpha_conflict=0, alpha_pat=0, alpha_child=0,
                  alpha_chain=0, alpha_random=0, alpha_sys=0, alpha_inf=0, alpha_llm=0)
    alphas.update(STRATEGIES[strategy])
    return identify_candidate_pairs_for_stable_set(
        graph=G["priors"]["graph"], patient_df_scaled=G["df_train_s"], patient_df=G["df_train"],
        common_pairs_dict={}, num_pairs=n_pairs, exclude_pairs=G["priors"]["exclude"],
        random_state=seed, **alphas)


def parse_noise(spec):
    """'0.1' -> ('uniform', 0.1): every label flipped with prob 0.1.
       't0.1' -> ('thurstone', 0.1): flip prob 1/(1+exp(c/tau)) for simulator confidence c (1..5), so uncertain
       choices are wrong more often (logistic/Thurstone choice model); tau set per simulator so that the MEAN
       flip rate over all decided pairs of the cohort equals 0.1 (same average error as uniform 0.1)."""
    s = str(spec)
    return ("thurstone", float(s[1:])) if s.startswith("t") else ("uniform", float(s))


def thurstone_tau(k, rate):
    key = (k, rate)
    if key not in G["tau"]:
        W = G["W"][k]
        c = np.abs(W[np.triu_indices(W.shape[0], 1)]).astype(float)
        c = c[c > 0]
        vals, cnt = np.unique(c, return_counts=True)
        f = lambda t: float((cnt / (1 + np.exp(vals / t))).sum() / cnt.sum())
        lo, hi = 1e-3, 1e3
        for _ in range(100):
            mid = (lo * hi) ** 0.5
            lo, hi = (mid, hi) if f(mid) < rate else (lo, mid)
        G["tau"][key] = (lo * hi) ** 0.5
    return G["tau"][key]


def label_pairs(pairs, k, noise, rng):
    """Simulator labels as [((winner, loser), confidence)]; ties dropped (as filter_pairs_by_doctor_truth)."""
    W, pos = G["W"][k], G["pos"]
    kind, rate = parse_noise(noise)
    tau = thurstone_tau(k, rate) if (kind == "thurstone" and rate > 0) else None
    out, n_tie, n_flip = [], 0, 0
    for a, b in pairs:
        w = int(W[pos[int(a)], pos[int(b)]])
        if w == 0:
            n_tie += 1
            continue
        win, lose = (int(a), int(b)) if w > 0 else (int(b), int(a))
        p = rate if kind == "uniform" else (1 / (1 + np.exp(abs(w) / tau)) if tau else 0.0)
        if p > 0 and rng.random() < p:
            win, lose = lose, win
            n_flip += 1
        out.append(((win, lose), float(abs(w))))
    return out, n_tie, n_flip


# ----------------------------------------------------------------------------
# models (training code of the submitted pipeline)
# ----------------------------------------------------------------------------
def fit_score(model, pairs, seed):
    """Train on [((winner, loser), weight)] and return {patient_num: score} for all test patients."""
    df_tr, df_te = G["df_train_s"], G["df_test_s"]
    if model == "ranknet":
        import torch
        import ranknet as R
        torch.manual_seed(seed); torch.set_num_threads(1)
        net = R.RankNet(input_dim=len(R.FEATURE_COLS), hidden_dim=128)
        net, _ = R.train_ranknet(net, _FastPairs(pairs, df_tr), batch_size=64, lr=1e-3, num_epochs=500)
        return {int(p): float(s) for p, s in R.score_patients_ranknet(net, df_te, recs_only=False)}
    if model == "xgb":
        import xgb as X
        Xm, y, grp, w = X.build_xgb_pairwise_dataset(pairs, df_tr, conf=True)
        bst = X.train_xgb_ranker_group2(Xm, y, grp, params=XGB_PARAMS, num_boost_round=XGB_ROUNDS, w=w)
        return {int(p): float(s) for p, s in X.score_patients_xgb(bst, df_te, recs_only=False)}
    if model == "logistic_regression":
        import logistic_regression as L
        Xm, y, w = L.build_pairwise_dataset_logistic_regression(pairs, df_tr, conf=True)
        lr = L.train_logistic_ranker(Xm, y, w)
        return {int(p): float(s) for p, s in L.score_patients_logistic(lr, df_te, recs_only=False)}
    raise ValueError(model)


class _FastPairs:
    """Same items as ranknet.PairwiseDatasetWithConfidence, with features looked up once."""
    def __init__(self, ranked_pairs, df):
        import torch, ranknet as R
        self.ranked_pairs = ranked_pairs
        feats = {int(p): torch.tensor(v, dtype=torch.float32)
                 for p, v in zip(df["patient_num"].values, df[R.FEATURE_COLS].values.astype("float32"))}
        self.items = [((feats[int(a)], feats[int(b)], torch.tensor(float(c), dtype=torch.float32)),
                       torch.tensor(1.0, dtype=torch.float32)) for (a, b), c in ranked_pairs]
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


# ----------------------------------------------------------------------------
# one run = one row
# ----------------------------------------------------------------------------
def evaluate(score_all, k):
    te, elig = G["test_ids"], G["test_elig"]
    row = {}
    for name, pop in (("elig", elig), ("all", te)):
        sc = {p: score_all[p] for p in pop}
        acc, auc, n = M.pairwise_acc_auc(sc, pop, G["ids"], G["W"][k])
        row.update({f"{name}_accuracy": acc, f"{name}_auc": auc, f"{name}_n_pairs": n})
        gold = [p for p, _ in G["gold"][k] if p in sc]
        row.update({f"{name}_{m}": v for m, v in M.ranking_metrics(sc, gold).items()})
    row.update(M.legacy_metrics({p: score_all[p] for p in elig}, G["gold"][k]))
    util = G.get("util", {}).get(k)
    row.update({f"elig_util{kk}": np.nan for kk in (10, 20, 50)})     # fixed CSV header
    if util:                       # captured utility: utility-based simulators only, eligible patients
        u = np.array([util[p] for p in elig])
        best = np.sort(u)[::-1]
        pred = sorted(elig, key=lambda p: (-score_all[p], p))
        for kk in (10, 20, 50):
            got = np.mean([util[p] for p in pred[:kk]])
            row[f"elig_util{kk}"] = float((got - u.mean()) / (best[:kk].mean() - u.mean()))
    if "gold_elig" in G:           # sensitivity analysis (--ref-eligible): see eligible_reference
        ge = G["gold_elig"].get(k)
        rm = M.ranking_metrics({p: score_all[p] for p in elig}, ge) if ge is not None else None
        for m in REF_ELIG_METRICS:
            row[f"eligc_{m}"] = rm[m] if rm is not None else row[f"elig_{m}"]
    return row


REF_ELIG_METRICS = ("p10", "p20", "p50", "map20", "ndcg20", "ndcg20_lin", "tau", "rbo")


def eligible_reference(sims, test_elig, ids, W, P):
    """Reference rankings of the rule-based simulators (1-5) with Copeland scores computed among the eligible
    held-out patients only. The primary analysis computes the scores among all held-out patients and restricts
    the ranking to the eligible ones; the utility-based simulators are not affected. Written as eligc_* columns."""
    return {k: [p for p, _ in D.reference_ranking(k, test_elig, ids, W[k], P)] for k in sims if k <= 5}


def run_one(task):
    model, strategy, budget, priors, conf, noise, seed, k, cfg = task
    t0 = time.time()
    key = dict(cohort=G["cohort"], split_seed=G["split_seed"], seed=seed, simulator=k, model=model,
               strategy=strategy, budget=budget, priors=priors, conf=conf, noise=noise, config=cfg,
               eval_set=G["eval_set"])
    try:
        if model == "risk_only":
            score = {int(p): float(r) for p, r in zip(G["df_test"]["patient_num"], G["df_test"]["risk"])}
            n_lab = n_tie = n_flip = n_prior = 0
        else:
            rng = random.Random(zlib.crc32(f"{seed}|{k}|{strategy}|{budget}".encode()))
            pairs, n_tie, n_flip = label_pairs(G["raw"][(strategy, budget, seed)], k, noise, rng)
            n_lab = len(pairs)
            prior = (G["priors"]["aut"] + G["priors"]["recp"]) if priors == "on" else []
            n_prior = len(prior)
            train = pairs + prior
            if conf == "off":           # binary supervision: no confidence weights, hard targets
                train = [(p, 1.0) for p, _ in train]
                cfg = cfg.replace("_soft1", "_soft0")
            score = RM.fit_score(model, cfg, train, G["df_train_s"], G["df_test_s"], seed, fit_score)
        row = dict(key, n_labeled=n_lab, n_ties_dropped=n_tie, n_flipped=n_flip, n_prior_pairs=n_prior,
                   **evaluate(score, k), seconds=round(time.time() - t0, 1), error="")
    except Exception as e:                                   # keep the grid running, record the failure
        row = dict(key, error=repr(e)[:300], seconds=round(time.time() - t0, 1))
    return row


KEYS = ["cohort", "split_seed", "seed", "simulator", "model", "strategy", "budget", "priors", "conf", "noise",
        "config", "eval_set"]
KEY_DEFAULTS = {"config": "submitted", "eval_set": "test"}     # for CSVs written before these columns existed


def load_configs(spec, block=None):
    """'submitted' -> every model uses the submitted config; else a JSON {model: {priors: {budget: cfg}}}
    written by tune_select.py (a budget without an entry uses the nearest tuned budget)."""
    if spec == "submitted":
        return lambda m, p, b: "submitted"
    import json
    J = json.load(open(spec))
    def pick(m, p, b):
        if m not in J:                  # fixed-specification baselines (lr_eng, lr_oracle)
            return "fixed"
        tab = J[m][block or p]
        bb = min(tab, key=lambda x: (abs(int(x) - b), int(x)))
        return tab[bb]
    return pick


def utility_tables(df, ids, U, P, sims):
    """{k: {patient_num: utility}} for utility-based simulators (6-10: score functions; 100+: U_w).
    Also fills the extra feature tables of the engineered-feature and oracle linear baselines."""
    import doctor_heuristics as dh
    RM.EXTRA["eng"] = RM.engineered_features(df)
    RM.EXTRA["oracle"] = RC.oracle_terms(df)
    out = {}
    for k in sims:
        if RC.is_complex(k):
            out[k] = {int(p): float(u) for p, u in zip(ids, U[k])}
        elif 6 <= k <= 10:
            out[k] = {int(p): float(dh.SCORE_FUNCS[k](P[int(p)])) for p in ids}
    return out


def tune_split(df_train, df_train_s, tune_seed, frac=0.3):
    """Validation patients inside the training half (patient-level split, 350 / 150 for a 500-patient half);
    the test half is not touched. 350 keeps budget 1000 feasible under the per-patient exposure caps."""
    from sklearn.model_selection import train_test_split
    tr, va = train_test_split(sorted(df_train["patient_num"].unique()), test_size=frac, random_state=tune_seed)
    tr, va = set(int(x) for x in tr), set(int(x) for x in va)
    m_tr, m_va = df_train["patient_num"].isin(tr), df_train["patient_num"].isin(va)
    return df_train[m_tr], df_train[m_va], df_train_s[m_tr.values], df_train_s[m_va.values]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default=os.path.join(ROOT, "synthetic_data (7).xlsx"))
    ap.add_argument("--cohort-name", default=None)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--models", nargs="+", default=["ranknet", "xgb", "logistic_regression"])
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    ap.add_argument("--budgets", type=int, nargs="+", default=[100, 200, 300, 400, 500, 600, 700, 800, 900, 1000])
    ap.add_argument("--priors", nargs="+", default=["off", "on"], choices=["off", "on"])
    ap.add_argument("--conf", nargs="+", default=["on"], choices=["on", "off"])
    ap.add_argument("--noise", nargs="+", default=["0.0"],
                    help="uniform flip rate (e.g. 0.1) or confidence-dependent 't<rate>' (e.g. t0.1)")
    ap.add_argument("--simulators", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "fixed"))
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    ap.add_argument("--configs", default="submitted",
                    help="'submitted' or a tuned-config JSON from tune_select.py; '{split}' in the path is replaced by "
                         "the split seed (e.g. reports/tuned_configs_split{split}.json)")
    ap.add_argument("--config-block", default=None, choices=["off", "on"],
                    help="use the configs tuned with this priors setting for every run (e.g. 'off' for the "
                         "prior-pair analysis, so that both arms use the same configurations)")
    ap.add_argument("--grid", action="store_true", help="run every config of rev_models.GRID (tuning)")
    ap.add_argument("--tune-seed", type=int, default=None,
                    help="tuning mode: evaluate on validation patients split off the training half with this seed")
    ap.add_argument("--no-risk-only", action="store_true")
    ap.add_argument("--ref-eligible", action="store_true",
                    help="also write eligc_* ranking metrics (Copeland scores among eligible patients only)")
    ap.add_argument("--grid-match", default=None,
                    help="with --grid: only configs whose name matches this regex (re.search)")
    a = ap.parse_args()

    df = D.load_cohort(a.cohort)
    name = a.cohort_name or os.path.splitext(os.path.basename(a.cohort))[0].replace(" ", "_")
    df_train, df_test, df_train_s, df_test_s, _ = D.split_and_scale(df, a.split_seed)
    eval_set = "test"
    if a.tune_seed is not None:      # the scaler stays the one fitted on the whole training half
        df_train, df_test, df_train_s, df_test_s = tune_split(df_train, df_train_s, a.tune_seed)
        eval_set = f"val{a.tune_seed}"
    print(f"[data] cohort={name} n={len(df)} train={len(df_train)} {eval_set}={len(df_test)} jobs={a.jobs}", flush=True)
    ids, W = D.simulator_labels(df, a.jobs)
    U = {}
    if any(RC.is_complex(k) for k in a.simulators):        # controlled-complexity family (rev_complex.py)
        U = RC.utilities(df)
        for k in a.simulators:
            if RC.is_complex(k):
                W[k] = RC.label_matrix(U[k])
                print(f"[sim {k}] linear R^2 of utility on model features = "
                      f"{RC.linearity(df, U[k], D.FEATURE_COLS):.3f}", flush=True)
    P = D.patient_dicts(df)
    test_ids = sorted(int(x) for x in df_test["patient_num"])
    G.update(cohort=name, split_seed=a.split_seed, eval_set=eval_set, ids=ids, pos={p: i for i, p in enumerate(ids)}, W=W,
             df_train=df_train, df_test=df_test, df_train_s=df_train_s, df_test_s=df_test_s,
             test_ids=test_ids, test_elig=[p for p in test_ids if P[p]["rec_sum"] > 0],
             gold={k: (RC.reference_ranking(test_ids, ids, U[k]) if RC.is_complex(k)
                       else D.reference_ranking(k, test_ids, ids, W[k], P)) for k in a.simulators},
             tau={}, util=utility_tables(df, ids, U, P, a.simulators),
             priors=D.prior_pairs(df_train, a.split_seed), raw={})
    if a.ref_eligible:
        G["gold_elig"] = eligible_reference(a.simulators, G["test_elig"], ids, W, P)
    print(f"[data] test eligible={len(G['test_elig'])}/{len(test_ids)}; prior pairs: aut={len(G['priors']['aut'])} "
          f"(of {G['priors']['n_aut_all']}), recp={len(G['priors']['recp'])} (of {G['priors']['n_rec_all']})", flush=True)

    os.makedirs(a.out, exist_ok=True)
    out_csv = os.path.join(a.out, f"{name}_split{a.split_seed}" + ("" if eval_set == "test" else f"_{eval_set}") + ".csv")
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as fh:
            done = {tuple(str(r.get(c) or KEY_DEFAULTS.get(c, "")) for c in KEYS)
                    for r in csv.DictReader(fh) if not r.get("error")}

    pick = load_configs(a.configs.replace("{split}", str(a.split_seed)), a.config_block)
    import re
    def cfgs(m, p, b):
        if not a.grid:
            return [pick(m, p, b)]
        return [c for c in RM.GRID[m] if a.grid_match is None or re.search(a.grid_match, c)]
    tasks = [(m, s, b, p, c, nz, sd, k, cf) for sd in a.seeds for s in a.strategies for b in a.budgets
             for m in a.models for p in a.priors for cf in cfgs(m, p, b)
             for c in a.conf for nz in a.noise for k in a.simulators]
    if not a.no_risk_only:
        tasks += [("risk_only", "none", 0, "off", "on", 0.0, a.seeds[0], k, "none") for k in a.simulators]
    def kt(t): return tuple(str(x) for x in (name, a.split_seed, t[6], t[7], t[0], t[1], t[2], t[3], t[4], t[5],
                                             t[8], eval_set))
    tasks = [t for t in tasks if kt(t) not in done]
    tasks.sort(key=lambda t: t[0] != "ranknet")     # slowest model first -> better load balance
    print(f"[plan] {len(tasks)} runs to do ({len(done)} already in {out_csv})", flush=True)

    for s, b, sd in sorted({(t[1], t[2], t[6]) for t in tasks if t[0] != "risk_only"}):
        t0 = time.time()
        G["raw"][(s, b, sd)] = select_pairs(s, b, sd)
        print(f"[pairs] {s} N={b} seed={sd}: {len(G['raw'][(s, b, sd)])} pairs in {time.time()-t0:.0f}s", flush=True)

    fields, n = None, 0
    with Pool(a.jobs) as pool:
        for row in pool.imap_unordered(run_one, tasks, chunksize=1):
            if row.get("error"):
                print("[error]", {c: row[c] for c in KEYS}, row["error"], flush=True)
            if fields is None and not row.get("error"):
                new = not os.path.exists(out_csv)
                if new:
                    fields = list(row.keys())
                else:                                   # resume: keep the existing header
                    with open(out_csv) as f0:
                        fields = next(csv.reader(f0))
                fh = open(out_csv, "a", newline="")
                wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                if new:
                    wr.writeheader()
            if fields is not None:
                wr.writerow(row); fh.flush()
            n += 1
            if n % 50 == 0:
                print(f"[progress] {n}/{len(tasks)}", flush=True)
    print(f"[done] {n} runs -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
