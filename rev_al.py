"""
Active-learning runner for the revision (same data, labels, models, configs and metrics as run_experiment.py).

Trajectory: warm start = the fixed 'systematic' sampler's first N0 pairs (default 100, as submitted), then rounds
of B new pairs (default 100) chosen by the CURRENT model of the same family, retraining on all labelled pairs
after every round, up to --max-budget. Every budget along the trajectory is evaluated on the test half
(one CSV row per budget, strategy = 'al_<heuristic>_<mode>').

Candidate pairs (all heuristics): both patients in the training half with >= 1 recommendation; admissible as
in Supplementary S3 (recommendation sets differ, or |age diff| > 4, or |risk diff| > 2); not labelled yet;
not one of the rule-derivable prior pairs (also excluded by the fixed samplers); exposure caps: a patient appears
in at most 2 new pairs per round and at most 6 labelled pairs overall.

Heuristics (scores s of the current model, min-max normalised over the training patients):
  topk        Top-of-List Margin Refinement, as active_learning_xgbrnlr.suggest_*5_topk: pairs with at least
              one patient in the current top K=100, 0.02 <= |ds| <= 0.35; priority
              0.6 (1 - norm |ds|) + 0.4 norm(top bonus), top bonus = (K+1-rank_i)+(K+1-rank_j) (ranks clipped at K+1);
              falls back to the whole pool (no top-K / gap limits) if not enough pairs.
  uncertainty classic margin (uncertainty) sampling: smallest |ds| over the whole pool.
  qbc         query by committee: 5 models trained on bootstrap resamples of the labelled pairs; priority =
              variance over the committee of sigmoid(s_i - s_j) (each member's scores z-scored).
  diversity   coverage-aware diversity (the facility-location heuristic of the submission, written once for all
              models): candidates = the 2,000 pool pairs with the smallest |ds| >= 0.02; each pair is embedded as
              (1 - norm |ds|, norm |age diff|, norm |risk diff|, norm Jaccard(recommendation sets)), L2-normalised;
              pairs are then chosen greedily (within the exposure caps) to maximise the facility-location coverage
              sum_k max_{chosen c} cos(k, c) over the candidates, each gain multiplied by (1 + 0.4 topness),
              topness = norm((K+1-rank_i)+(K+1-rank_j)), K=100, as in the submission.
  random      admissible pairs uniformly at random (the AL control: same constraints, no model).
Modes: 'pure' (top priority first) or '7030' (70% by priority, 30% random from the remaining pool, preferring
patients with the fewest labelled pairs) - as the submitted 70/30 exploitation-exploration.
Not reproduced from the submission: the group-diversity penalty and the SHAP / stability / stratified / DPP
heuristics.

Usage: python rev_al.py --simulators 1 6 --models ranknet --heuristics topk uncertainty --modes pure 7030 \
         --seeds 0 --configs reports/tuned_configs_split{split}.json --out results/al
"""
import os, sys, csv, time, zlib, random, argparse, warnings
from collections import Counter
from multiprocessing import Pool
import numpy as np

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import rev_data as D
import rev_models as RM
import rev_complex as RC
import run_experiment as RE

G = RE.G
REC = D.REC_COLS


def build_pool():
    """Admissible candidate pairs among eligible training patients (indices into G['tr_ids'])."""
    df = G["df_train"].sort_values("patient_num")
    ids = df.patient_num.astype(int).values
    elig = df[REC].values.sum(1) > 0
    ids, df = ids[elig], df[elig]
    R = df[REC].values.astype(np.int8)
    age, risk = df.age.values, df.risk.values
    G["pool_R"], G["pool_age"], G["pool_risk"] = R.astype(bool), age.astype(float), risk.astype(float)
    iu = np.triu_indices(len(ids), 1)
    ham = (R[iu[0]] != R[iu[1]]).sum(1)
    ok = (ham >= 1) | (np.abs(age[iu[0]] - age[iu[1]]) > 4) | (np.abs(risk[iu[0]] - risk[iu[1]]) > 2)
    excl = G["excl"]
    a, b = iu[0][ok], iu[1][ok]
    keep = np.array([frozenset((int(ids[x]), int(ids[y]))) not in excl for x, y in zip(a, b)])
    G["pool_ids"], G["pool_a"], G["pool_b"] = ids, a[keep], b[keep]


def _norm(x):
    x = np.asarray(x, float)
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)


def diversity_order(s, n, used, overall, n_cand=2000, K=100, top_weight=0.4):
    """Coverage-aware diversity: greedy facility-location selection of up to n pool pairs within the exposure caps."""
    a, b = G["pool_a"], G["pool_b"]
    ds = np.abs(s[a] - s[b])
    cr, ct = G["cap_round"], G["cap_total"]
    ok = (ds >= 0.02) & np.array([overall[x] < ct and overall[y] < ct for x, y in zip(a, b)])
    if used:
        ok[list(used)] = False
    cand = np.flatnonzero(ok)
    if len(cand) == 0:
        return []
    cand = cand[np.argsort(ds[cand], kind="stable")[:n_cand]]
    ca, cb = a[cand], b[cand]
    R = G["pool_R"]
    inter, union = (R[ca] & R[cb]).sum(1), (R[ca] | R[cb]).sum(1)
    jac = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    emb = np.column_stack([1 - _norm(ds[cand]), _norm(np.abs(G["pool_age"][ca] - G["pool_age"][cb])),
                           _norm(np.abs(G["pool_risk"][ca] - G["pool_risk"][cb])), _norm(jac)])
    emb = emb / np.maximum(1e-12, np.sqrt((emb ** 2).sum(1, keepdims=True)))
    sim = emb @ emb.T
    rank = np.empty(len(s), int)
    rank[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
    boost = 1 + top_weight * _norm((K + 1 - np.minimum(rank[ca], K + 1)) + (K + 1 - np.minimum(rank[cb], K + 1)))
    covered = np.zeros(len(cand))
    free = np.ones(len(cand), bool)
    per_round = Counter()
    order = []
    while len(order) < n and free.any():
        gain = np.maximum(0.0, sim - covered[:, None]).sum(0) * boost
        gain[~free] = -1.0
        c = int(np.argmax(gain))
        if gain[c] < 0:
            break
        free[c] = False
        x, y = ca[c], cb[c]
        if per_round[x] >= cr or per_round[y] >= cr or overall[x] + per_round[x] >= ct or overall[y] + per_round[y] >= ct:
            continue
        order.append(int(cand[c]))
        per_round[x] += 1; per_round[y] += 1
        covered = np.maximum(covered, sim[:, c])
    return order


def priority(heur, model, cfg, labelled, seed, s_tr, used=None, overall=None):
    """Priority per pool pair (higher = ask first) and a mask of eligible-for-this-heuristic pairs."""
    a, b = G["pool_a"], G["pool_b"]
    if heur == "random":
        return np.random.RandomState(seed).rand(len(a)), np.ones(len(a), bool)
    s = _norm(s_tr)
    ds = np.abs(s[a] - s[b])
    if heur == "uncertainty":
        return -ds, np.ones(len(a), bool)
    if heur == "topk":
        K = 100
        rank = np.empty(len(s), int)
        rank[np.argsort(-s)] = np.arange(1, len(s) + 1)
        ri, rj = np.minimum(rank[a], K + 1), np.minimum(rank[b], K + 1)
        bonus = (K + 1 - ri) + (K + 1 - rj)
        mask = ((rank[a] <= K) | (rank[b] <= K)) & (ds >= 0.02) & (ds <= 0.35)
        pr = 0.6 * (1 - _norm(ds)) + 0.4 * _norm(bonus)
        return pr, mask
    if heur == "qbc":
        rng = np.random.RandomState(seed)
        probs = []
        for m in range(5):
            boot = [labelled[i] for i in rng.randint(0, len(labelled), len(labelled))]
            sc = RM.fit_score(model, cfg, boot, G["df_train_s"], G["df_pool_s"], seed + 101 * (m + 1), RE.fit_score)
            v = np.array([sc[int(p)] for p in G["pool_ids"]])
            v = (v - v.mean()) / (v.std() + 1e-12)
            probs.append(1 / (1 + np.exp(-(v[a] - v[b]))))
        return np.var(np.array(probs), 0), np.ones(len(a), bool)
    if heur == "diversity":
        order = diversity_order(s, G["round"], used or set(), overall if overall is not None else Counter())
        pr = -1e6 - ds                                   # fallback (if too few chosen): smallest |ds| first
        pr[order] = np.arange(len(order), 0, -1, dtype=float)
        mask = np.zeros(len(a), bool)
        mask[order] = True
        return pr, mask
    raise ValueError(heur)


def choose(pr, mask, mode, n, used, overall, rng):
    a, b, ids = G["pool_a"], G["pool_b"], G["pool_ids"]
    per_round = Counter()
    chosen = []

    def ok(i):
        x, y = a[i], b[i]
        cr, ct = G["cap_round"], G["cap_total"]
        return (i not in used and per_round[x] < cr and per_round[y] < cr and overall[x] < ct and overall[y] < ct)

    def take(i):
        chosen.append(i); used.add(i)
        per_round[a[i]] += 1; per_round[b[i]] += 1; overall[a[i]] += 1; overall[b[i]] += 1

    n_exploit = n if mode == "pure" else int(round(0.7 * n))
    for stage_mask in (mask, np.ones(len(a), bool)):             # fall back to the whole pool if needed
        for i in np.argsort(-np.where(stage_mask, pr, -np.inf), kind="stable"):
            if len(chosen) >= n_exploit or not stage_mask[i]:
                break
            if ok(i):
                take(i)
        if len(chosen) >= n_exploit:
            break
    if mode == "7030":
        rest = [i for i in rng.permutation(len(a)) if ok(i)]
        rest.sort(key=lambda i: overall[a[i]] + overall[b[i]])    # prefer rarely seen patients (stable on shuffle)
        for i in rest:
            if len(chosen) >= n:
                break
            if ok(i):
                take(i)
    return [(int(ids[a[i]]), int(ids[b[i]])) for i in chosen]


def trajectory(task):
    model, heur, mode, k, noise, seed = task
    t0 = time.time()
    rows = []
    key = dict(cohort=G["cohort"], split_seed=G["split_seed"], seed=seed, simulator=k, model=model,
               strategy=f"al_{heur}_{mode}{G['tag']}", priors="off", conf="on", noise=noise, eval_set=G["eval_set"])
    try:
        rng = np.random.RandomState(zlib.crc32(f"{seed}|{k}|{heur}|{mode}|{model}".encode()))
        lab_rng = random.Random(zlib.crc32(f"{seed}|{k}|al".encode()))
        pos = {int(p): i for i, p in enumerate(G["pool_ids"])}
        raw = list(G["warm"][seed])
        used, overall = set(), Counter()
        pidx = {(int(G["pool_ids"][x]), int(G["pool_ids"][y])): i for i, (x, y) in enumerate(zip(G["pool_a"], G["pool_b"]))}
        for x, y in raw:
            i = pidx.get((min(x, y), max(x, y)))
            if i is not None:
                used.add(i)
            for p in (x, y):
                if p in pos:
                    overall[pos[p]] += 1
        labelled, n_tie, n_flip = RE.label_pairs(raw, k, noise, lab_rng)
        budget = len(raw)
        while True:
            cfg = G["pick"](model, "off", budget)
            sc = RM.fit_score(model, cfg, labelled, G["df_train_s"], G["df_all_s"], seed, RE.fit_score)
            ev = RE.evaluate({p: sc[p] for p in G["test_ids"]}, k)
            rows.append(dict(key, budget=budget, config=cfg, n_labeled=len(labelled), n_ties_dropped=n_tie,
                             n_flipped=n_flip, n_prior_pairs=0, **ev, seconds=round(time.time() - t0, 1), error=""))
            if budget >= G["max_budget"]:
                break
            s_tr = np.array([sc[int(p)] for p in G["pool_ids"]])
            pr, mask = priority(heur, model, cfg, labelled, seed + budget, s_tr, used, overall)
            new = choose(pr, mask, mode, G["round"], used, overall, rng)
            if not new:
                break
            lab, t, f = RE.label_pairs(new, k, noise, lab_rng)
            labelled += lab; n_tie += t; n_flip += f
            budget += len(new)
    except Exception as e:
        import traceback
        rows.append(dict(key, budget=-1, error=(repr(e) + " | " + traceback.format_exc().splitlines()[-3])[:300],
                         seconds=round(time.time() - t0, 1)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default=os.path.join(ROOT, "synthetic_data (7).xlsx"))
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--tune-seed", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--models", nargs="+", default=["ranknet", "xgb", "logistic_regression"])
    ap.add_argument("--heuristics", nargs="+", default=["topk", "uncertainty", "qbc", "diversity", "random"])
    ap.add_argument("--modes", nargs="+", default=["pure", "7030"])
    ap.add_argument("--simulators", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--noise", nargs="+", default=["0.0"])
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--round", type=int, default=100)
    ap.add_argument("--max-budget", type=int, default=1000)
    ap.add_argument("--cap-round", type=int, default=2, help="max new pairs per patient per round")
    ap.add_argument("--cap-total", type=int, default=6, help="max labelled pairs per patient overall")
    ap.add_argument("--tag", default="", help="suffix for the strategy name (e.g. _caps4x12)")
    ap.add_argument("--configs", default=os.path.join(ROOT, "reports", "tuned_configs_split{split}.json"),
                    help="tuned-config JSON; '{split}' is replaced by the split seed")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "al"))
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    ap.add_argument("--ref-eligible", action="store_true",
                    help="also write eligc_* ranking metrics (Copeland scores among eligible patients only)")
    a = ap.parse_args()

    df = D.load_cohort(a.cohort)
    name = os.path.splitext(os.path.basename(a.cohort))[0].replace(" ", "_")
    df_train, df_test, df_train_s, df_test_s, _ = D.split_and_scale(df, a.split_seed)
    eval_set = "test"
    if a.tune_seed is not None:
        df_train, df_test, df_train_s, df_test_s = RE.tune_split(df_train, df_train_s, a.tune_seed)
        eval_set = f"val{a.tune_seed}"
    ids, W = D.simulator_labels(df, a.jobs)
    U = RC.utilities(df) if any(RC.is_complex(k) for k in a.simulators) else {}
    for k in a.simulators:
        if RC.is_complex(k):
            W[k] = RC.label_matrix(U[k])
    P = D.patient_dicts(df)
    test_ids = sorted(int(x) for x in df_test["patient_num"])
    priors = D.prior_pairs(df_train, a.split_seed)
    import pandas as pd
    G.update(cohort=name, split_seed=a.split_seed, eval_set=eval_set, ids=ids, pos={p: i for i, p in enumerate(ids)},
             W=W, df_train=df_train, df_test=df_test, df_train_s=df_train_s, df_test_s=df_test_s,
             df_all_s=pd.concat([df_train_s, df_test_s]), test_ids=test_ids,
             test_elig=[p for p in test_ids if P[p]["rec_sum"] > 0],
             gold={k: (RC.reference_ranking(test_ids, ids, U[k]) if RC.is_complex(k)
                       else D.reference_ranking(k, test_ids, ids, W[k], P)) for k in a.simulators},
             priors=priors, excl={frozenset(p) for p in priors["exclude"]}, tau={}, raw={},
             pick=RE.load_configs(a.configs.replace("{split}", str(a.split_seed))), round=a.round, max_budget=a.max_budget,
             cap_round=a.cap_round, cap_total=a.cap_total, tag=a.tag,
             util=RE.utility_tables(df, ids, U, P, a.simulators))
    if a.ref_eligible:
        G["gold_elig"] = RE.eligible_reference(a.simulators, G["test_elig"], ids, W, P)
    build_pool()
    G["df_pool_s"] = df_train_s[df_train_s.patient_num.isin(set(int(x) for x in G["pool_ids"]))]
    G["warm"] = {sd: [tuple(map(int, p)) for p in RE.select_pairs("systematic", a.warm, sd)] for sd in a.seeds}
    print(f"[data] {eval_set}: train {len(df_train)}, pool {len(G['pool_a'])} pairs over {len(G['pool_ids'])} "
          f"eligible patients; warm start {a.warm} systematic; rounds of {a.round} to {a.max_budget}", flush=True)

    tasks = [(m, h, md, k, nz, sd) for sd in a.seeds for m in a.models for h in a.heuristics
             for md in (["pure"] if h == "random" else a.modes) for k in a.simulators for nz in a.noise]
    tasks.sort(key=lambda t: (t[0] != "ranknet", t[1] != "qbc"))
    os.makedirs(a.out, exist_ok=True)
    out_csv = os.path.join(a.out, f"{name}_split{a.split_seed}" + ("" if eval_set == "test" else f"_{eval_set}") + ".csv")
    print(f"[plan] {len(tasks)} trajectories -> {out_csv}", flush=True)
    fields, fh, wr, n = None, None, None, 0
    with Pool(a.jobs) as pool:
        for rows in pool.imap_unordered(trajectory, tasks, chunksize=1):
            for row in rows:
                if row.get("error"):
                    print("[error]", {c: row.get(c) for c in ("model", "strategy", "simulator", "noise", "seed")}, row["error"], flush=True)
                    continue
                if fields is None:
                    new = not os.path.exists(out_csv)
                    fields = list(row.keys()) if new else next(csv.reader(open(out_csv)))
                    fh = open(out_csv, "a", newline="")
                    wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                    if new:
                        wr.writeheader()
                wr.writerow(row)
            if fh:
                fh.flush()
            n += 1
            if n % 25 == 0:
                print(f"[progress] {n}/{len(tasks)}", flush=True)
    print(f"[done] {n} trajectories -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
