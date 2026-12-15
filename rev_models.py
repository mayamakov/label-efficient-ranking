"""
Model configurations for the revision runner, and the pre-specified tuning grids.

Every model has a config named "submitted" that reproduces the submitted pipeline exactly
(the original training code is called unchanged). The other configs form the tuning grid,
which is fixed here BEFORE any test-set result of the tuned models is looked at:

  logistic_regression : C in {0.001, 0.01, 0.1, 1, 10, 100}           (6; C=1 = submitted)
  xgb                 : max_depth {2,4,8} x eta {0.05,0.3,0.85} x rounds {100,500}
                        (18; other params as submitted: rank:pairwise, lambda 1.7,
                         min_child_weight 3, gamma 1.17; d8/e0.85/r500 = submitted)
  ranknet             : lr {1e-3, 3e-4} x weight_decay {1e-4, 1e-2} x dropout {0.1, 0.3}
                        x batch {32, 64} x soft labels {off, on}        (32)
                        all with: same architecture (128-128-64-32, GELU, LayerNorm, residual),
                        Adam, ReduceLROnPlateau(0.5, patience 2), max 300 epochs,
                        early stopping on 20% of the labelled pairs (patience 5, min_delta 1e-5)
                        and the BEST validation weights restored (the submitted code kept the last).
                        Soft labels = target 0.55 + 0.09 (min(c,5) - 1) (as in a companion study on the same cohort;
                        prior pairs with weight 6 are capped at c=5); losses are confidence-weighted
                        in every config, as in the submitted code.
                        lr 1e-3 / wd 1e-4 / dropout 0.1 / batch 32 / soft on = configuration of a companion study.
                        x head {ln, nolast, noln} (96 in total), added after diagnosing score
                        saturation (LayerNorm right before fc_out bounds the score; the top of the list
                        is compressed): ln = submitted architecture, nolast = no LayerNorm before fc_out,
                        noln = no LayerNorm anywhere. Selected on validation like everything else.

Selection is done by tune_select.py on validation patients inside the training half
(run_experiment.py --tune), never on the test set.
"""
import itertools

XGB_BASE = {"objective": "rank:pairwise", "lambda": 1.7, "min_child_weight": 3, "gamma": 1.17,
            "random_state": 2, "verbosity": 0, "nthread": 1}


def _grid():
    g = {"logistic_regression": {}, "xgb": {}, "ranknet": {}}
    for C in (0.001, 0.01, 0.1, 1, 10, 100):
        g["logistic_regression"][f"lr_C{C:g}"] = dict(C=C)
    for d, e, r in itertools.product((2, 4, 8), (0.05, 0.3, 0.85), (100, 500)):
        g["xgb"][f"xgb_d{d}_e{e:g}_r{r}"] = dict(max_depth=d, eta=e, rounds=r)
    for head in ("ln", "nolast", "noln"):
        for lr, wd, do, bs, soft in itertools.product((1e-3, 3e-4), (1e-4, 1e-2), (0.1, 0.3), (32, 64), (0, 1)):
            nm = f"rn_lr{lr:g}_wd{wd:g}_do{do:g}_bs{bs}_soft{soft}" + ("" if head == "ln" else f"_head{head}")
            g["ranknet"][nm] = dict(lr=lr, wd=wd, dropout=do, batch=bs, soft=bool(soft), epochs=300,
                                    restore=True, head=head)
    for m in g:
        g[m]["submitted"] = None
    return g


GRID = _grid()


def get_cfg(model, name):
    if name not in GRID[model]:
        raise KeyError(f"unknown config {name!r} for {model}")
    return GRID[model][name]


# ----------------------------------------------------------------------------
# training + scoring
# ----------------------------------------------------------------------------
# Extra per-patient feature vectors for the engineered-feature and oracle linear baselines, set by the runner:
#   EXTRA["eng"]    : {patient_num: engineered features of the simulators (engineered_features())}
#   EXTRA["oracle"] : {patient_num: the 5 non-linear terms of rev_complex.N} (complexity family only)
EXTRA = {}

ENG_GROUPS = {   # recommendation groups used by the simulators' rules (doctor_heuristics.py)
    "treat_start": ["rec9", "rec10", "rec11"], "treat_upgrade": ["rec12"], "treat_replace": ["rec13"],
    "adv_img": ["rec6"], "adv_labs": ["rec2", "rec3"], "rout_img": ["rec5"], "basic_tests": ["rec1", "rec4"],
    "measures": ["rec8"], "consults": ["rec16", "rec17", "rec18"], "lifestyle": ["rec19", "rec20"],
    "admin": ["rec21"],
}


def engineered_features(df):
    """df: unscaled cohort. Group indicators, safety readiness, treatment without readiness, risk tiers,
    age bins, and group x z(risk) / group x z(age) interactions (all standardised over the cohort)."""
    import numpy as np
    import pandas as pd
    g = lambda cols: (df[[c for c in cols if c in df]].sum(1) > 0).astype(float).values
    age, risk = df.age.values.astype(float), df.risk.values.astype(float)
    za, zr = (age - age.mean()) / age.std(), (risk - risk.mean()) / risk.std()
    F = {f"g_{k}": g(v) for k, v in ENG_GROUPS.items()}
    treat = np.clip(F["g_treat_start"] + F["g_treat_upgrade"] + F["g_treat_replace"], 0, 1)
    ready = np.clip(F["g_basic_tests"] + F["g_measures"], 0, 1)
    F.update(treat_any=treat, safety_ready=ready, treat_not_ready=treat * (1 - ready))
    for q in (50, 75, 90, 97):
        F[f"risk_ge_p{q}"] = (risk >= np.percentile(risk, q)).astype(float)
    for lo, hi in ((0, 40), (0, 45), (70, 200), (75, 200), (80, 200)):
        F[f"age_{lo}_{hi}"] = ((age >= lo) & (age < hi)).astype(float)
    for k in list(ENG_GROUPS) + ["treat_any"]:
        base = F[f"g_{k}"] if k != "treat_any" else treat
        F[f"{k}_x_risk"], F[f"{k}_x_age"] = base * zr, base * za
    F["treat_x_riskhi"] = treat * F["risk_ge_p90"]
    M = pd.DataFrame(F)
    M = (M - M.mean()) / M.std().replace(0, 1)
    return {int(p): row for p, row in zip(df.patient_num.values, M.values.astype("float32"))}


def _lr_extra(pairs, df_tr, df_te, extra):
    """Bradley-Terry / logistic on [base features, extra features], same set-up as the LR baseline (C=1)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    import ranknet as R
    def feats(df):
        base = df[R.FEATURE_COLS].values.astype("float32")
        return {int(p): np.r_[b, extra[int(p)]] for p, b in zip(df.patient_num.values, base)}
    ftr, fte = feats(df_tr), feats(df_te)
    X, y, w = [], [], []
    for (a, b), c in pairs:
        d = ftr[int(a)] - ftr[int(b)]
        X += [d, -d]; y += [1, 0]; w += [c, c]
    lr = LogisticRegression(C=1.0, max_iter=5000, n_jobs=1).fit(np.array(X), np.array(y), sample_weight=np.array(w))
    return {p: float(v @ lr.coef_[0]) for p, v in fte.items()}


def fit_score(model, cfg_name, pairs, df_tr, df_te, seed, submitted_fn):
    """pairs: [((winner, loser), weight)]. Returns {patient_num: score} over df_te."""
    if model == "lr_eng":
        return _lr_extra(pairs, df_tr, df_te, EXTRA["eng"])
    if model == "lr_oracle":
        return _lr_extra(pairs, df_tr, df_te, EXTRA["oracle"])
    if cfg_name == "submitted":
        return submitted_fn(model, pairs, seed)
    cfg = get_cfg(model, cfg_name)
    if model == "logistic_regression":
        import logistic_regression as L
        from sklearn.linear_model import LogisticRegression
        Xm, y, w = L.build_pairwise_dataset_logistic_regression(pairs, df_tr, conf=True)
        lr = LogisticRegression(C=cfg["C"], max_iter=5000, n_jobs=1).fit(Xm, y, sample_weight=w)
        return {int(p): float(s) for p, s in L.score_patients_logistic(lr, df_te, recs_only=False)}
    if model == "xgb":
        import xgb as X
        params = dict(XGB_BASE, max_depth=cfg["max_depth"], eta=cfg["eta"])
        Xm, y, grp, w = X.build_xgb_pairwise_dataset(pairs, df_tr, conf=True)
        bst = X.train_xgb_ranker_group2(Xm, y, grp, params=params, num_boost_round=cfg["rounds"], w=w)
        return {int(p): float(s) for p, s in X.score_patients_xgb(bst, df_te, recs_only=False)}
    if model == "ranknet":
        return _ranknet(cfg, pairs, df_tr, df_te, seed)
    raise ValueError(model)


def _ranknet(cfg, pairs, df_tr, df_te, seed):
    import copy
    import numpy as np
    import torch
    import torch.nn as nn
    import ranknet as R
    torch.manual_seed(seed); torch.set_num_threads(1)
    rng = np.random.RandomState(seed)

    feats = {int(p): v for p, v in zip(df_tr["patient_num"].values, df_tr[R.FEATURE_COLS].values.astype("float32"))}
    Xi = torch.tensor(np.stack([feats[int(a)] for (a, _), _ in pairs]))
    Xj = torch.tensor(np.stack([feats[int(b)] for (_, b), _ in pairs]))
    c = np.array([float(w) for _, w in pairs], dtype="float32")
    tgt = 0.55 + 0.09 * (np.minimum(c, 5.0) - 1.0) if cfg["soft"] else np.ones_like(c)
    C, T = torch.tensor(c), torch.tensor(tgt.astype("float32"))

    n = len(pairs)
    perm = rng.permutation(n)
    n_val = max(1, int(round(0.2 * n)))
    va, tr = perm[:n_val], perm[n_val:]

    head = cfg.get("head", "ln")
    net = R.RankNet(input_dim=len(R.FEATURE_COLS), hidden_dim=128, dropout=cfg["dropout"],
                    use_layernorm=(head != "noln"))
    if head == "nolast":            # unbounded score: no LayerNorm between the last hidden layer and fc_out
        net.n4 = nn.Identity()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best, best_state, no_imp = float("inf"), None, 0
    for _ in range(cfg["epochs"]):
        net.train()
        order = tr[rng.permutation(len(tr))]
        for s in range(0, len(order), cfg["batch"]):
            b = torch.as_tensor(order[s:s + cfg["batch"]])
            d = (net(Xi[b]) - net(Xj[b])).squeeze(1)
            loss = (bce(d, T[b]) * C[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vb = torch.as_tensor(va)
            vl = bce((net(Xi[vb]) - net(Xj[vb])).squeeze(1), T[vb]).mean().item()
        sched.step(vl)
        if best - vl > 1e-5:
            best, no_imp = vl, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            no_imp += 1
            if no_imp >= 5:
                break
    if cfg["restore"] and best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        s = net(torch.tensor(df_te[R.FEATURE_COLS].values.astype("float32"))).squeeze(1).numpy()
    return {int(p): float(v) for p, v in zip(df_te["patient_num"].values, s)}
