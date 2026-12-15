"""
Controlled-complexity preference simulators (Methods 2.4, Supplementary Section S2.3).

A one-parameter family that moves from a purely linear priority policy to a strongly non-linear one,
so the effect of policy complexity on each learner can be measured directly:

    U_w(x) = (1 - w) * z(L(x)) + w * z(N(x)),      w in {0, 0.25, 0.5, 0.75, 1}
    simulator id = 100 + 100 * w   (100, 125, 150, 175, 200)

z() standardises over the cohort. Recommendation value v_r follows the companion study's ordinal rubric
(1.0 statin initiation / advanced lipid lowering; 0.75 upgrade / replacement; 0.5 pathophysiology work-up,
advanced imaging, lipidologist; 0.25 labs, monitoring, measurements, Doppler, other consult, dietitian,
lifestyle; 0 record curation).

L (linear, additive):   1.0 * z(risk) - 0.5 * z(age) + sum_r v_r * rec_r
N (non-linear, clinically motivated trade-offs; none of these is additive in the features):
  treatment window  : 2.0 * any_treatment * exp(-((age - 55) / 12)^2)      (benefit peaks in mid-life)
  guideline threshold: 1.5 * any_treatment * [risk >= P75]  - 0.5 * any_treatment * [risk < P25]
  need x actionability: 1.5 * max(z(risk), -1) * sum_r v_r                   (risk matters in proportion
                                                                               to what can be done about it)
  lifestyle by age  : 1.0 * any_lifestyle * [age < 50] - 0.5 * any_lifestyle * [age > 75]
  elderly restraint : -1.5 * [age > 80] * any_aggressive                      (advanced Rx / work-up)
where any_treatment = rec10|rec11|rec12|rec13, any_lifestyle = rec18|rec19, any_aggressive = rec11|rec3|rec6.

Linear R^2 of U_w on the 23 model features (synthetic_data (7)): w=0 1.00 ... w=1 0.60. (A first version with
2*sqrt(sum v_r) instead of the need x actionability term stayed at R^2 0.85 and had many ties in the top 20;
replaced before it was used in any model comparison.)

Labels: patient i preferred over j iff U_i > U_j; confidence 1..5 = quintile of |U_i - U_j| over all pairs
of the cohort (as simulators 6-10 derive confidence from the utility gap); |dU| < 1e-9 -> tie (0).
Reference ranking: sort by U (ties by patient_num). Patients without any recommendation are labelled like
everyone else (their L/N simply lack the recommendation terms).
"""
import numpy as np

W_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
VALUE = {"rec10": 1.0, "rec11": 1.0, "rec12": 0.75, "rec13": 0.75, "rec3": 0.5, "rec6": 0.5, "rec16": 0.5,
         "rec1": 0.25, "rec2": 0.25, "rec4": 0.25, "rec5": 0.25, "rec8": 0.25, "rec17": 0.25, "rec18": 0.25,
         "rec19": 0.25, "rec21": 0.0}


def sim_id(w):
    return 100 + int(round(100 * w))


def is_complex(k):
    return int(k) >= 100


def _z(x):
    x = np.asarray(x, float)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x * 0


def components(df):
    """df: cohort (unscaled), sorted by patient_num. Returns (L, N) arrays aligned with df rows."""
    g = lambda c: df[c].values.astype(float) if c in df else np.zeros(len(df))
    age, risk = df["age"].values.astype(float), df["risk"].values.astype(float)
    vsum = sum(v * g(c) for c, v in VALUE.items())
    treat = np.clip(g("rec10") + g("rec11") + g("rec12") + g("rec13"), 0, 1)
    life = np.clip(g("rec18") + g("rec19"), 0, 1)
    aggr = np.clip(g("rec11") + g("rec3") + g("rec6"), 0, 1)
    p25, p75 = np.percentile(risk, [25, 75])
    L = 1.0 * _z(risk) - 0.5 * _z(age) + vsum
    N = (2.0 * treat * np.exp(-((age - 55) / 12) ** 2)
         + 1.5 * treat * (risk >= p75) - 0.5 * treat * (risk < p25)
         + 1.5 * np.maximum(_z(risk), -1.0) * vsum
         + 1.0 * life * (age < 50) - 0.5 * life * (age > 75)
         - 1.5 * (age > 80) * aggr)
    return L, N


def oracle_terms(df):
    """The five non-additive terms of N as separate features (standardised): U_w is exactly linear in
    [model features, these terms] for every w. Used for the 'oracle' linear baseline."""
    g = lambda c: df[c].values.astype(float) if c in df else np.zeros(len(df))
    age, risk = df["age"].values.astype(float), df["risk"].values.astype(float)
    vsum = sum(v * g(c) for c, v in VALUE.items())
    treat = np.clip(g("rec10") + g("rec11") + g("rec12") + g("rec13"), 0, 1)
    life = np.clip(g("rec18") + g("rec19"), 0, 1)
    aggr = np.clip(g("rec11") + g("rec3") + g("rec6"), 0, 1)
    p25, p75 = np.percentile(risk, [25, 75])
    T = np.c_[treat * np.exp(-((age - 55) / 12) ** 2),
              1.5 * treat * (risk >= p75) - 0.5 * treat * (risk < p25),
              np.maximum(_z(risk), -1.0) * vsum,
              1.0 * life * (age < 50) - 0.5 * life * (age > 75),
              (age > 80) * aggr]
    T = (T - T.mean(0)) / np.where(T.std(0) > 0, T.std(0), 1)
    return {int(p): row.astype("float32") for p, row in zip(df.patient_num.values, T)}


def utilities(df):
    L, N = components(df)
    zl, zn = _z(L), _z(N)
    return {sim_id(w): (1 - w) * zl + w * zn for w in W_LEVELS}


def label_matrix(U):
    d = U[:, None] - U[None, :]
    a = np.abs(d)
    iu = np.triu_indices(len(U), 1)
    nz = a[iu][a[iu] >= 1e-9]
    edges = np.quantile(nz, [0.2, 0.4, 0.6, 0.8])
    conf = 1 + np.searchsorted(edges, a, side="right")
    W = (np.sign(d) * conf).astype(np.int8)
    W[a < 1e-9] = 0
    return W


def reference_ranking(subset_ids, ids, U):
    pos = {p: i for i, p in enumerate(ids)}
    keyed = sorted(((int(p), float(U[pos[int(p)]])) for p in subset_ids), key=lambda x: (-x[1], x[0]))
    n = len(keyed)
    return [(p, float(n - i)) for i, (p, _) in enumerate(keyed)]


def linearity(df, U, feature_cols):
    """R^2 of the best linear fit of U on the model features (how linear the policy is)."""
    X = np.c_[np.ones(len(df)), df[feature_cols].values.astype(float)]
    beta, *_ = np.linalg.lstsq(X, U, rcond=None)
    res = U - X @ beta
    return 1 - res.var() / U.var()
