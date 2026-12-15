"""
Generator for additional synthetic cohorts (Methods 2.3, Supplementary Section S1).

The script that produced the submitted cohort ('synthetic_data (7).xlsx') is not available; its documented
structure is: age ~ truncated normal, risk = rank-preserving transform of age (Spearman 0.993 in the file),
recommendations sampled by risk category with dependency constraints. This generator reproduces that structure
from the submitted cohort itself (semi-parametric), with one added parameter for the age-risk coupling:

  age   ~ Normal(mu, sd) truncated to [18, 100], mu/sd = mean/sd of the reference cohort's age
  risk  = F_risk^-1( Phi( rho * z_age + sqrt(1 - rho^2) * e ) ),  z_age = Phi^-1(F_age(age)), e ~ N(0,1)
          F_risk^-1 = empirical quantile function of the reference risk (P99-capped, as rev_data.load_cohort)
          rho = 1 reproduces the rank-preserving coupling; rho = 0 makes risk independent of age
  recs  = the complete recommendation vector of a reference patient drawn at random from the same risk band
          (bands = reference risk quintiles), so marginal prevalences, co-occurrence patterns and the original
          dependency constraints (mutually exclusive treatments, no redundant tests) are preserved exactly
          within each band.
Output: CSV with patient_num, age, risk (integer, as in the reference), rec1..rec21.

Usage: python rev_cohort.py --rho 1 --seed 1 --out data/cohorts/rho1_seed1.csv
"""
import os, argparse
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
REC_COLS = [f"rec{i}" for i in range(1, 22)]


def generate(ref, rho, seed, n=1000):
    rng = np.random.default_rng(seed)
    ref = ref.copy()
    ref["risk"] = ref["risk"].clip(upper=np.percentile(ref["risk"], 99))
    mu, sd = ref.age.mean(), ref.age.std()
    a, b = (18 - mu) / sd, (100 - mu) / sd
    age = np.round(stats.truncnorm.rvs(a, b, loc=mu, scale=sd, size=n, random_state=rng)).astype(int)
    u_age = (stats.rankdata(age, method="average") - 0.5) / n
    z = rho * stats.norm.ppf(u_age) + np.sqrt(max(0.0, 1 - rho ** 2)) * rng.standard_normal(n)
    u_risk = stats.norm.cdf(z)
    risk = np.round(np.quantile(ref["risk"].values, u_risk)).astype(int)
    edges = np.quantile(ref["risk"], [0.2, 0.4, 0.6, 0.8])
    ref_band = np.searchsorted(edges, ref["risk"].values, side="right")
    new_band = np.searchsorted(edges, risk, side="right")
    R = ref[REC_COLS].values
    recs = np.zeros((n, len(REC_COLS)), int)
    for bnd in np.unique(new_band):
        pool = np.where(ref_band == bnd)[0]
        idx = np.where(new_band == bnd)[0]
        recs[idx] = R[rng.choice(pool, size=len(idx), replace=True)]
    out = pd.DataFrame(recs, columns=REC_COLS)
    out.insert(0, "risk", risk)
    out.insert(0, "age", age)
    out.insert(0, "patient_num", np.arange(1, n + 1))
    return out


def describe(df):
    sp = stats.spearmanr(df.age, df.risk)[0]
    nrec = df[REC_COLS].sum(1)
    return dict(n=len(df), age_mean=df.age.mean(), age_sd=df.age.std(), risk_median=df.risk.median(),
                risk_p1=np.percentile(df.risk, 1), risk_p99=np.percentile(df.risk, 99), spearman_age_risk=sp,
                share_no_rec=(nrec == 0).mean(), mean_n_recs=nrec.mean(),
                **{f"prev_{c}": df[c].mean() for c in REC_COLS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.path.join(ROOT, "synthetic_data (7).xlsx"))
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = pd.read_excel(a.ref) if a.ref.endswith(".xlsx") else pd.read_csv(a.ref)
    df = generate(ref, a.rho, a.seed, a.n)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(a.out, {k: round(v, 3) for k, v in describe(df).items() if not k.startswith("prev_")})


if __name__ == "__main__":
    main()
