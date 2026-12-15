"""
Model configurations and active-learning rules selected on validation data, separately for each train/test split.
For every split, hyperparameters (tune_select.py) and the AL rule (al_select.py) were chosen on validation patients
inside that split's own training half, so the test half of a split is never used for selection.

  reports/tuned_configs_split{42,1,2}.json   {model: {priors: {budget: config}}}
  reports/al_selected_split{42,1,2}.json     {model: strategy}
The additional cohorts use the selections of split 42 of the original cohort (their patients are different).
"""
import json
import os
from functools import lru_cache

ROOT = os.path.dirname(os.path.abspath(__file__))


def configs_path(split):
    return os.path.join(ROOT, "reports", f"tuned_configs_split{split}.json")


@lru_cache(maxsize=None)
def al_rules(split):
    return json.load(open(os.path.join(ROOT, "reports", f"al_selected_split{split}.json")))


def selected_mask(df, tag=""):
    """Boolean mask of the rows of an AL results table that belong to the rule selected for their split and model
    (tag: suffix of a variant, e.g. '_caps4x12')."""
    return df.apply(lambda r: r["strategy"] == al_rules(int(r["split_seed"])).get(r["model"], "") + tag, axis=1)


@lru_cache(maxsize=None)
def topk_rules(split):
    """Secondary analysis: for each model, the Top-of-List variant (pure or 70/30) with the best validation criterion
    in that split (same criterion as al_select.py: mean over budgets 400 and 800 within each simulator family x noise
    condition, then equally over conditions)."""
    import csv
    from collections import defaultdict
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "reports", f"al_validation_summary_split{split}.csv")))
            if r["budget"] in ("400", "800") and r["strategy"].startswith("al_topk")]
    cond = defaultdict(list)
    for r in rows:
        cond[(r["model"], r["strategy"], r["family"], r["noise"])].append(float(r["crit"]))
    crit = defaultdict(list)
    for (m, s, _, _), v in cond.items():
        crit[(m, s)].append(sum(v) / len(v))
    best = {}
    for (m, s), v in crit.items():
        c = sum(v) / len(v)
        if m not in best or c > best[m][1]:
            best[m] = (s, c)
    return {m: s for m, (s, _) in best.items()}


def topk_mask(df):
    """Rows of an AL results table that belong to the best Top-of-List variant of their split and model."""
    return df.apply(lambda r: r["strategy"] == topk_rules(int(r["split_seed"])).get(r["model"], ""), axis=1)
