"""
Agreement between the three Claude raters (Results 3.4; Supplementary Material 1, Section S9): share of pairs on which two
raters prefer the same patient, on the 200 held-out pairs (first pass, test_r1) and on the 1,500 training pairs.
Pairs without a valid answer from either rater are skipped (there were none).
Input: data/claude_labels/<model>/{train,test_r1}.jsonl (written by llm_labelling/label_claude.py)
Output: reports/claude_labels_agreement.csv
Usage: python claude_agreement.py
"""
import itertools, os
import pandas as pd
from claude_labels_eval import read_pass, winners

RATERS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
ROOT = os.path.dirname(os.path.abspath(__file__))


rows = []
for name in ("test_r1", "train"):
    W = {r: winners(read_pass(r, name)) for r in RATERS}
    for a, b in itertools.combinations(RATERS, 2):
        common = [k for k in W[a] if k in W[b]]
        agree = sum(W[a][k] == W[b][k] for k in common)
        rows.append(dict(pass_=name, rater_a=a, rater_b=b, n_pairs=len(common), agreement=round(agree / len(common), 4)))
out = pd.DataFrame(rows).rename(columns={"pass_": "pairs"})
out.to_csv(os.path.join(ROOT, "reports", "claude_labels_agreement.csv"), index=False)
print(out.to_string(index=False))
