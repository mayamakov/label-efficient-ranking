"""
Calibration of the LLM raters' confidence (Supplementary Material 1, Section S9): for each rater and each confidence level
given in the first pass over the 200 held-out pairs, the share of those answers that were repeated in the second and
third passes (repeatability) and that were unchanged when the two patients were presented in reversed order.
A meaningful confidence scale should show higher agreement at higher confidence.
Input: data/claude_labels/<model>/{train,test_r1,test_r2,test_r3,test_rev}.jsonl
Output: reports/claude_labels_calibration.csv
Usage: python claude_calibration.py
"""
import csv, json, os
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(ROOT, "data", "claude_labels")
RATERS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]


def answers(rater, name):
    """-> {frozenset(pair): (winner, confidence)}"""
    out = {}
    for line in open(os.path.join(BASE, rater, f"{name}.jsonl"), encoding="utf-8"):
        rec = json.loads(line)
        for i, (a, b) in enumerate(rec["pairs"]):
            lab = rec["labels"].get(str(i))
            if lab is not None:
                d, c = lab
                out[frozenset((a, b))] = (a if d == "p1" else b, int(c))
    return out


rows = []
for rater in RATERS:
    r1, r2, r3, rev = (answers(rater, n) for n in ("test_r1", "test_r2", "test_r3", "test_rev"))
    tr = answers(rater, "train")
    stats = defaultdict(lambda: [0, 0, 0])          # confidence -> [n, repeated in r2 and r3, unchanged reversed]
    for k, (w, c) in r1.items():
        s = stats[c]
        s[0] += 1
        s[1] += int(r2.get(k, (None,))[0] == w and r3.get(k, (None,))[0] == w)
        s[2] += int(rev.get(k, (None,))[0] == w)
    share_train = defaultdict(int)
    for _, c in tr.values():
        share_train[c] += 1
    for c in sorted(set(stats) | set(share_train)):
        n, rep, rv = stats.get(c, [0, 0, 0])
        rows.append(dict(rater=rater, confidence=c, n_heldout=n,
                         repeated_in_both_passes=round(rep / n, 4) if n else "",
                         unchanged_when_reversed=round(rv / n, 4) if n else "",
                         share_of_training_answers=round(share_train[c] / len(tr), 4)))

out = os.path.join(ROOT, "reports", "claude_labels_calibration.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
