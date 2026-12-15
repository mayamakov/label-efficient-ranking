"""
Label patient pairs with Claude models through the Claude Code command-line interface.
The prompt and the patient serialization are those of a companion study on the same cohort (Supplementary
Material 1, Section S9).

Passes per model (each a list of oriented pairs [p1, p2]):
  train     : 1,500-pair training pool (nested budgets 100/400/1000/1500 = first N), given orientation
  test_r1-3 : 200 shared test pairs, given orientation, three independent runs (repeatability)
  test_rev  : 200 shared test pairs, reversed orientation (order consistency)
Batches of 25 pairs per call. Inputs: data/claude_labels/{cohort.json, pairs.json}. Output: <out>/<model>/<pass>.jsonl,
one line per call; existing batches are skipped, so an interrupted run can be resumed. The answers used in the article
are in data/claude_labels/<model>/ (the default output directory, so re-running there only fills missing batches).

Requires the Claude Code CLI: set CLAUDE_CLI to its path or have `claude` on the PATH.
Usage: python llm_labelling/label_claude.py --models claude-haiku-5-5 claude-sonnet-5-5 claude-opus-5-5
           [--passes ...] [--limit-calls N] [--out DIR]
"""
import os, sys, json, re, time, argparse, subprocess, shutil, tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "claude_labels")
BATCH = 25
CLI = None
WORKDIR = None          # empty working directory for the CLI, so that it sees no project files


def find_cli():
    cli = os.environ.get("CLAUDE_CLI") or shutil.which("claude")
    if not cli:
        sys.exit("Claude Code CLI not found: set CLAUDE_CLI to its path or put `claude` on the PATH.")
    return cli

REC_TEXTS = {
    'rec1':  'Basic lab panel (LDL/HDL/A1C)',
    'rec2':  'Advanced lab panel (ApoB/Lpa)',
    'rec3':  'Pathophysiology investigation (genetic/secondary causes)',
    'rec4':  'Routine LDL monitoring',
    'rec5':  'Diagnostic imaging (carotid Doppler)',
    'rec6':  'Advanced imaging (CTA / perfusion)',
    'rec8':  'BP / BMI measurement',
    'rec10': 'First-line treatment (low-dose statin)',
    'rec11': 'Advanced treatment (medium/high statin or PCSK9)',
    'rec12': 'Treatment upgrade (dose increase or new drug)',
    'rec13': 'Treatment replacement (due to contraindication)',
    'rec16': 'Specialist consultation (Lipidologist)',
    'rec17': 'Other consultation (Hepatology / Cardiology)',
    'rec18': 'Nutritional consultation (Dietitian)',
    'rec19': 'Lifestyle improvement (exercise / diet)',
    'rec21': 'Curate medical record',
}
ACTIVE_RECS = list(REC_TEXTS.keys())

SYSTEM_PROMPT = """You are a physician asked to prioritize patients for proactive care plan reviews.
You will be shown pairs of patients. For each pair, decide which patient deserves earlier
prioritization based on their age, 10-year cardiovascular risk, and current care plan
recommendations.

For each pair return:
  - d: "p1" if Patient 1 deserves earlier prioritization, "p2" otherwise
  - c: confidence on a 1-5 scale, where:
       5 = very confident, 4 = confident, 3 = moderate,
       2 = slight preference, 1 = essentially a tie

Be consistent and clinically reasonable across all pairs.
Output ONLY a JSON object with the form:
  {"items": [{"id": "pair_0", "d": "p1", "c": 4}, {"id": "pair_1", "d": "p2", "c": 3}, ...]}
Do not include any other text.
"""


def patient_to_text(p):
    age, risk = int(p['age']), float(p['risk'])
    recs = [REC_TEXTS[r] for r in ACTIVE_RECS if r in p and p[r] >= 0.5]
    parts = [f"age {age}", f"10-year CV risk {risk:.0f}%"]
    parts.append(f"Care plan: {'; '.join(recs)}" if recs else "Care plan: none")
    return ' | '.join(parts)


def build_user_prompt(batch, P, start_idx=0):
    lines = ["Decide for each pair which patient deserves earlier prioritization.",
             "Return strict JSON: {\"items\": [{\"id\":..., \"d\":\"p1\"|\"p2\", \"c\":1-5}, ...]}", ""]
    for i, (a, b) in enumerate(batch):
        lines += [f"--- pair_{start_idx + i} ---", f"Patient 1: {patient_to_text(P[a])}",
                  f"Patient 2: {patient_to_text(P[b])}", ""]
    return '\n'.join(lines)


def clean_env():
    return {k: v for k, v in os.environ.items() if not (k.startswith("CLAUDE") or k.startswith("ANTHROPIC"))}


def call(model, user_prompt):
    r = subprocess.run([CLI, "-p", "--model", model, "--system-prompt", SYSTEM_PROMPT, "--tools", "",
                        "--output-format", "json"], input=user_prompt.encode("utf-8"), capture_output=True,
                       cwd=WORKDIR, env=clean_env(), timeout=600)
    out = json.loads(r.stdout.decode("utf-8", "replace"))
    if out.get("is_error"):
        raise RuntimeError(str(out.get("result"))[:200])
    return out.get("result", ""), out.get("modelUsage", {})


def parse(text, n):
    m = re.search(r"\{.*\}", text, re.S)
    items = json.loads(m.group(0))["items"]
    res = {}
    for it in items:
        k = int(str(it["id"]).split("_")[-1])
        if 0 <= k < n and it["d"] in ("p1", "p2"):
            res[k] = (it["d"], int(it["c"]))
    return res


def run_pass(model, name, pairs, P, out_dir, limit=None):
    """returns the batch offsets that failed after all attempts"""
    os.makedirs(os.path.join(out_dir, model), exist_ok=True)
    path = os.path.join(out_dir, model, f"{name}.jsonl")
    failed = []
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["batch"] for l in open(path, encoding="utf-8")}
    n_calls = 0
    for bi in range(0, len(pairs), BATCH):
        if bi in done:
            continue
        if limit is not None and n_calls >= limit:
            break
        batch = pairs[bi:bi + BATCH]
        ok = False
        for attempt in range(4):
            try:
                text, usage = call(model, build_user_prompt(batch, P))
                res = parse(text, len(batch))
                rec = dict(batch=bi, pairs=batch, labels={str(k): v for k, v in res.items()},
                           n_missing=len(batch) - len(res), attempt=attempt,
                           models=list(usage.keys()), t=time.time())
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                ok = True
                break
            except Exception as e:
                print(f"[{model}/{name} b{bi}] attempt {attempt}: {e!r}"[:300], flush=True)
                time.sleep(20 * (attempt + 1))
        if not ok:
            failed.append(bi)
        n_calls += 1
    print(f"[{model}/{name}] {n_calls} calls this run, {len(failed)} failed batches", flush=True)
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--passes", nargs="+", default=["train", "test_r1", "test_r2", "test_r3", "test_rev"])
    ap.add_argument("--limit-calls", type=int, default=None)
    ap.add_argument("--out", default=DATA, help="output directory (default: data/claude_labels)")
    a = ap.parse_args()
    global CLI, WORKDIR
    CLI, WORKDIR = find_cli(), tempfile.mkdtemp(prefix="label_claude_")
    P = {int(r["patient_num"]): r for r in json.load(open(os.path.join(DATA, "cohort.json")))}
    pr = json.load(open(os.path.join(DATA, "pairs.json")))
    test = [tuple(p) for p in pr["test_shared_200"]]
    passes = {"train": [tuple(p) for p in pr["train_pool_random_split42"]],
              "test_r1": test, "test_r2": test, "test_r3": test, "test_rev": [(b, a) for a, b in test]}
    # one worker per model so a model's passes run sequentially; models in parallel
    def per_model(m):
        return {n: run_pass(m, n, passes[n], P, a.out, a.limit_calls) for n in a.passes}
    with ThreadPoolExecutor(len(a.models)) as ex:
        res = dict(zip(a.models, ex.map(per_model, a.models)))
    failed = {(m, n): f for m, r in res.items() for n, f in r.items() if f}
    if failed:
        sys.exit(f"batches without a valid answer after 4 attempts (re-run to retry): {failed}")


if __name__ == "__main__":
    main()
