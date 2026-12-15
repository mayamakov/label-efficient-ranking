"""
Draw the flowcharts of the rule-based preference simulators (doctor_decision_tree_1..5) for Supplementary Material 1.

The structure of every flowchart is read from the code: the order of the rules, the branch taken for yes and for no,
and every outcome. The wording of each rule is taken from flow_labels.py, which gives a plain-language sentence for
every rule by its line number, so that a reader does not need the variable names of the code. The script stops if a
rule has no wording, if the confidence written in an outcome differs from the confidence in the code, or if the
simulator file differs from the one the wording was written for.

Per simulator k (PNG via Graphviz, in outdir):
  sim{k}_defs        the recommendation groups (taken from the sets in the code) and the derived terms
  sim{k}_main<i>     the decision tree, split into consecutive parts that fit a page
  sim{k}_case<j>     large rule blocks, drawn in their own panel and referenced from the tree
  sim{k}_<helper>    the final tie-break
A rule that the code applies once for each patient (the same rule with the two patients swapped) is drawn once.
Usage: python code2flow.py doctor_heuristics.py outdir
"""
import ast, re, sys, os, subprocess, textwrap, html, hashlib
import flow_labels as L

P1, P99 = 7.0, 32.0
MAX_INLINE = 7
MAX_W, MAX_H = 10.6, 14.0
FILL, EDGE, INK = "#ECECFF", "#9370DB", "#333333"
END_CASE = "No rule applies:" + chr(10) + "return to the decision tree"


def fits(dot_src):
    out = subprocess.run(["dot", "-Tplain"], input=dot_src, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    _, _, w, h = out.splitlines()[0].split()[:4]
    return float(w) <= MAX_W and float(h) <= MAX_H


class Consts(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in ("R_abs", "R_gap") and node.args \
                and isinstance(node.args[0], ast.Constant):
            t = float(node.args[0].value)
            v = P1 + (P99 - P1) / 10 * t if node.func.id == "R_abs" else (P99 - P1) / 10 * t
            return ast.copy_location(ast.Constant(round(v, 2)), node)
        return node


def pretty(src):
    """Normalized code text with patient indices written as {1}/{2}; used only to recognize mirrored rules."""
    s = src
    s = s.replace("'Patient 1'", "P1").replace("'Patient 2'", "P2")
    s = re.sub(r"\bf([12])\[\s*'(\w+)'\s*\]", r"\2{\1}", s)
    s = re.sub(r"\bp([12])_(\w+)", r"\2{\1}", s)
    s = re.sub(r"(?<!')\b([a-z]{1,4})([12])\b", r"\1{\2}", s)
    s = re.sub(r"\b([pf])([12])\b", lambda m: "P" + m.group(2), s)
    return s


def mirror(s):
    return s.replace("{1}", "{§}").replace("{2}", "{1}").replace("{§}", "{2}") \
            .replace("P1", "P§").replace("P2", "P1").replace("P§", "P2")


def is_pair(a, b):
    return (b is not None and isinstance(a, ast.If) and isinstance(b, ast.If) and not a.orelse and not b.orelse
            and pretty(ast.unparse(b)) == mirror(pretty(ast.unparse(a))))


KEEP = re.compile(r"\(confidence \d\)|part \d of \d|\(\d+\)")


def wrap(s, w=30, balance=False):
    """Wrap at w characters; '(confidence n)', 'part i of n' and a code such as '(11)' are never split.
    With balance, the lines are made about equally long (used for panel titles)."""
    s = KEEP.sub(lambda m: m.group(0).replace(" ", chr(0)), s)
    lines = textwrap.wrap(s, w, break_long_words=False) or [s]
    head, sep, tail = s.partition(": ")
    if balance and len(lines) == 2 and sep and len(head) < w and len(tail) <= w:
        lines = [head + ":", tail]          # a two-line title breaks after the colon
    elif balance:
        n = len(lines)
        while w > 10 and len(textwrap.wrap(s, w - 1, break_long_words=False)) == n:
            w -= 1
        lines = textwrap.wrap(s, w, break_long_words=False)
    return chr(10).join(lines).replace(chr(0), " ")


def to_html(s):
    return html.escape(s, quote=False).replace("\n", "<BR/>")


def confidences(node):
    """Confidence values that a return expression can produce (integers 1-5 in the code of the return)."""
    return {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, int)
            and not isinstance(n.value, bool) and 1 <= n.value <= 5}


class Flow:
    def __init__(self, k, dh, case_labels=None, conf_vars=None):
        self.k, self.lab, self.dh = k, L.LABELS[k], dh
        self.case_labels = case_labels or {}
        self.nodes, self.edges, self.n = [], [], 0
        self.conf_vars = conf_vars or {}

    def text(self, key, node):
        if key not in self.lab:
            raise KeyError(f"simulator {self.k}: no wording for line {key}: {ast.unparse(node)[:90]}")
        return self.lab[key]

    def node(self, label, shape):
        self.n += 1
        nid = f"n{self.n}"
        self.nodes.append((nid, label, shape))
        return nid

    def edge(self, a, b, label=""):
        self.edges.append((a, b, label))

    def outcome(self, spec):
        if isinstance(spec, tuple):
            q, yes, no = spec
            d = self.node(wrap(q), "rule")
            self.edge(d, self.outcome(yes), "Yes"); self.edge(d, self.outcome(no), "No")
            return d
        return self.node(wrap(spec, 26), "outcome")

    def ret_node(self, st):
        v = st.value
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in self.dh:
            return self.node("Final tie-break\n(separate panel)", "link")
        if isinstance(v, ast.Name) and v.id == "TIE":
            return self.node("Tie\n(no preference)", "outcome")
        spec = self.text(f"{st.lineno}r", st)
        said = {int(x) for x in re.findall(r"\(confidence (\d)\)", str(spec))}
        code = confidences(v) | {c for n in ast.walk(v) if isinstance(n, ast.Name) for c in self.conf_vars.get(n.id, ())}
        if said != code:
            raise ValueError(f"simulator {self.k}, line {st.lineno}: wording has confidence {sorted(said)}, code has {sorted(code)}")
        return self.outcome(spec)

    def seq(self, stmts, nxt):
        entry, i = nxt, len(stmts) - 1
        while i >= 0:
            st, prev = stmts[i], (stmts[i - 1] if i > 0 else None)
            if prev is not None and is_pair(prev, st):
                entry = self.stmt(prev, entry); i -= 2; continue
            entry = self.stmt(st, entry); i -= 1
        return entry

    def stmt(self, st, nxt):
        if isinstance(st, ast.Return):
            return self.ret_node(st)
        if isinstance(st, ast.If):
            d = self.node(wrap(self.text(st.lineno, st.test)), "rule")
            if id(st) in self.case_labels:
                y = self.node(f"See {self.case_labels[id(st)]}", "link")
                if nxt is not None and not isinstance(st.body[-1], ast.Return):
                    self.edge(y, nxt, "No rule applies")
            else:
                y = self.seq(st.body, nxt)
            self.edge(d, y, "Yes")
            no = self.seq(st.orelse, nxt) if st.orelse else nxt
            if no is not None:
                self.edge(d, no, "No")
            return d
        if isinstance(st, (ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.Expr, ast.AugAssign)):
            return nxt       # intermediate quantities are described in words inside the rules
        raise ValueError(f"unhandled {type(st).__name__} at line {st.lineno}")

    def dot(self, title, entry, start_label=None):
        style = {"rule": f'shape=box, style="filled", fillcolor="{FILL}", color="{EDGE}", penwidth=1.2',
                 "outcome": f'shape=box, style="filled,rounded", fillcolor="{FILL}", color="{EDGE}", penwidth=2.2',
                 "link": f'shape=box, style="dashed,filled", fillcolor="#FFFFFF", color="{EDGE}", penwidth=1.2'}
        out = ['digraph G {',
               f'graph [rankdir=TB, ordering=out, nodesep=0.28, ranksep=0.42, fontname="Trebuchet MS", fontsize=15, labelloc=t, '
               f'fontcolor="{INK}", label=<<B>{to_html(wrap(title, 64, balance=True))}</B><BR/> >];',
               f'node [fontname="Trebuchet MS", fontsize=12, fontcolor="{INK}", margin="0.16,0.10"]; '
               f'edge [fontname="Trebuchet MS", fontsize=11, color="{INK}", fontcolor="{INK}", arrowsize=0.7];']
        if start_label:
            out.append(f'start [label=<{to_html(start_label)}>, {style["link"]}]; start -> {entry};')
        for nid, lab, shp in self.nodes:
            body = f"<B>{to_html(lab)}</B>" if shp == "outcome" and not lab.startswith("Tie") else to_html(lab)
            out.append(f'{nid} [label=<{body}>, {style[shp]}];')
        for a, b, l in self.edges:
            lab = (f'<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="2" BGCOLOR="#E8E8E8"><TR><TD>'
                   f'{to_html(l)}</TD></TR></TABLE>>')
            out.append(f'{a} -> {b} [label={lab}];' if l else f'{a} -> {b};')
        out.append("}")
        return "\n".join(out)


def set_members(fn):
    """Recommendation sets defined in the simulator function: name -> set of data columns."""
    sets = {}
    for st in ast.walk(fn):
        if isinstance(st, (ast.Assign, ast.AnnAssign)):
            tg = st.targets[0] if isinstance(st, ast.Assign) else st.target
            if isinstance(tg, ast.Name) and isinstance(st.value, ast.Set):
                sets[tg.id] = {e.value for e in st.value.elts}
    return sets


def expand(text, sets):
    def repl(m):
        cols = set().union(*(sets[n] for n in m.group(1).split("|")))
        act = sorted((L.RECS[c] for c in cols if c in L.RECS))
        return "; ".join(f"{name} ({code})" for code, name in act)
    return re.sub(r"\{([\w|]+)\}", repl, text)


def defs_dot(k, sets):
    rows = [(t, expand(d, sets)) for t, d in L.DEFS[k]] + L.COMMON
    cells = "".join(
        f'<TR><TD ALIGN="LEFT" VALIGN="TOP" BALIGN="LEFT" BGCOLOR="{FILL}"><B>{to_html(wrap(t, 26))}</B></TD>'
        f'<TD ALIGN="LEFT" VALIGN="TOP" BALIGN="LEFT">{to_html(wrap(d, 74))}</TD></TR>' for t, d in rows)
    title = f"Simulator {k} ({L.NAMES[k]}): terms used in the tree"
    note = "Numbers in parentheses after a recommendation are its code in Table S1."
    return ('digraph G { graph [labelloc=t, fontname="Trebuchet MS", fontsize=15, fontcolor="' + INK + '", label=<<B>'
            + to_html(title) + '</B><BR/><FONT POINT-SIZE="11">' + note + '</FONT><BR/> >]; '
            'node [shape=plaintext, fontname="Trebuchet MS", fontsize=12, fontcolor="' + INK + '"]; d [label=<<TABLE BORDER="1" '
            'COLOR="' + EDGE + '" CELLBORDER="1" CELLSPACING="0" CELLPADDING="6">' + cells + '</TABLE>>]; }')


def render(dot_src, path):
    with open(path + ".dot", "w", encoding="utf-8") as f:
        f.write(dot_src)
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", path + ".dot", "-o", path + ".png"], check=True)


def units(stmts):
    """Group top-level statements into rules: a mirrored pair of ifs counts as one unit."""
    out, i = [], 0
    while i < len(stmts):
        a = stmts[i]
        b = stmts[i + 1] if i + 1 < len(stmts) else None
        if is_pair(a, b):
            out.append([a, b]); i += 2
        else:
            out.append([a]); i += 1
    return out


def main(src_path, outdir):
    os.makedirs(outdir, exist_ok=True)
    raw = open(src_path, "rb").read().replace(b"\r\n", b"\n")
    if hashlib.sha1(raw).hexdigest() != L.SOURCE_SHA1:
        raise SystemExit("the simulator file differs from the one the wording in flow_labels.py was written for")
    tree = ast.parse(raw.decode("utf-8"))
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    manifest = {}
    for k in range(1, 6):
        fn = Consts().visit(fns[f"doctor_decision_tree_{k}"])
        head = f"Simulator {k} ({L.NAMES[k]})"
        body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(getattr(s, "value", None), ast.Constant))]
        dh = {s.name: s for s in body if isinstance(s, ast.FunctionDef) and s.name in ("final_tie", "final_tiebreak")}
        first_if = next(i for i, s in enumerate(body) if isinstance(s, ast.If))
        cascade = [s for s in body[first_if:] if not isinstance(s, ast.FunctionDef)]
        # large rule blocks get their own panel, lettered in order of appearance
        case_labels, cases = {}, []
        for s in [u[0] for u in units(cascade)]:
            if isinstance(s, ast.If) and sum(isinstance(x, (ast.If, ast.Return)) for x in ast.walk(ast.Module(s.body, []))) > MAX_INLINE:
                lab = f"panel {chr(ord('A') + len(cases))}"
                case_labels[id(s)] = lab; cases.append((lab, s))
        # confidences that the code first stores in a variable (e.g. conf = 5 if ... else 4)
        cv = {st.targets[0].id: confidences(st.value) for st in ast.walk(fn) if isinstance(st, ast.Assign)
              and isinstance(st.targets[0], ast.Name) and confidences(st.value)}
        names = []
        render(defs_dot(k, set_members(fn)), os.path.join(outdir, f"sim{k}_defs")); names.append("defs")
        def split(stmts, title, base, make_flow, end_label):
            """Draw a list of rules as consecutive parts, each at most MAX_W x MAX_H inches, so that it stays legible."""
            def part_dot(part, pi, n):
                fl = make_flow()
                last = pi + 1 == n
                nxt = (fl.node(end_label, "link") if end_label else None) if last else fl.node(f"Continue in part {pi + 2}", "link")
                entry = fl.seq([s for u in part for s in u], nxt)
                return fl.dot(title + (f", part {pi + 1} of {n}" if n > 1 else ""), entry,
                              None if pi == 0 else f"Continued from part {pi}")
            parts, cur = [], []
            for u in units(stmts):
                if cur and not fits(part_dot(cur + [u], 1, 3)):
                    parts.append(cur); cur = []
                cur.append(u)
            parts.append(cur)
            for pi, part in enumerate(parts):
                nm = base + (str(pi + 1) if len(parts) > 1 or base == "main" else "")
                render(part_dot(part, pi, len(parts)), os.path.join(outdir, f"sim{k}_{nm}")); names.append(nm)

        split(cascade, f"{head}: decision tree", "main", lambda: Flow(k, dh, case_labels, cv), None)
        for lab, s in cases:
            falls = not isinstance(s.body[-1], ast.Return)
            split(s.body, f"Simulator {k}, {lab}: {L.CASE_TITLES[s.lineno]}", f"case{lab[-1]}",
                  lambda: Flow(k, dh, None, cv), END_CASE if falls else None)
        for hname, h in dh.items():
            split([s for s in h.body if not isinstance(s, ast.Expr)], f"{head}: final tie-break", hname,
                  lambda: Flow(k, dh, None, cv), None)
        manifest[k] = names
        print(k, names)
    return manifest


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
