"""New self-training tasks by mutating verified programs.

Each verified program (a learned document: description + code) gives new tasks:
  swap      an operation and the words that name it change together (max/min + maximum/minimum,
            upper/lower, even/odd, first/last, ascending/descending, any/all, greater/less, ...);
  const     a number that appears in both the description and the code changes in both;
  compose   two one-argument programs chained, g then f, when g's output fits f's input; the
            description joins the two ("... , then ...").
Tests come from running the new program (synth_tasks.make_task: one visible example, 40 hidden
input/output pairs). A task is kept only if its description "retrieves" its operations: under
the word->operation prior, the operations the program uses must rank high among all operations
(AUC >= 0.75 and at least one used operation in the top 15). That round-trip check drops tasks
whose words no longer say what the code does.

usage: python3.12 mutate.py DOCS.jsonl OUT.jsonl --n 60 --seed 0
"""
import ast
import json
import math
import random
import re
import sys

import prior
import synth_tasks

PAIRS = [("maximum", "minimum", r"\bmax\(", "min("), ("minimum", "maximum", r"\bmin\(", "max("),
         ("largest", "smallest", r"\bmax\(", "min("), ("smallest", "largest", r"\bmin\(", "max("),
         ("uppercase", "lowercase", r"\.upper\(\)", ".lower()"), ("lowercase", "uppercase", r"\.lower\(\)", ".upper()"),
         ("even", "odd", r"% 2\) == 0|% 2 == 0", "% 2 == 1"), ("odd", "even", r"% 2\) == 1|% 2 == 1|% 2 != 0", "% 2 == 0"),
         ("first", "last", r"\[0\]", "[-1]"), ("last", "first", r"\[-1\]", "[0]"),
         ("ascending", "descending", r"sorted\(([^()]*)\)", r"sorted(\1, reverse=True)"),
         ("all", "any", r"\ball\(", "any("), ("any", "all", r"\bany\(", "all("),
         ("sum", "product", r"\bsum\(", "math.prod("), ("greater", "smaller", r" > ", " < "),
         ("smaller", "greater", r" < ", " > "), ("vowels", "consonants", r"in 'aeiou'", "not in 'aeiou'")]


def main_fn(code):
    try:
        t = ast.parse(code)
    except SyntaxError:
        return None
    fns = [n for n in t.body if isinstance(n, ast.FunctionDef)]
    return fns[-1] if fns else None


def swaps(d, rng):
    out = []
    for w1, w2, pat, rep in PAIRS:
        if re.search(r"\b%s\b" % w1, d["text"], re.I) and re.search(pat, d["code"]):
            code = re.sub(pat, rep, d["code"])
            text = re.sub(r"\b%s\b" % w1, w2, d["text"], count=1, flags=re.I)
            if code != d["code"]:
                out.append(("swap", text, code))
    return out


def consts(d, rng):
    out = []
    nums = set(re.findall(r"(?<![\w.])(\d+)(?![\w.])", d["text"])) & set(re.findall(r"(?<![\w.])(\d+)(?![\w.])", d["code"]))
    for n in nums:
        if n in ("0", "1"):
            continue
        m = str(int(n) + rng.choice([1, 2, 3, 5]))
        out.append(("const", re.sub(rf"(?<![\w.]){n}(?![\w.])", m, d["text"]),
                    re.sub(rf"(?<![\w.]){n}(?![\w.])", m, d["code"])))
    return out


def strip_lead(t):
    t = re.sub(r"^\s*write a (python )?function (to|that) ", "", t.strip(), flags=re.I)
    return t.rstrip(". ")


def compose(a, b):
    """b after a: new function f(x) = B(A(x)), both one-argument."""
    fa, fb = main_fn(a["code"]), main_fn(b["code"])
    if not fa or not fb or len(fa.args.args) != 1 or len(fb.args.args) != 1:
        return None
    code = (a["code"] + "\n\n" + b["code"].replace(f"def {fb.name}(", f"def {fb.name}_2(", 1) +
            f"\n\ndef composed(x):\n    return {fb.name}_2({fa.name}(x))\n")
    if fb.name == fa.name:
        return None
    text = f"Write a function to {strip_lead(a['text'])}, and then {strip_lead(b['text'])} of the result."
    return ("compose", text, code)


_P = []


def roundtrip_ok(text, code):
    if not _P:
        _P.append(prior.Prior.load())
    P = _P[0]
    ps = P.probs(prior.words(text))
    used = prior.code_features(code)[0] & set(ps)
    if not used:
        return False
    sc = sorted(ps.items(), key=lambda kv: -kv[1])
    rank = {o: i for i, (o, _) in enumerate(sc)}
    pos = [ps[o] for o in used]
    neg = [v for o, v in ps.items() if o not in used]
    auc = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / max(1, len(pos) * len(neg))
    return auc >= 0.75 and min(rank[o] for o in used) < 15


def example_args(d):
    """A visible example input for the parent task, from the generated-task file or MBPP train."""
    return d.get("example_args")


def build(docs_path, out, n=60, seed=0, tasks_index=None):
    import rank_fit
    rng = random.Random(seed)
    T = rank_fit.task_index()
    docs = []
    for line in open(docs_path):
        d = json.loads(line)
        t = T.get(d["key"])
        if t is None or not t.examples:
            continue
        d["example_args"] = t.examples[0].args
        d["name"] = t.name
        docs.append(d)
    rng.shuffle(docs)
    made = []
    stats = {"tried": 0, "roundtrip_fail": 0, "no_tests": 0, "kept": 0}
    cands = []
    for d in docs:
        for m in swaps(d, rng) + consts(d, rng):
            cands.append((d, m))
    one = [d for d in docs if len(d["example_args"]) == 1]
    for _ in range(n):
        if len(one) >= 2:
            a, b = rng.sample(one, 2)
            c = compose(a, b)
            if c:
                cands.append((a, c))
    rng.shuffle(cands)
    with open(out, "w") as fh:
        for d, (kind, text, code) in cands:
            if stats["kept"] >= n:
                break
            stats["tried"] += 1
            if not roundtrip_ok(text, code):
                stats["roundtrip_fail"] += 1
                continue
            fname = "composed" if kind == "compose" else d["name"]
            r = synth_tasks.make_task(f"mut{seed}-{stats['kept']}-{kind}", f"mut-{kind}", text, code,
                                      d["example_args"], 1, rng, name=fname)
            if not r:
                stats["no_tests"] += 1
                continue
            fh.write(json.dumps(r) + "\n")
            stats["kept"] += 1
    print(json.dumps(stats))
    return stats


if __name__ == "__main__":
    a = sys.argv
    n = int(a[a.index("--n") + 1]) if "--n" in a else 60
    s = int(a[a.index("--seed") + 1]) if "--seed" in a else 0
    build(a[1], a[2], n, s)
