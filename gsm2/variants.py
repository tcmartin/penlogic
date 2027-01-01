"""Variants of real GSM8K training problems, with answers recomputed from the worked solution.

For each dev-train problem (only dev-train[0:5000]; the tune items and dev-check are never
used) the worked solution becomes a program over the numbers of the text. We keep a problem
only when that program reproduces every step of the original solution and each text number
it uses is unambiguous. Then we draw new values for those numbers, put them into the text,
rerun the program, and keep the variant only if every step is still positive and a whole
number of cents and the answer is a non-negative integer. Names can be swapped too.
Numbers the solution does not use are left alone, so no answer depends on a guess.

usage: variants.py OUT.jsonl PER_PROBLEM SEED [START END]
Each output row has question, answer, steps (all intermediate values), orig (source id),
nsteps and the family key (the source id), so whole source problems can be held out.
"""
import ast
import json
import random
import re
import sys
from fractions import Fraction as F

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from data import load
from gold import parse_steps
from quant import extract

NAMES = ["Ava", "Ben", "Carla", "Dev", "Elena", "Farid", "Grace", "Hugo", "Iris", "Jamal", "Kira", "Liam", "Maya",
         "Noah", "Olga", "Pedro", "Quinn", "Rosa", "Sam", "Tara", "Umar", "Vera", "Wes", "Zoe", "Nadia", "Omar",
         "Priya", "Ruben", "Sofia", "Theo"]


class Skip(Exception):
    pass


def program(question, solution):
    prob = extract(question)
    steps = parse_steps(solution)
    if not steps:
        raise Skip("no steps")
    Q = prob["quants"]
    qv = [q["val"] for q in Q]
    if len(set(qv)) != len(qv):
        raise Skip("repeated values")
    results = []

    def leaf(v):
        for j in range(len(results) - 1, -1, -1):
            if results[j] == v:
                return ("R", j)
        for i, x in enumerate(qv):
            if x == v:
                return ("Q", i, 1)
            if Q[i]["pct"] and x / 100 == v:
                return ("Q", i, F(1, 100))
        return ("C", v)

    def conv(n):
        if isinstance(n, ast.Constant):
            return leaf(F(str(n.value)))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return ("neg", conv(n.operand))
        if isinstance(n, ast.BinOp):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(type(n.op))
            if op is None:
                raise Skip("operator")
            return (op, conv(n.left), conv(n.right))
        raise Skip("node")

    prog = []
    for tree, r in steps:
        prog.append(conv(tree))
        results.append(r)
    return prob, prog, [r for _, r in steps]


def run(prog, vals):
    res = []

    def ev(t):
        k = t[0]
        if k == "Q":
            return vals[t[1]] * t[2]
        if k == "R":
            return res[t[1]]
        if k == "C":
            return t[1]
        if k == "neg":
            return -ev(t[1])
        a, b = ev(t[1]), ev(t[2])
        if k == "+":
            return a + b
        if k == "-":
            return a - b
        if k == "*":
            return a * b
        if b == 0:
            raise ZeroDivisionError
        return a / b
    for t in prog:
        res.append(ev(t))
    return res


def used_q(prog):
    out = set()

    def walk(t):
        if t[0] == "Q":
            out.add(t[1])
        elif t[0] in ("R", "C"):
            pass
        elif t[0] == "neg":
            walk(t[1])
        else:
            walk(t[1]); walk(t[2])
    for t in prog:
        walk(t)
    return out


OK_CONST = {F(x) for x in (15, 16, 20, 24, 25, 30, 32, 36, 48, 50, 52, 60, 100, 360, 365, 1000, 3600, 5280)}


def consts(prog):
    out = []

    def walk(t):
        if t[0] == "C":
            out.append(t[1])
        elif t[0] in ("Q", "R"):
            pass
        elif t[0] == "neg":
            walk(t[1])
        else:
            walk(t[1]); walk(t[2])
    for t in prog:
        walk(t)
    return out


def new_value(r, q):
    v = q["val"]
    if q["pct"]:
        choices = [x for x in (5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80) if x != v]
        return F(r.choice(choices))
    if v.denominator != 1:
        # money with cents: keep two decimals
        cents = int(v * 100)
        nv = max(1, int(cents * r.uniform(0.5, 2.0)))
        nv = nv - nv % 5 if nv > 20 else nv
        return F(nv, 100)
    v = int(v)
    if v <= 12:
        lo, hi = max(2, v - 3), v + 4
        nv = r.randint(lo, hi)
    else:
        nv = int(v * r.uniform(0.5, 1.8))
        if v % 10 == 0:
            nv = max(10, nv - nv % 10)
        elif v % 5 == 0:
            nv = max(5, nv - nv % 5)
    return F(max(1, nv))


def fmt(q, tok, nv):
    pre = "$" if tok.startswith("$") else ""
    suf = "%" if tok.endswith("%") else ""
    if nv.denominator == 1:
        s = str(int(nv))
    else:
        s = "%.2f" % float(nv)
    return pre + s + suf


def render(question, prob, newvals):
    """Replace the chosen digit tokens in the original text, left to right."""
    toks = prob["toks"]
    out = question
    # locate each number token in the original string in order
    spans = []
    pos = 0
    for i, t in enumerate(toks):
        raw = t
        j = out.find(raw, pos) if raw else -1
        if j < 0:
            # commas in numbers were removed by the tokenizer; search the comma form
            k = re.compile(r"\$?" + r",?".join(re.escape(c) for c in raw.lstrip("$")) + r"%?")
            m = k.search(out, pos)
            if not m:
                spans.append(None)
                continue
            j, raw = m.start(), m.group(0)
        spans.append((j, j + len(raw), raw))
        pos = j + len(raw)
    pieces = []
    last = 0
    for qi, nv in sorted(newvals.items(), key=lambda kv: prob["quants"][kv[0]]["pos"][0]):
        ti = prob["quants"][qi]["pos"][0]
        sp = spans[ti]
        if sp is None:
            raise Skip("span")
        a, b, raw = sp
        pieces.append(out[last:a])
        pieces.append(fmt(prob["quants"][qi], raw, nv))
        last = b
    pieces.append(out[last:])
    return "".join(pieces)


def swap_names(r, text):
    names = [n for n in re.findall(r"\b[A-Z][a-z]{2,}\b", text)]
    common = {"The", "How", "What", "If", "She", "He", "They", "Each", "Every", "There", "This", "That", "On",
              "In", "At", "After", "Before", "When", "Then", "Her", "His", "Their", "It", "For", "A", "An", "Mr",
              "Mrs", "Ms", "Dr", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten",
              "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February",
              "March", "April", "May", "June", "July", "August", "September", "October", "November", "December",
              "But", "And", "So", "Also", "Since", "While", "During", "Last", "Next", "Today", "Yesterday",
              "Tomorrow", "Calculate", "Find", "Determine", "All", "Some", "Both", "Half", "Twice", "With", "Of"}
    # a name is a capitalised word that appears at least once not at the start of a sentence
    cands = []
    for n in dict.fromkeys(names):
        if n in common:
            continue
        if re.search(r"[a-z,] " + n + r"\b", text) or re.search(r"\b" + n + r"'s\b", text):
            cands.append(n)
    pool = [x for x in NAMES if x not in cands]
    r.shuffle(pool)
    for n, m in zip(cands, pool):
        text = re.sub(r"\b%s\b" % n, m, text)
    return text


def make(item, r, k):
    prob, prog, res = program(item["question"], item["solution"])
    vals0 = [q["val"] for q in prob["quants"]]
    got = run(prog, vals0)
    if got != res or got[-1] != F(item["answer"]):
        raise Skip("program does not reproduce the solution")
    for c in consts(prog):
        if not (c in OK_CONST or (c.denominator == 1 and 0 < c <= 12) or (c < 1 and c.denominator <= 12) or c.denominator in (10, 100) and c < 1):
            raise Skip("constant from the original numbers")
    uq = sorted(i for i in used_q(prog) if prob["quants"][i]["kind"] in ("num", "money") and not prob["quants"][i].get("dozen"))
    if not uq:
        raise Skip("no numbers to vary")
    out = []
    tries = 0
    while len(out) < k and tries < 40 * k:
        tries += 1
        nv = {i: new_value(r, prob["quants"][i]) for i in uq}
        vals = list(vals0)
        for i, v in nv.items():
            vals[i] = v
        try:
            steps = run(prog, vals)
        except ZeroDivisionError:
            continue
        if any(s <= 0 or (s * 100).denominator != 1 for s in steps[:-1]) or steps[-1] < 0 or steps[-1].denominator != 1:
            continue
        if steps[-1] > 10 ** 7:
            continue
        text = render(item["question"], prob, nv)
        if r.random() < 0.5:
            text = swap_names(r, text)
        key = text
        if any(o["question"] == key for o in out) or key == item["question"]:
            continue
        out.append({"question": text, "answer": str(int(steps[-1])), "steps": [str(s) for s in steps],
                    "orig": item["id"], "family": item["id"], "nsteps": len(prog)})
    return out


if __name__ == "__main__":
    outp, k, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    a, b = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 5000)
    r = random.Random(seed)
    import collections
    why = collections.Counter()
    n = 0
    with open(outp, "w") as f:
        for item in load("train")[a:b]:
            try:
                vs = make(item, r, k)
            except Skip as e:
                why[str(e)] += 1
                continue
            except Exception as e:
                why["error " + type(e).__name__] += 1
                continue
            why["ok"] += 1
            for v in vs:
                f.write(json.dumps(v) + "\n")
                n += 1
    print("wrote", n, "variants;", dict(why))
