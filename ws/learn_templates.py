"""Learn the chart's operator templates from data instead of writing regexes (round five).

For a development question that was refused because its last clause could not be read, every way of
splitting that clause into   PREFIX X SEP Y SUFFIX   (or PREFIX X SUFFIX) is tried, where X and Y are
spans that resolve to numbers in that question's own workspace (chart.resolve: literals, references,
the blackboard, the grammar). Each known operation is applied; a template is kept only if its result is
the question's expected answer (the answer key is the verifier, as in expert iteration / STaR).

A template is stored as bags of normalised words (ws/board.py words_of: stems, synonyms, filler
dropped) for PREFIX, SEP and SUFFIX, so it matches other wordings with the same content words:
"what do you get if you add X and Y" and "if you add X to Y what do you get" share nothing literal
but the learned bag {add} / {to|and}. ws/chart.py reads ws/templates_learned.json.

    python3 ws/learn_templates.py SPLITS [--loo]

--loo: leave-one-out check: for each question that yields templates, are they also learned from the
other questions (so a new question of that shape would have been read)?
"""
import json, math, os, re, sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("PYTHONHASHSEED", "0")

BIN_OPS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "rsub": lambda a, b: b - a, "mul": lambda a, b: a * b,
           "div": lambda a, b: a / b if b else None, "rdiv": lambda a, b: b / a if a else None,
           "pow": lambda a, b: a ** b if abs(b) < 12 and abs(a) < 1000 else None,
           "gcd": lambda a, b: math.gcd(int(a), int(b)) if float(a).is_integer() and float(b).is_integer() else None,
           "lcm": lambda a, b: (abs(int(a) * int(b)) // math.gcd(int(a), int(b)) if a and b else None)
           if float(a).is_integer() and float(b).is_integer() else None,
           "mod": lambda a, b: a % b if b and float(a).is_integer() and float(b).is_integer() else None,
           "max": max, "min": min, "absdiff": lambda a, b: abs(a - b)}
UN_OPS = {"double": lambda a: 2 * a, "half": lambda a: a / 2, "square": lambda a: a * a, "cube": lambda a: a ** 3,
          "neg": lambda a: -a, "inc": lambda a: a + 1, "dec": lambda a: a - 1,
          "digitsum": lambda a: sum(int(c) for c in str(abs(int(a)))) if float(a).is_integer() else None}


def _num(v):
    from flow import is_num
    from pipeline import as_num
    return as_num(v) if is_num(v) else None


def candidates(ws, clause):
    """(kind, prefix words, sep words, suffix words, op, value) for every split of the clause that types."""
    from ws import chart
    from ws.board import words_of
    toks = chart.clean(clause).lower().split()
    n = len(toks)
    out = []
    spans = {}

    def val(i, j):
        if (i, j) not in spans:
            spans[(i, j)] = _num(chart.resolve(ws, " ".join(toks[i:j]), "number")) if j - i <= 9 else None
        return spans[(i, j)]
    for i in range(n):
        for j in range(i + 1, n + 1):
            a = val(i, j)
            if a is None:
                continue
            pre, suf = frozenset(words_of(" ".join(toks[:i]))), frozenset(words_of(" ".join(toks[j:])))
            for name, f in UN_OPS.items():
                try:
                    v = f(a)
                except Exception:
                    v = None
                if v is not None:
                    out.append(("un", pre, frozenset(), suf, name, v))
            for k in range(j + 1, n):
                for l in range(k + 1, n + 1):
                    b = val(k, l)
                    if b is None:
                        continue
                    sep = frozenset(words_of(" ".join(toks[j:k])))
                    suf2 = frozenset(words_of(" ".join(toks[l:])))
                    for name, f in BIN_OPS.items():
                        try:
                            v = f(a, b)
                        except Exception:
                            v = None
                        if v is not None:
                            out.append(("bin", pre, sep, suf2, name, v))
    return out


def learn(splits):
    from ws import cases
    from ws.plan import answer
    from ws.eval import grade
    found = {}
    alt = []
    for sp in splits.split(","):
        for c in cases.split(sp):
            text, w = answer(c.text, c.image, c.audio, c.pre)
            g = grade(c, text)
            if w is not None and w.alt_log:        # competing readings (WS_PROBE_ALT=1), for the byte-LM question
                alt += [(c.id, g) + a for a in w.alt_log]
            if g != "refuse" or w is None:
                continue
            fails = [t for t in w.trace if t[0] == "fail" and str(t[1]).startswith("unresolved: ")]
            if not fails:
                continue
            clause = fails[-1][1][len("unresolved: "):]
            exp = [_num(e) for e in c.expect]
            exp = [e for e in exp if e is not None]
            if not exp:
                continue
            # only if the failing clause is the request's last instruction (its value is the answer)
            from ws.plan import clauses
            cls = [x for x in clauses(w.rest) if x.strip()]
            if not cls or cls[-1].strip().rstrip("?.!") != clause.strip().rstrip("?.!"):
                continue
            hits = [cd for cd in candidates(w, clause) if any(abs(cd[5] - e) < 1e-9 for e in exp)]
            # a template must not be explained by two different operations (ambiguous evidence)
            keys = {}
            for kind, pre, sep, suf, op, v in hits:
                keys.setdefault((kind, pre, sep, suf), set()).add(op)
            for key, ops in keys.items():
                if len(ops) == 1 and (key[1] or key[2] or key[3]):
                    found.setdefault((key, next(iter(ops))), set()).add(c.id)
            print(c.id, clause[:70], "->", len(hits), "hits", flush=True)
    (HERE / "results" / "competing-readings.json").write_text(json.dumps(alt, indent=0))
    print("competing readings:", len(alt), "in", len({a[0] for a in alt}), "questions;",
          sum(a[1] != "pass" for a in alt), "in questions not answered right", flush=True)
    return found


def save(found, path=HERE / "templates_learned.json"):
    rows = [{"kind": k[0], "prefix": sorted(k[1]), "sep": sorted(k[2]), "suffix": sorted(k[3]), "op": op, "from": sorted(ids)}
            for (k, op), ids in found.items()]
    rows.sort(key=lambda r: (-len(r["from"]), r["op"]))
    Path(path).write_text(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    found = learn(sys.argv[1])
    rows = save(found)
    print(len(rows), "templates;", sum(len(r["from"]) > 1 for r in rows), "supported by 2+ questions")
    if "--loo" in sys.argv:
        ids = {i for r in rows for i in r["from"]}
        ok = sum(any(i in r["from"] and len(r["from"]) > 1 for r in rows) for i in ids)
        print(f"leave-one-out: {ok}/{len(ids)} questions have a template also learned from another question")
