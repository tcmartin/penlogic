"""Golden gate for heuristic learning on the chat system.

    python3 -S golden.py            score the frozen suite against the stored baseline
    python3 -S golden.py --trace    also count which flow.py rules fired, and list rules that never fire
    python3 -S golden.py --accept   store the current results as the new baseline (only if the gate passes)

A change is kept only if:
  1. the total number of passing golden cases does not fall,
  2. no case that passed before now fails (no regressions),
  3. wrong answers do not increase (a refusal is better than a confident wrong answer),
  4. the run-time files (BUDGET) stay within 90,000 bytes together.
The sealed sets (mixed_sealed2.py and later ones) are never part of this suite; they are scored
rarely, once per milestone, to check that gains generalise.
"""
import importlib, json, os, re, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
BASELINE = HERE / "golden_baseline.json"
BUDGET = ["flow.py", "pipeline.py", "asks.py", "spot.py", "learned_spot.json", "learned_cues.json", "learned_block.json", "learned_ignore.json", "learned_lexicon.json", "learned_rules.json", "relations.z", "tables.z", "learned_words.json", "freeze6.xz"]   # every file the grammar reads at run time
TOTAL = 90_000          # bytes, all of BUDGET together (never raise it)
SUITES = ["mixed_cases", "mixed_dev2", "mixed_sealed"]


def refusal(text):
    return bool(re.search(r"can't (answer|tell)|cannot answer|I don't know", text or ""))


def score_mixed():
    import mixed_eval
    out = {}
    for name in SUITES:
        cases = importlib.import_module(name).CASES
        for i, (cat, turns, expect) in enumerate(cases):
            msgs, text = [], ""
            for t in turns:
                for m in mixed_eval.turns_to_messages([t]):
                    msgs.append(m)
                    if m["role"] == "user":
                        text = mixed_eval.penlogic(msgs)
                        msgs.append({"role": "assistant", "content": text})
            ok = any(all(x.lower() in text.lower() for x in (a if isinstance(a, list) else [a])) for a in expect)
            out[f"{name}:{i}"] = "pass" if ok else ("refuse" if refusal(text) else "wrong")
    return out


def score_conv():
    import conv_eval
    log = conv_eval.run(conv_eval.penlogic)
    out = {}
    for i, r in enumerate(log):
        out[f"conv:{i}"] = "pass" if r.get("ok") else ("refuse" if refusal(r.get("note") or "") else "wrong")
    return out


class Tracer:
    """Counts successful regex matches made from flow.py, by source line."""
    def __init__(self):
        self.hits = Counter()
        self.lines = {}

    def __enter__(self):
        import flow
        self.src = flow.__file__
        self.orig = (re.fullmatch, re.search, re.match)
        def wrap(f):
            def g(p, s, flags=0):
                m = f(p, s, flags)
                if m:
                    fr = sys._getframe(1)
                    if fr.f_code.co_filename == self.src:
                        self.hits[fr.f_lineno] += 1
                return m
            return g
        re.fullmatch, re.search, re.match = (wrap(f) for f in self.orig)
        return self

    def __exit__(self, *a):
        re.fullmatch, re.search, re.match = self.orig

    def report(self):
        src = Path(self.src).read_text().splitlines()
        rule_lines = [i + 1 for i, l in enumerate(src) if re.search(r"re\.(fullmatch|search|match)\(", l)]
        dead = [n for n in rule_lines if self.hits[n] == 0]
        print(f"\ntracer: {len(rule_lines)} pattern sites in flow.py, {len(rule_lines) - len(dead)} fired, {len(dead)} never fired")
        print("most used:", ", ".join(f"L{n}×{c}" for n, c in self.hits.most_common(12)))
        print("never fired:", " ".join(f"L{n}" for n in dead))
        (HERE / "golden_trace.json").write_text(json.dumps({"hits": {str(k): v for k, v in sorted(self.hits.items())}, "never": dead}, indent=0))


def main():
    os.environ.setdefault("PYTHONHASHSEED", "0")
    t0 = time.time()
    tr = Tracer() if "--trace" in sys.argv else None
    if tr:
        tr.__enter__()
    try:
        res = {**score_mixed(), **score_conv()}
    finally:
        if tr:
            tr.__exit__()
    c = Counter(res.values())
    sizes = {f: (HERE / f).stat().st_size if (HERE / f).exists() else 0 for f in BUDGET}
    print(f"golden: {c['pass']}/{len(res)} pass, {c['wrong']} wrong, {c['refuse']} refused  ({time.time() - t0:.0f}s)")
    print("sizes:", ", ".join(f"{f} {s}" for f, s in sizes.items()), f"= {sum(sizes.values())} B of {TOTAL}")
    ok = sum(sizes.values()) <= TOTAL
    if BASELINE.exists():
        base = json.loads(BASELINE.read_text())
        bc = Counter(base.values())
        regress = [k for k, v in base.items() if v == "pass" and res.get(k) != "pass"]
        newly = [k for k, v in res.items() if v == "pass" and base.get(k) != "pass"]
        print(f"baseline: {bc['pass']} pass, {bc['wrong']} wrong. now +{len(newly)} new passes, {len(regress)} regressions")
        for k in regress[:20]:
            print("  REGRESSION", k, base[k], "->", res.get(k))
        ok = ok and not regress and c["pass"] >= bc["pass"] and c["wrong"] <= bc["wrong"]
    print("GATE:", "PASS" if ok else "FAIL")
    if tr:
        tr.report()
    if "--accept" in sys.argv:
        if not ok and BASELINE.exists():
            print("not accepted: the gate failed")
            sys.exit(1)
        BASELINE.write_text(json.dumps(res, indent=0, sort_keys=True))
        print("baseline stored")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
