"""Score PenLogic on the multi-style development set (dev/dev_cases.json).

    python3 -S dev_eval.py [train|check|heldout] [--fails N] [--out FILE] [--style S]
Splits: train (dev-train, 80% of seven styles), check (dev-check, 20%), heldout (one whole style,
"nonnative", never trained on). Only totals are printed for check and heldout; their cases are never
listed, saved or tuned on.
Scoring is stricter than learn_eval: each expected string must appear as a whole word (hyphens and
apostrophes count as word characters), and the strings of one alternative must match disjoint spans,
so "no" does not match "know" and "1" does not match inside "14".
"""
import json, os, re, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
B = r"[\w'-]"


def refusal(text):
    return bool(re.search(r"can't (answer|tell)|cannot answer|I don't know", text or ""))


def has_all(text, parts):
    t = text.lower()
    for p in sorted((p.lower() for p in parts), key=len, reverse=True):
        m = re.search(rf"(?<!{B}){re.escape(p)}(?!{B})", t)
        if not m:
            return False
        t = t[:m.start()] + "\0" * (m.end() - m.start()) + t[m.end():]
    return True


def run_case(case):
    import mixed_eval
    msgs, text = [], ""
    for t in case["turns"]:
        for m in mixed_eval.turns_to_messages([t]):
            msgs.append(m)
            if m["role"] == "user":
                try:
                    text = mixed_eval.penlogic(msgs)
                except Exception as e:
                    text = f"ERROR {type(e).__name__}: {e}"
                msgs.append({"role": "assistant", "content": text})
    if refusal(text):
        return "refuse", text
    ok = any(has_all(text, a if isinstance(a, list) else [a]) for a in case["expect"])
    return ("pass" if ok else "wrong"), text


def main():
    os.environ.setdefault("PYTHONHASHSEED", "0")
    which = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "train"
    cases = [c for c in json.load(open(HERE / "dev/dev_cases.json")) if c["split"] == which]
    if "--style" in sys.argv:
        cases = [c for c in cases if c["style"] == sys.argv[sys.argv.index("--style") + 1]]
    t0 = time.time()
    jobs = int(os.environ.get("JOBS", "2"))
    import multiprocessing as mp
    with mp.get_context("fork").Pool(jobs) as pool:
        outs = pool.map(run_case, cases, chunksize=4)
    cnt = Counter(r for r, _ in outs)
    print(f"dev-{which}: {cnt['pass']}/{len(cases)} pass, {cnt['wrong']} wrong, {cnt['refuse']} refused  ({time.time() - t0:.0f}s)")
    if which != "train":
        return
    per = {}
    for c, (r, _) in zip(cases, outs):
        per.setdefault(c["style"], Counter())[r] += 1
    print("  " + ", ".join(f"{s} {v['pass']}/{sum(v.values())}" for s, v in sorted(per.items())))
    res = [dict(c, res=r, reply=t[:400]) for c, (r, t) in zip(cases, outs)]
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text("".join(json.dumps(r) + "\n" for r in res))
    nf = int(sys.argv[sys.argv.index("--fails") + 1]) if "--fails" in sys.argv else 0
    for r in [r for r in res if r["res"] != "pass"][:nf]:
        print("--", r["res"], r["style"], r["cat"], "|", " || ".join(r["turns"])[-300:], "|", r["expect"][0], "|", r["reply"][:150].replace("\n", " "))


if __name__ == "__main__":
    main()
