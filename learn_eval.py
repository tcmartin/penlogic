"""Score PenLogic on mixed_train.py, split by hash into train (80%) and check (20%).

    python3 -S learn_eval.py [train|check|all] [--fails N] [--out FILE] [--cat SUBSTR]
The check split is looked at only every few hours, never tuned on.
"""
import hashlib, json, os, re, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def split_of(case):
    h = hashlib.sha1(json.dumps(case[1]).encode()).hexdigest()
    return "check" if int(h, 16) % 5 == 0 else "train"


def refusal(text):
    return bool(re.search(r"can't (answer|tell)|cannot answer|I don't know", text or ""))


def run_case(case):
    import mixed_eval
    cat, turns, expect = case
    msgs, text = [], ""
    for t in turns:
        for m in mixed_eval.turns_to_messages([t]):
            msgs.append(m)
            if m["role"] == "user":
                try:
                    text = mixed_eval.penlogic(msgs)
                except Exception as e:
                    text = f"ERROR {type(e).__name__}: {e}"
                msgs.append({"role": "assistant", "content": text})
    # a refusal never passes, even when its wording happens to contain an expected string ("no" in "know")
    ok = not refusal(text) and any(all(x.lower() in text.lower() for x in (a if isinstance(a, list) else [a])) for a in expect)
    return "pass" if ok else ("refuse" if refusal(text) else "wrong"), text


def main():
    os.environ.setdefault("PYTHONHASHSEED", "0")
    which = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "train"
    import mixed_train
    cases = [c for c in mixed_train.CASES if which == "all" or split_of(c) == which]
    cat = sys.argv[sys.argv.index("--cat") + 1] if "--cat" in sys.argv else None
    if cat:
        cases = [c for c in cases if cat in c[0]]
    t0 = time.time()
    jobs = int(os.environ.get("JOBS", "2"))
    if jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(jobs) as pool:
            outs = pool.map(run_case, cases, chunksize=4)
    else:
        outs = [run_case(c) for c in cases]
    res = [dict(cat=c[0], turns=c[1], expect=c[2], res=r, reply=text[:300]) for c, (r, text) in zip(cases, outs)]
    cnt = Counter(r["res"] for r in res)
    print(f"{which}: {cnt['pass']}/{len(res)} pass, {cnt['wrong']} wrong, {cnt['refuse']} refused  ({time.time() - t0:.0f}s)")
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text("".join(json.dumps(r) + "\n" for r in res))
    nf = int(sys.argv[sys.argv.index("--fails") + 1]) if "--fails" in sys.argv else 0
    for r in [r for r in res if r["res"] != "pass"][:nf]:
        print("--", r["res"], r["cat"], "|", r["turns"][-1][-200:], "|", r["expect"], "|", r["reply"][:150].replace("\n", " "))


if __name__ == "__main__":
    main()
