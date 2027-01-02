"""Best possible score: is a right program anywhere in the candidate pool?

Adds mined retrieval-and-edit candidates (mined_retrieve.py) to existing
labelled pools, labels them with the hidden tests (dev / training only), and
reports the oracle (some candidate passes) before and after, by source.

usage: python3.12 oracle3.py POOL.jsonl OUT_POOL.jsonl INDEX.pkl [LM.pkl]
       python3.12 oracle3.py POOL.jsonl OUT_POOL.jsonl conala      (CoNaLa one-liners, $PLC_CONALA_INDEX)
"""
import collections
import json
import sys

import mined_retrieve
import pool
import rank_fit


def main():
    src, out, idx = sys.argv[1], sys.argv[2], sys.argv[3]
    lm = sys.argv[4] if len(sys.argv) > 4 else None
    if idx == "conala":
        import conala_retrieve

        class R:
            candidates = staticmethod(conala_retrieve.candidates)
    else:
        R = mined_retrieve.MinedRetriever(idx, lm)
    T = rank_fit.task_index()
    done = set()
    try:
        for line in open(out):
            done.add(json.loads(line)["key"])
    except FileNotFoundError:
        pass
    before = after = n = 0
    new_src = collections.Counter()
    with open(out, "a") as fh:
        for line in open(src):
            r = json.loads(line)
            if r["key"] in done:
                continue
            t = T[r["key"]]
            have = {c["code"] for c in r["cands"]}
            try:
                mc = [c for c in R.candidates(t) if c["code"] not in have]
            except Exception:
                mc = []
            for c, ok in zip(mc, pool.label(t, [c["code"] for c in mc])):
                c["passed"] = ok
            b = any(c.get("passed") for c in r["cands"])
            a = b or any(c["passed"] for c in mc)
            if a and not b:
                new_src[mc[[c["passed"] for c in mc].index(True)]["source"]] += 1
            n += 1
            before += b
            after += a
            r["cands"] = r["cands"] + mc
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{n} {r['key']} mined={len(mc)} pass={sum(c['passed'] for c in mc)} oracle {before}->{after}",
                  flush=True)
    print("FINAL oracle before", before, "after", after, "of", n, "new by source", dict(new_src))


if __name__ == "__main__":
    main()
