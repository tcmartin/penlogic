"""Training tasks made from mined functions (self-training on real local code).

A self-contained mined function with one or two parameters becomes a task if some
simple argument types make it run: each candidate signature (int, str, list of
int, pairs of these) is tried on sample arguments in the sandbox; the first
signature where the function runs on most samples and its outputs vary is kept.
The task is then built like a generated task (synth_tasks.make_task): one visible
example, hidden input/output pairs from the function itself.

usage: python3.12 mined_tasks.py build INDEX.pkl OUT.jsonl [--n 600]
"""
import json
import pickle
import random
import sys

import synth_tasks
import verify

SIGS = [(7,), ("hello world",), ([3, 1, 4, 1, 5],), (12, 5), ("banana", "an"), ([3, 1, 4, 1, 5], 2),
        ("abc", 2), (2.5,), ([2.0, 3.5, 1.0],), ("Hello World Foo",)]


def try_sigs(d):
    import mined_retrieve  # noqa: F401
    code = "\n".join(d["imports"]) + "\n" + d["code"] + "\n"
    for sig in SIGS:
        if not (d["nreq"] <= len(sig) <= d["arity"]):
            continue
        rng = random.Random(1)
        proto = [__import__("tasks").Example(sig, None)]
        ins = [tuple(sig)] + __import__("gen").generate(proto, 8, seed=rng.randint(0, 999))
        res = verify.run_behaviour(d["name"], [code], verify.Inputs(ins, [], len(ins)), secs=0.2, total=4)
        outs = res[0][0]
        good = [o for o in outs if not o.startswith("!")]
        if len(good) >= 0.75 * len(outs) and len(set(good)) >= 3 and all(
                verify.parse(o) is not verify.OPAQUE for o in good) and all(len(o) < 300 for o in good):
            return sig, code
    return None


def build(index_path, out, n=600, seed=0):
    idx = pickle.load(open(index_path, "rb"))
    docs = [d for d in idx.docs if d["nreq"] <= 2 and len(d["desc"].split()) >= 4]
    random.Random(seed).shuffle(docs)
    rng = random.Random(seed + 1)
    made = 0
    with open(out, "w") as fh:
        for d in docs:
            if made >= n:
                break
            r = try_sigs(d)
            if not r:
                continue
            sig, code = r
            t = synth_tasks.make_task(f"mined-{made}-{d['name']}", "mined", d["desc"], code, sig, 1, rng,
                                      name=d["name"])
            if t:
                t["body_hash"] = d["hash"]
                fh.write(json.dumps(t) + "\n")
                fh.flush()
                made += 1
    print("made", made, "tasks")


if __name__ == "__main__":
    build(sys.argv[2], sys.argv[3], int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 600)
