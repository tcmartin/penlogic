"""Read GPU search results on generated tasks, check each fitting program on the test pair (CPU
transforms), and count which ops and op sequences solved tasks.

    python3 -S gen/gpu_learn.py FILE.jsonl [FILE ...]   (prints stats; writes gen/data/gpu/paths.json)
"""
import json, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from gen import concepts as C
from gen.make import gens_for, HELD
from arcsolve.transforms import build
from arcsolve.search import fits, apply_map
from arcsolve.g import G

TF = dict(build())


def run_prog(prog, g):
    for n in prog:
        g = TF[n](g)
        if g is None or not g or len(g) > 30 or len(g[0]) > 30:
            return None
    return g


def main(files):
    gens_for("train")
    n = fit = correct = 0
    ops, pairs, paths = Counter(), Counter(), []
    by_gen = Counter()
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if r["gen"] in HELD:
                continue
            n += 1
            if not r["programs"]:
                continue
            fit += 1
            split, name, level, seed = r["id"].split("-")
            t = C.make_task(name, int(level), seed)
            if t is None:
                continue
            tin = [G(p["input"]) for p in t["train"]]
            tout = [G(p["output"]) for p in t["train"]]
            for prog in r["programs"][:2]:
                st = [run_prog(prog, g) for g in tin]
                if any(s is None for s in st):
                    continue
                mp = fits(st, tout)
                if mp is None:
                    continue
                ok = True
                for p in t["test"]:
                    z = run_prog(prog, G(p["input"]))
                    z = apply_map(z, mp) if z is not None else None
                    ok &= z == G(p["output"])
                if ok:
                    correct += 1
                    by_gen[name] += 1
                    ops.update(set(prog))
                    for i in range(len(prog) - 1):
                        pairs[tuple(prog[i:i + 2])] += 1
                    paths.append(prog)
                    break
    print(f"{n} train-split tasks, {fit} with a fitting program, {correct} correct on the test pair")
    print("ops", ops.most_common(25))
    print("pairs", pairs.most_common(15))
    print("by generator", by_gen.most_common())
    (HERE / "gen/data/gpu/paths.json").write_text(json.dumps(paths))


if __name__ == "__main__":
    main(sys.argv[1:])
