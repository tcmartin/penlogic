"""Learn from what solved what (development runs and self-training runs on generated tasks).

    python3 -S gen/learn.py stats RUN [RUN ...]                 counts only
    python3 -S gen/learn.py order  --dev RUN.. --gen RUN.. [--gen-weight 0.3]   write arcsolve/order.json
    python3 -S gen/learn.py macros --dev RUN.. --gen RUN.. [--k 12]             write arcsolve/macros.json
    python3 -S gen/learn.py prior  --dev RUN.. --gen RUN..                      write arcsolve/prior.json

Only development rows (never the holdout) and only train-split generated rows (never held-out
generators) are used. Each solved task counts once, by its first correct candidate.
"""
import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from arc_eval import is_holdout, RUNS
from gen.make import HELD


def rows_of(names, gen):
    out = []
    for n in names:
        d = json.loads((RUNS / f"{n}.json").read_text())
        for r in d["rows"]:
            if gen:
                if r.get("gen") in HELD or "heldout" in r["id"]:
                    continue
            elif is_holdout(r["id"]):
                continue
            out.append(r)
    return out


def solving_paths(rows):
    """Search paths of the first correct candidate (from diagnostics, else the first method)."""
    out = []
    for r in rows:
        ms = [d[1] for d in r.get("diag") or [] if d[2]]
        if not ms and all(b for a, b in r["res"]):
            ms = [r["method"]]
        if not ms:
            continue
        m = ms[0].replace("norm:", "").replace("diag:", "")
        if m.startswith("search:") and len(m) > 7:
            out.append(m[7:].split(">"))
    return out


def opt_list(flag):
    if flag not in sys.argv:
        return []
    i = sys.argv.index(flag) + 1
    out = []
    while i < len(sys.argv) and not sys.argv[i].startswith("--"):
        out.append(sys.argv[i])
        i += 1
    return out


def opt(flag, d):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else d


def main():
    cmd = sys.argv[1]
    dev = rows_of(opt_list("--dev"), False)
    gen = rows_of(opt_list("--gen"), True)
    gw = float(opt("--gen-weight", "0.3"))
    pd, pg = solving_paths(dev), solving_paths(gen)
    gpu_w = float(opt("--gpu-weight", "0.1"))
    pu = []
    for f in opt_list("--gpu"):
        pu += json.loads(Path(f).read_text())
    if cmd == "stats":
        print(len(dev), "dev rows,", len(gen), "generated rows;", len(pd), "and", len(pg), "search solutions")
        print("dev ", Counter(n for p in pd for n in p).most_common(20))
        print("gen ", Counter(n for p in pg for n in p).most_common(20))
    elif cmd == "order":
        cnt = Counter()
        for p in pd:
            for n in set(p):
                cnt[n] += 1.0
        for p in pg:
            for n in set(p):
                cnt[n] += gw
        for p in pu:
            for n in set(p):
                cnt[n] += gpu_w
        from arcsolve.transforms import build
        names = [n for n, f in build()]
        old = json.loads((HERE / "arcsolve/order.json").read_text())
        rank_old = {n: i for i, n in enumerate(old)}
        order = sorted(names, key=lambda n: (-cnt[n], rank_old.get(n, 10 ** 6), names.index(n)))
        (HERE / "arcsolve/order.json").write_text(json.dumps(order))
        moved = [(n, rank_old.get(n), i) for i, n in enumerate(order[:70]) if rank_old.get(n, 999) >= 70]
        print("order written; new in the top 70:", moved)
    elif cmd == "macros":
        k = int(opt("--k", "12"))
        cnt = Counter()
        for paths, w in ((pd, 1.0), (pg, gw), (pu, gpu_w)):
            for p in paths:
                for i in range(len(p) - 1):
                    cnt[tuple(p[i:i + 2])] += w
                if len(p) >= 3:
                    cnt[tuple(p[:3])] += w
        mac = [list(t) for t, c in cnt.most_common() if c >= 2 and not any(x.startswith("m:") for x in t)][:k]
        (HERE / "arcsolve/macros.json").write_text(json.dumps(mac))
        print("macros:", [("+".join(m), round(cnt[tuple(m)], 1)) for m in mac])
    elif cmd == "prior":
        # precision of each family when its candidate ranks first: P(correct | first)
        st = defaultdict(lambda: [0.0, 0.0])
        for rows, w in ((dev, 1.0), (gen, gw)):
            for r in rows:
                dg = r.get("diag") or []
                for i, d in enumerate(dg[:2]):
                    fam = d[1].replace("norm:", "").replace("diag:", "").split(":")[0].split(">")[0]
                    st[fam][0] += w * d[2]
                    st[fam][1] += w
        base = sum(a for a, b in st.values()) / max(1e-9, sum(b for a, b in st.values()))
        prior = {}
        for fam, (a, b) in sorted(st.items(), key=lambda kv: -kv[1][1]):
            p = (a + 2 * base) / (b + 2)
            delta = -3.0 * math.log(p / base)          # more precise families move up (lower priority)
            prior[fam] = round(max(-3.0, min(3.0, delta)), 2)
            print(f"  {fam:22s} correct {a:7.1f} of {b:7.1f}  p={p:.2f}  delta {prior[fam]:+.2f}")
        (HERE / "arcsolve/prior.json").write_text(json.dumps(prior))
        print("base precision", round(base, 3))


if __name__ == "__main__":
    main()
