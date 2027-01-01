"""Summaries with a refusal threshold chosen on the TUNE families and reported on the HELD-OUT families.

Score used to pick the threshold: correct - wrong (a wrong answer costs as much as a right one gains; a
refusal costs nothing). Reported: accuracy (correct / all), wrong rate, and precision (correct / answered).
"""
import json, sys, os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pick_threshold(items):
    """items: list of (ok: bool|None, conf). Returns the threshold maximizing correct - wrong."""
    best = (-1e9, 0.0)
    for t in sorted({0.0} | {c for _, c in items} | {c + 1e-9 for _, c in items}):
        c = sum(1 for ok, cf in items if ok and cf >= t)
        w = sum(1 for ok, cf in items if ok is False and cf >= t)
        if c - w > best[0]:
            best = (c - w, t)
    return best[1]


def stats(items, t):
    n = len(items)
    c = sum(1 for ok, cf in items if ok and cf >= t)
    w = sum(1 for ok, cf in items if ok is False and cf >= t)
    return {"n": n, "acc": c / n if n else 0, "wrong": w / n if n else 0, "prec": c / (c + w) if c + w else 0, "answered": (c + w) / n if n else 0}


def fmt(s):
    return f"{100 * s['acc']:5.1f}% right, {100 * s['wrong']:5.1f}% wrong (prec {100 * s['prec']:5.1f}%)"


def seq(path=os.path.join(ROOT, "results", "seq_rows.jsonl")):
    rows = [json.loads(l) for l in open(path)]
    cfgs = [k for k in rows[0] if isinstance(rows[0][k], list)]
    out = {}
    print(f"{'config':18s} {'thr':>5s}  {'TUNE families':44s}  HELD-OUT families")
    for c in cfgs:
        tune = [(r[c][0], r[c][1]) for r in rows if r["split"] == "tune"]
        held = [(r[c][0], r[c][1]) for r in rows if r["split"] == "held"]
        t = pick_threshold(tune) if not c.endswith("_no_check") else 0.0
        st, sh = stats(tune, t), stats(held, t)
        out[c] = {"threshold": t, "tune": st, "held": sh}
        print(f"{c:18s} {t:5.2f}  {fmt(st):44s}  {fmt(sh)}")
    # per held-out family for the full config
    print("\nper family (full, threshold from tune):")
    t = out["full"]["threshold"]
    fams = defaultdict(list)
    for r in rows:
        fams[(r["split"], r["family"])].append((r["full"][0], r["full"][1]))
    for (sp, f), it in sorted(fams.items()):
        base = [(r["exact_induction"][0], r["exact_induction"][1]) for r in rows if r["family"] == f]
        print(f"  {sp:4s} {f:18s} full {fmt(stats(it, t))} | exact induction {fmt(stats(base, out['exact_induction']['threshold']))}")
    return out


def func(path=os.path.join(ROOT, "results", "func_rows.jsonl")):
    import numpy as np
    rows = [json.loads(l) for l in open(path)]
    res = {}
    for kind in ("reg", "bool"):
        R = [r for r in rows if r["kind"] == kind]
        names = [k for k in R[0] if k not in ("kind", "split", "family", "shots") and not k.endswith(("_name", "_score"))]
        print(f"\n== {kind}: mean {'normalised squared error' if kind == 'reg' else 'accuracy'} by shots (HELD-OUT families | tune)")
        shots = sorted({r["shots"] for r in R})
        print(f"{'learner':14s} " + " ".join(f"k={k:<11d}" for k in shots))
        for nm in names:
            line = []
            for k in shots:
                vals = {sp: [r[nm] for r in R if r["shots"] == k and r["split"] == sp] for sp in ("held", "tune")}
                f = lambda v: (np.mean([x if x is not None else (1.0 if kind == "reg" else 0.5) for x in v]) if v else float("nan"))
                vh, vt = f(vals["held"]), f(vals["tune"])
                if kind == "reg":
                    vh, vt = min(vh, 99), min(vt, 99)
                line.append(f"{vh:5.3f}|{vt:5.3f}")
                res.setdefault(kind, {}).setdefault(nm, {})[k] = {"held": vh, "tune": vt}
            print(f"{nm:14s} " + " ".join(f"{x:12s}" for x in line))
        # oracle: best single learner per family/shots on held-out
        print("per held-out family at the largest and smallest k: select_loo vs best single learner")
        for fam in sorted({r["family"] for r in R if r["split"] == "held"}):
            for k in (shots[0], shots[-1]):
                rr = [r for r in R if r["family"] == fam and r["shots"] == k]
                def m(nm):
                    v = [r[nm] if r[nm] is not None else (1.0 if kind == "reg" else 0.5) for r in rr]
                    return float(np.mean(np.minimum(v, 99))) if kind == "reg" else float(np.mean(v))
                sel = m("select_loo")
                best = (min if kind == "reg" else max)(((m(nm), nm) for nm in names if not nm.startswith("select")), key=lambda t: t[0])
                from collections import Counter
                picks = Counter(r.get("select_loo_name") for r in rr).most_common(2)
                print(f"  {fam:14s} k={k:<3d} select_loo {sel:6.3f}  best single {best[1]:12s} {best[0]:6.3f}  picks {picks}")
    return res


if __name__ == "__main__":
    which = sys.argv[1]
    r = {"seq": seq, "func": func}[which]()
    json.dump(r, open(os.path.join(ROOT, "results", f"summary_{which}.json"), "w"), indent=1)
