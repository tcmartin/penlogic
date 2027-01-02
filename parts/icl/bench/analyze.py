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
    """Selection rules evaluated offline from per-learner (query error, LOO score, train score, complexity).
    The complexity prior c is tuned on the TUNE families and reported on the HELD-OUT ones."""
    import numpy as np
    rows = [json.loads(l) for l in open(path)]
    res = {}
    CS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]

    def pick(r, rule, c=0.0):
        L = r["L"]
        if not L:
            return None
        norm = r["var_ex"] if r["kind"] == "reg" else 1.0
        if rule == "loo":
            key = lambda n: L[n][1] / norm + c * L[n][3]
        elif rule == "train":
            key = lambda n: (L[n][2] / norm, L[n][3])
        return min(L, key=key)

    def err(r, name):
        if name is None or name not in r["L"]:
            return 1.0 if r["kind"] == "reg" else 0.5
        return min(r["L"][name][0], 99.0)

    for kind in ("reg", "bool"):
        R = [r for r in rows if r["kind"] == kind]
        shots = sorted({r["shots"] for r in R})
        names = sorted({n for r in R for n in r["L"]})
        # tune c on tune families (mean error over all shots)
        tune = [r for r in R if r["split"] == "tune"]
        cbest = min(CS, key=lambda c: np.mean([err(r, pick(r, "loo", c)) for r in tune]))
        label = "normalised squared error" if kind == "reg" else "error rate"
        print(f"\n== {kind}: mean {label}, HELD-OUT families | tune families; complexity prior c={cbest} (tuned on tune)")
        print(f"{'rule/learner':16s} " + " ".join(f"k={k:<11d}" for k in shots))
        table = {}
        # small-sample rule: below k0 examples, use the single learner that is best on the TUNE families at that k
        default_at = {}
        for k in shots:
            tk = [r for r in tune if r["shots"] == k]
            default_at[k] = min(names, key=lambda n: np.mean([err(r, n) for r in tk]))
        k0 = min([k for k in shots] + [10 ** 9], key=lambda kk: np.mean([err(r, default_at[r["shots"]] if r["shots"] <= kk else pick(r, "loo", cbest)) for r in tune]))
        print(f"small-sample rule tuned on TUNE: below or at k={k0} use {[(k, default_at[k]) for k in shots if k <= k0]}, else LOO selection")
        rules = [("select_loo(c)", lambda r: pick(r, "loo", cbest)), ("select_loo(c=0)", lambda r: pick(r, "loo", 0.0)),
                 ("loo+small-k", lambda r: default_at[r["shots"]] if r["shots"] <= k0 else pick(r, "loo", cbest)),
                 ("select_train", lambda r: pick(r, "train")), ("oracle", None)] + [(n, (lambda n: lambda r: n)(n)) for n in names]
        for nm, rule in rules:
            line = []
            for k in shots:
                vals = {}
                for sp in ("held", "tune"):
                    rr = [r for r in R if r["shots"] == k and r["split"] == sp]
                    if nm == "oracle":
                        v = [min(err(r, n) for n in r["L"]) if r["L"] else 1.0 for r in rr]
                    else:
                        v = [err(r, rule(r)) for r in rr]
                    vals[sp] = float(np.mean(v)) if v else float("nan")
                line.append(f"{vals['held']:5.3f}|{vals['tune']:5.3f}")
                table.setdefault(nm, {})[k] = vals
            print(f"{nm:16s} " + " ".join(f"{x:12s}" for x in line))
        print("per held-out family: select_loo(c) vs the best single learner for that family (chosen with hindsight)")
        for fam in sorted({r["family"] for r in R if r["split"] == "held"}):
            for k in (shots[0], shots[-1]):
                rr = [r for r in R if r["family"] == fam and r["shots"] == k]
                sel = np.mean([err(r, pick(r, "loo", cbest)) for r in rr])
                best = min(((np.mean([err(r, n) for r in rr]), n) for n in names))
                from collections import Counter
                picks = Counter(pick(r, "loo", cbest) for r in rr).most_common(2)
                print(f"  {fam:14s} k={k:<3d} select {sel:6.3f}  best single {best[1]:12s} {best[0]:6.3f}  picks {picks}")
        res[kind] = {"c": cbest, "table": table}
    return res


def words(cfgs=None):
    import glob
    from collections import defaultdict
    files = sorted(glob.glob(os.path.join(ROOT, "results", "words_*.jsonl")))
    out = {}
    print(f"{'config':22s} {'thr':>5s}  {'kind':5s} {'TUNE families':44s}  HELD-OUT families")
    for f in files:
        cfg = os.path.basename(f)[6:-6]
        rows = [json.loads(l) for l in open(f)]
        if not rows:
            continue
        tune = [(r["ok"] if r["answer"] is not None else None, r["conf"]) for r in rows if r["split"] == "tune"]
        t = pick_threshold(tune) if "noloo" not in cfg else 0.0
        for kind in ("known", "made"):
            st = stats([(r["ok"] if r["answer"] is not None else None, r["conf"]) for r in rows if r["split"] == "tune" and r["kind"] == kind], t)
            sh = stats([(r["ok"] if r["answer"] is not None else None, r["conf"]) for r in rows if r["split"] == "held" and r["kind"] == kind], t)
            out.setdefault(cfg, {"threshold": t, "n": len(rows)})[kind] = {"tune": st, "held": sh}
            print(f"{cfg:22s} {t:5.2f}  {kind:5s} {fmt(st):44s}  {fmt(sh)}")
            # two thresholds, one for recognised/induced answers and one for learned ones, tuned jointly on TUNE
        if "noloo" not in cfg:
            def items(rr, tr, tl):
                return [(r["ok"] if r["answer"] is not None else None, 1.0 if r["conf"] >= (tl if r["rkind"] == "learn" else tr) else 0.0) for r in rr]
            grid = sorted({round(r["conf"], 3) for r in rows} | {0.0, 1.01})
            tr_rows = [r for r in rows if r["split"] == "tune"]
            best = max(((sum(1 for ok, c in items(tr_rows, a, b) if ok and c) - sum(1 for ok, c in items(tr_rows, a, b) if ok is False and c), a, b)
                        for a in grid for b in grid), key=lambda x: x[0])
            _, ta, tb = best
            for kind in ("known", "made"):
                st = stats(items([r for r in rows if r["split"] == "tune" and r["kind"] == kind], ta, tb), 0.5)
                sh = stats(items([r for r in rows if r["split"] == "held" and r["kind"] == kind], ta, tb), 0.5)
                out[cfg][kind + "_2thr"] = {"t_recognize": ta, "t_learn": tb, "tune": st, "held": sh}
                print(f"{cfg + ' (2 thr)':22s} {ta:.2f}/{tb:.2f} {kind:5s} {fmt(st):44s}  {fmt(sh)}")
    # known relations: query in the hand list or not
        for qin in (True, False):
            sh = stats([(r["ok"] if r["answer"] is not None else None, r["conf"]) for r in rows if r["kind"] == "known" and r["qin"] is qin and not r["family"].startswith("str:")], t)
            out[cfg][f"known_rel_query_in_list={qin}"] = sh
            print(f"{'':22s} {'':5s}  rel query {'in' if qin else 'NOT in'} list (all splits): {fmt(sh)}")
    # per family for the full config
    f = os.path.join(ROOT, "results", "words_recog+learn.jsonl")
    if os.path.exists(f):
        rows = [json.loads(l) for l in open(f)]
        t = out.get("recog+learn", {}).get("threshold", 0.0)
        fams = defaultdict(list)
        for r in rows:
            fams[(r["split"], r["kind"], r["family"])].append(r)
        print("\nper family (recog+learn): right/wrong at the tuned threshold; most common winning method")
        from collections import Counter
        for k in sorted(fams):
            rr = fams[k]
            st = stats([(r["ok"] if r["answer"] is not None else None, r["conf"]) for r in rr], t)
            m = Counter(r["method"].split(":")[0] + (":" + r["method"].split(":")[1] if r["method"].startswith(("rel", "str")) else "") for r in rr if r["conf"] >= t and r["answer"] is not None).most_common(2)
            print(f"  {k[0]:4s} {k[1]:5s} {k[2]:16s} {fmt(st)}  {m}")
    return out


if __name__ == "__main__":
    which = sys.argv[1]
    r = {"seq": seq, "func": func, "words": words}[which]()
    json.dump(r, open(os.path.join(ROOT, "results", f"summary_{which}.json"), "w"), indent=1)
