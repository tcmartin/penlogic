"""Central arbitration with calibrated confidence (round eight).

Each answered request carries the statistics of the readers and paths that produced it (ws.stats: board,
chart, settle, grounding, facts, grids, knowledge, QA, ICL and its agreement with program search, maths
strict or guessed, photo label, speech certainty, the kind of the final value, ...). A logistic model over
those features estimates P(answer is right). With utility right = +1, wrong = -2, refused = 0, an answer is
worth giving only when P(right) > 2/3; otherwise the request is refused.

Agreement is evidence and disagreement is a warning: ICL agreeing with program search (icl_agree) or
overruling it (icl_disagree / vote_overrule) are features like any other, so their weights are learned.

Fitted on development data only (ws/results/ablate/<TAG>-*.jsonl from ws/evalall.py), with cross-validation
by question: out-of-fold probabilities decide the reported utility, so the number is not tuned on itself.

    python3 ws/arbiter.py fit TAG      -> ws/arbiter.json and the cross-validated report
"""
import hashlib, json, math, sys
from pathlib import Path

HERE = Path(__file__).parent
THRESHOLD = 2 / 3
SKIP = {"tries", "soft", "arbiter_p"}


def feats(stats, names):
    return [math.log1p(float(stats.get(n, 0))) for n in names]


def sigmoid(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def fit_lr(X, y, l2=1.0, iters=300):
    """Logistic regression by Newton steps (small, dense)."""
    import numpy as np
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    R = l2 * np.eye(Xb.shape[1])
    R[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) + R @ w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + R + 1e-6 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w.tolist()


def predict(w, x):
    return sigmoid(sum(a * b for a, b in zip(w[:-1], x)) + w[-1])


def load_rows(tag):
    rows = []
    for f in sorted((HERE / "results" / "ablate").glob(f"{tag}-*.jsonl")):
        split = f.stem[len(tag) + 1:]
        if "minus" in split or split == "regress":
            continue
        for l in f.read_text().splitlines():
            r = json.loads(l)
            r["split"] = split
            rows.append(r)
    return rows


def utility(grades):
    return sum({"pass": 1, "wrong": -2}.get(g, 0) for g in grades)


def main(tag, folds=10):
    rows = load_rows(tag)
    ans = [r for r in rows if r["grade"] in ("pass", "wrong")]
    names = sorted({k for r in ans for k in r.get("stats", {}) if k not in SKIP})
    fold = lambda r: int(hashlib.sha256(r["id"].encode()).hexdigest(), 16) % folds
    oof = {}
    for l2 in (0.3, 1.0, 3.0, 10.0):
        ps = {}
        for k in range(folds):
            tr = [r for r in ans if fold(r) != k]
            te = [r for r in ans if fold(r) == k]
            w = fit_lr([feats(r["stats"], names) for r in tr], [r["grade"] == "pass" for r in tr], l2)
            for r in te:
                ps[(r["split"], r["id"])] = predict(w, feats(r["stats"], names))
        oof[l2] = ps
    base = utility(r["grade"] for r in rows)
    print(f"{len(rows)} development questions: {sum(r['grade'] == 'pass' for r in rows)} right, "
          f"{sum(r['grade'] == 'wrong' for r in rows)} wrong, {sum(r['grade'] == 'refuse' for r in rows)} refused; "
          f"utility without arbitration {base}")
    best = None
    for l2, ps in oof.items():
        g = [r["grade"] if ps.get((r["split"], r["id"]), 1.0) > THRESHOLD or r["grade"] == "refuse" else "refuse" for r in rows]
        u = utility(g)
        n_p, n_w = g.count("pass"), g.count("wrong")
        print(f"  l2={l2}: cross-validated, answer only when P(right) > 2/3: {n_p} right, {n_w} wrong, "
              f"{g.count('refuse')} refused, utility {u}")
        if best is None or u > best[0]:
            best = (u, l2)
    # calibration table for the chosen regulariser
    ps = oof[best[1]]
    print("  calibration (out-of-fold P -> share right):")
    for lo, hi in ((0, .5), (.5, .67), (.67, .8), (.8, .9), (.9, 1.01)):
        sel = [r for r in ans if lo <= ps[(r["split"], r["id"])] < hi]
        if sel:
            print(f"    {lo:.2f}-{hi:.2f}: {len(sel)} answers, {sum(r['grade'] == 'pass' for r in sel) / len(sel):.2f} right")
    w = fit_lr([feats(r["stats"], names) for r in ans], [r["grade"] == "pass" for r in ans], best[1])
    (HERE / "arbiter.json").write_text(json.dumps({"names": names, "w": w, "l2": best[1], "threshold": THRESHOLD,
                                                    "fitted_on": tag, "cv_utility": best[0], "base_utility": base}, indent=1))
    print("  weights:", sorted(zip(names, [round(x, 2) for x in w]), key=lambda t: t[1])[:6], "...",
          sorted(zip(names, [round(x, 2) for x in w]), key=lambda t: -t[1])[:6])


def fit_veto(tag, cut=0.75, minn=2):
    """Paths whose answers were right less than `cut` of the time on development data (at least `minn` answers)
    veto an answer. Development precision is inflated (the readers were built while looking at it: 91% right
    there against 50% on held-out 6 at its first scoring), so the cut sits above the 2/3 break-even point."""
    rows = [r for r in load_rows(tag) if r["grade"] in ("pass", "wrong")]
    c = {}
    for r in rows:
        for k, v in r.get("stats", {}).items():
            if v and k not in SKIP | {"n_out", "board_hits"}:
                a = c.setdefault(k, [0, 0])
                a[0 if r["grade"] == "pass" else 1] += 1
    veto = {k: [p, w] for k, (p, w) in c.items() if p + w >= minn and p / (p + w) < cut}
    m = json.loads((HERE / "arbiter.json").read_text()) if (HERE / "arbiter.json").exists() else {}
    m.update({"veto": veto, "veto_cut": cut, "veto_fitted_on": tag, "mode": "veto"})
    (HERE / "arbiter.json").write_text(json.dumps(m, indent=1))
    print("veto:", {k: f"{p}/{p + w}" for k, (p, w) in sorted(veto.items())})


_M = None


def vetoed(stats):
    """The low-precision paths present in this answer (empty list: no veto)."""
    global _M
    if _M is None:
        p = HERE / "arbiter.json"
        _M = json.loads(p.read_text()) if p.exists() else {}
    return sorted(k for k in _M.get("veto", {}) if stats.get(k))


def p_right(stats):
    """P(answer right) for a request's statistics, or None without a fitted model."""
    global _M
    if _M is None:
        p = HERE / "arbiter.json"
        _M = json.loads(p.read_text()) if p.exists() else {}
    if not _M:
        return None
    return predict(_M["w"], feats(stats, _M["names"]))


# ---------------------------------------------------------------------------- round nine: the calibration pool
POOL = ["heldout6", "wsblind7", "wsblind8", "wsblind9"]          # blind sets nobody developed against; add each new blind set once scored
ROUTING = {"qa"}                         # "QA was tried" marks a hard request, not QA's answer; qa_answered is the answer


def pool_rows(tag, splits=None):
    rows = []
    for sp in splits or POOL:
        f = HERE / "results" / "ablate" / f"{tag}-{sp}.jsonl"
        if not f.exists():
            continue
        for l in f.read_text().splitlines():
            r = json.loads(l)
            r["split"] = sp
            r["g"] = r.get("grade_raw", r["grade"])       # the grade before any veto
            rows.append(r)
    return rows


def _present(r):
    return {k for k, v in r.get("stats", {}).items() if v and k not in SKIP | ROUTING | {"n_out", "board_hits", "arbiter_veto"}}


def fit_veto_pool(train, strength=4.0):
    """Per-path precision on answered pool cases, shrunk toward the pool's overall precision; a path whose
    shrunk precision is below 2/3 vetoes an answer."""
    ans = [r for r in train if r["g"] in ("pass", "wrong")]
    if not ans:
        return {}
    mean = sum(r["g"] == "pass" for r in ans) / len(ans)
    c = {}
    for r in ans:
        for k in _present(r):
            a = c.setdefault(k, [0, 0])
            a[0 if r["g"] == "pass" else 1] += 1
    return {k: [p, w] for k, (p, w) in c.items() if (p + mean * strength) / (p + w + strength) < THRESHOLD}


def apply_veto(veto, r):
    if r["g"] == "refuse":
        return "refuse"
    return "refuse" if _present(r) & set(veto) else r["g"]


def fit_pool(tag):
    rows = pool_rows(tag)
    sets = sorted({r["split"] for r in rows})
    print(f"pool {sets}: {len(rows)} cases; answered before arbitration: "
          f"{sum(r['g'] == 'pass' for r in rows)} right, {sum(r['g'] == 'wrong' for r in rows)} wrong")
    best = None
    for name, fitter in [("none", lambda tr: {})] + [(f"veto s={s}", (lambda s: lambda tr: fit_veto_pool(tr, s))(s)) for s in (1, 2, 4, 8)]:
        g = []
        for held in sets:                                          # leave one set out
            tr = [r for r in rows if r["split"] != held]
            veto = fitter(tr)
            g += [apply_veto(veto, r) for r in rows if r["split"] == held]
        u = utility(g)
        print(f"  {name:12s} leave-one-set-out: {g.count('pass')} right, {g.count('wrong')} wrong, {g.count('refuse')} refused, utility {u}")
        if best is None or u > best[0]:
            best = (u, name, fitter)
    veto = best[2](rows)
    m = json.loads((HERE / "arbiter.json").read_text()) if (HERE / "arbiter.json").exists() else {}
    m.update({"veto": veto, "mode": "pool", "pool": sets, "pool_fitted_on": tag, "policy": best[1], "loso_utility": best[0]})
    (HERE / "arbiter.json").write_text(json.dumps(m, indent=1))
    print("  chosen:", best[1], "veto:", {k: f"{p}/{p + w}" for k, (p, w) in sorted(veto.items())})


DEV = ["dev", "probes", "heldout", "heldout2", "heldout3", "heldout4", "probes4", "heldout5"]


def dev_precision(tag):
    c = {}
    for r in pool_rows(tag, DEV):
        if r["g"] not in ("pass", "wrong"):
            continue
        for k in _present(r):
            a = c.setdefault(k, [0, 0])
            a[0 if r["g"] == "pass" else 1] += 1
    return c


def fit_pool_cut(tag, cuts=(0.67, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)):
    """Per-path precision comes from development data (many answers, but inflated); the pool (blind sets nobody
    developed against) sets only one number: the precision cut below which a path vetoes an answer. The cut is
    chosen by leave-one-set-out on the pool: choose on the other sets, score on the held set."""
    c = dev_precision(tag)
    rows = pool_rows(tag)
    sets = sorted({r["split"] for r in rows})
    veto_at = lambda cut: {k: v for k, v in c.items() if sum(v) >= 2 and v[0] / sum(v) < cut}
    util = lambda cut, rs: utility(apply_veto(veto_at(cut), r) for r in rs)
    for cut in cuts:
        per = {s: util(cut, [r for r in rows if r["split"] == s]) for s in sets}
        print(f"  cut {cut}: pool utility by set {per}, total {sum(per.values())}")
    g = []
    for held in sets:
        tr = [r for r in rows if r["split"] != held]
        best = max(cuts, key=lambda cut: (util(cut, tr), -cut))
        te = [r for r in rows if r["split"] == held]
        g += [apply_veto(veto_at(best), r) for r in te]
        print(f"  leave out {held}: cut {best} chosen on the rest; held-out utility {utility(apply_veto(veto_at(best), r) for r in te)}")
    print(f"  leave-one-set-out total: {g.count('pass')} right, {g.count('wrong')} wrong, utility {utility(g)}")
    cut = max(cuts, key=lambda cut: (util(cut, rows), -cut))
    m = json.loads((HERE / "arbiter.json").read_text()) if (HERE / "arbiter.json").exists() else {}
    m.update({"veto": veto_at(cut), "veto_cut": cut, "mode": "dev precision, pool cut", "pool": sets, "fitted_on": tag,
              "loso_utility": utility(g)})
    (HERE / "arbiter.json").write_text(json.dumps(m, indent=1))
    print(f"  chosen cut {cut}; veto:", {k: f"{p}/{p + w}" for k, (p, w) in sorted(veto_at(cut).items())})



def choose_list(tag, candidates):
    """Pick a veto list among named candidates by leave-one-set-out on the calibration pool; writes arbiter.json."""
    rows = pool_rows(tag)
    sets = sorted({r["split"] for r in rows})

    def util(veto, rs):
        g = []
        for r in rs:
            if r["g"] == "refuse":
                g.append("refuse")
                continue
            pres = {k for k, v in r.get("stats", {}).items() if v}
            g.append("refuse" if pres & set(veto) else r["g"])
        return utility(g)
    for n, v in candidates.items():
        print(f"  {n:34s}", {s: util(v, [r for r in rows if r["split"] == s]) for s in sets})
    tot = 0
    for held in sets:
        tr = [r for r in rows if r["split"] != held]
        best = max(candidates, key=lambda n: (util(candidates[n], tr), -len(candidates[n])))
        u = util(candidates[best], [r for r in rows if r["split"] == held])
        tot += u
        print(f"  leave out {held}: choose {best} -> {u}")
    best = max(candidates, key=lambda n: (util(candidates[n], rows), -len(candidates[n])))
    print(f"  leave-one-set-out total {tot}; chosen on the whole pool: {best}")
    m = json.loads((HERE / "arbiter.json").read_text())
    m.update({"veto": {k: [0, 0] for k in candidates[best]}, "mode": "veto list chosen by leave-one-set-out on the pool",
              "pool": sets, "fitted_on": tag, "choice": best, "loso_total": tot})
    (HERE / "arbiter.json").write_text(json.dumps(m, indent=1))



if __name__ == "__main__":
    if sys.argv[1] == "fit":
        main(sys.argv[2])
    elif sys.argv[1] == "choose":
        cur = set(json.loads((HERE / "arbiter.json").read_text())["veto"])
        nos = cur - {"settle"}
        choose_list(sys.argv[2], {"current": cur, "current-settle": nos, "current-settle+frame": nos | {"frame_reader"},
                                  "current-settle+passage": nos | {"passage"}, "current+frame": cur | {"frame_reader"},
                                  "current+frame+passage": cur | {"frame_reader", "passage"}})
    elif sys.argv[1] == "poolcut":
        fit_pool_cut(sys.argv[2])
    elif sys.argv[1] == "pool":
        fit_pool(sys.argv[2])
    elif sys.argv[1] == "veto":
        fit_veto(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.75)
