"""Entry point: run solver families in priority order, keep candidates that reproduce every
demonstration, and return up to two distinct attempts per test input."""
import sys, time
from pathlib import Path
from .g import G, shape, ok
from . import search

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def legacy(demos, queries):
    """The earlier exact programs (grids.py / compose_grid.py), without the slow cell-tree fallback."""
    import compose_grid as cg
    import grids as base
    pairs = [(G(a), G(b)) for a, b in demos]
    qs = [G(q) for q in queries]
    rules = base.programs(pairs)
    if rules:
        res = [base.apply(rules, g, pairs) for g in qs]
        if all(res):
            return [G(z) for z, k in res], "legacy:" + str(res[0][1][0])
    same = all(shape(a) == shape(b) for a, b in pairs)
    for fn in ([cg.periodic, cg.stamp, cg.compose, cg.local] if same else [cg.compose]):
        r = fn(pairs, qs)
        if r:
            pred, key = r
            return [G(z) for z in pred], "legacy:" + str(key[0])
    return None


def palette_perm(a):
    """Per-pair colour normalisation: input colours by decreasing frequency, then absent colours ascending."""
    from collections import Counter
    c = Counter(v for r in a for v in r)
    order = sorted(c, key=lambda v: (-c[v], v)) + [v for v in range(10) if v not in c]
    return {v: i for i, v in enumerate(order)}


def task_bucket(tin, tout):
    """Coarse task features for conditional search-order priors."""
    rel = "same" if all(shape(a) == shape(b) for a, b in zip(tin, tout)) else (
        "smaller" if all(len(b) * len(b[0]) < len(a) * len(a[0]) for a, b in zip(tin, tout)) else "larger")
    ncol = max(len({v for r in a for v in r}) for a in tin)
    area = max(len(a) * len(a[0]) for a in tin)
    return (rel, min(ncol, 5), 0 if area < 100 else 1 if area < 400 else 2)


def _load_cond():
    import json, os
    p = os.path.join(os.path.dirname(__file__), "order_cond.json")
    return json.load(open(p)) if os.path.exists(p) else {}


ORDER_COND = _load_cond()


def task_order(tin, tout, TRANSFORMS):
    """The learned global order, with transforms that solved verified tasks of the same kind moved to the
    front (by count in the task's bucket; back-off to buckets with the same shape relation)."""
    if not ORDER_COND:
        return TRANSFORMS
    b = task_bucket(tin, tout)
    c = dict(ORDER_COND.get(repr(b), {}))
    if sum(c.values()) < 5:
        for k, v in ORDER_COND.items():
            if k.startswith("('%s'" % b[0]):
                for n, x in v.items():
                    c[n] = c.get(n, 0) + 0.3 * x
    if not c:
        return TRANSFORMS
    rank = {n: i for i, (n, f) in enumerate(TRANSFORMS)}
    return sorted(TRANSFORMS, key=lambda t: (-c.get(t[0], 0), rank[t[0]]))


def core(tin, tout, qs, t0, budget, add, tag=""):
    from . import families
    for pri, method, preds in families.run_all(tin, tout, qs, t0, budget):
        add(pri, tag + method, preds)
    TIMES.append(round(time.process_time() - t0, 2))
    # staged search: frequent transforms deeper first, then everything at depth 2
    from .transforms import TRANSFORMS as _TF
    TRANSFORMS = task_order(tin, tout, _TF)
    stages = [(TRANSFORMS[:45], 2, 0.25), (TRANSFORMS[:20], 3, 0.25), (TRANSFORMS, 2, 0.7), (TRANSFORMS[:70], 3, 1.0)]
    found = False
    collected = []
    for si, (tf, depth, share) in enumerate(stages):
        left = budget - (time.process_time() - t0)
        if left <= 0.2:
            break
        if si == 3 and SWITCH and not found and len(tin) >= 3:
            # contextual rule selection: an indicator in the input picks one of 2-3 programs
            from .switch import switch_search
            dl = time.process_time() + left * 0.25
            newest = [t for t in _TF[-45:] if t not in TRANSFORMS[:90]]   # recent transforms have no learned rank yet
            for cost, method, preds in switch_search(tin, tout, qs, dl, TRANSFORMS[:90] + newest, search.search):
                add(30 + cost, tag + method, preds)
            left = budget - (time.process_time() - t0)
        if si == 3 and ICLPROG and not found and len(tin) >= 2 and not tag:
            # the ICL library's program search (its grid ops + ours), with its own confidence
            from .fit import fit_icl_program
            dl = time.process_time() + left * 0.3
            for pri, method, preds in fit_icl_program(tin, tout, qs, dl):
                add(pri, tag + method, preds)
            left = budget - (time.process_time() - t0)
        if si == 3 and PIECES and not found and len(tin) >= 2:
            # greedy layering of partial programs from the depth-2 stages (icecuber-style)
            from . import pieces
            dl = time.process_time() + left * 0.3
            for cost, method, preds in pieces.compose(collected, tin, tout, len(qs), dl):
                add(24 + cost, tag + method, preds)
            collected = None
            left = budget - (time.process_time() - t0)
        for cost, path, preds in search.search(tin, tout, qs, budget=max(0.3, left * share), max_depth=depth, transforms=tf,
                                               collect=collected if depth == 2 else None):
            add(10 + cost, tag + "search:" + ">".join(path), preds)
            found = True
        if found:
            break


PIECES = True
SWITCH = False   # measured: on, it cost blind set 3 two tasks and the proxy 0.2 (time taken from the depth-3 stage)
ICLPROG = False   # measured separately (candidate with it on)
TRANSPOSE = True
NORM_SHARE = 0.5
TIMES = []  # time spent in the families before the search starts (diagnostics)


PLAUSIBLE = True
SPEC = True


def _load_rel():
    import json, os
    p = os.path.join(os.path.dirname(__file__), "spec_rel.json")
    return json.load(open(p)) if os.path.exists(p) else {}


SPEC_REL = _load_rel()


def _load_prior():
    import json, os
    p = os.path.join(os.path.dirname(__file__), "prior.json")
    return json.load(open(p)) if os.path.exists(p) else {}


PRIOR = _load_prior()


def plausible(tin, tout, qs, preds):
    same_shape = all(shape(a) == shape(b) for a, b in zip(tin, tout))
    out_shapes = {shape(b) for b in tout}
    ident = any(a == b for a, b in zip(tin, tout))
    mono = any(len({v for r in b for v in r}) == 1 for b in tout)
    out_cols = {v for b in tout for r in b for v in r}
    for q, p in zip(qs, preds):
        if same_shape and shape(p) != shape(q):
            return False
        if len(out_shapes) == 1 and not same_shape and shape(p) not in out_shapes and len(tout) >= 2:
            return False
        if p == q and not ident:
            return False
        if not mono and len({v for r in p for v in r}) == 1:
            return False
        if {v for r in p for v in r} - out_cols - {v for r in q for v in r}:
            return False
    return True


def solve(demos, queries, budget=20.0, info=None):
    info = {} if info is None else info
    search.reset_memo()
    TIMES.clear()
    t0 = time.process_time()
    tin = [G(a) for a, b in demos]
    tout = [G(b) for a, b in demos]
    qs = [G(q) for q in queries]
    cands = []  # (priority, order, method, preds)

    def add(pri, method, preds):
        if preds is None or len(preds) != len(qs) or not all(ok(p) and all(0 <= v <= 9 for r in p for v in r) for p in preds):
            return
        cands.append((pri, len(cands), method, [G(p) for p in preds]))

    core(tin, tout, qs, t0, budget * 0.75, add)
    partial = list(search.PARTIAL)
    try:
        r = legacy(demos, queries)
        if r:
            add(60, r[1], r[0])
    except Exception:
        pass
    if not any(c[0] < 30 for c in cands) and time.process_time() - t0 < budget * 0.8:
        # second pass with per-pair colour normalisation, so rules can refer to "most common colour" etc.
        perms = [palette_perm(a) for a in tin]
        qperms = [palette_perm(q) for q in qs]
        ntin = [tuple(tuple(p[v] for v in r) for r in a) for a, p in zip(tin, perms)]
        ntout = [tuple(tuple(p[v] for v in r) for r in b) for b, p in zip(tout, perms)]
        nqs = [tuple(tuple(p[v] for v in r) for r in q) for q, p in zip(qs, qperms)]
        inv = [{i: v for v, i in p.items()} for p in qperms]

        def add2(pri, method, preds):
            if preds is None or len(preds) != len(qs):
                return
            try:
                den = [tuple(tuple(iv[v] for v in r) for r in z) for z, iv in zip(preds, inv)]
            except (KeyError, TypeError):
                return
            add(pri + 3, method, den)
        t1 = time.process_time()
        core(ntin, ntout, nqs, t1, (budget - (t1 - t0)) * (NORM_SHARE if TRANSPOSE else 1.0), add2, "norm:")
    if TRANSPOSE and not any(c[0] < 30 for c in cands) and time.process_time() - t0 < budget * 0.9:
        # third pass on the task flipped about the main diagonal (icecuber's augmentation): programs that
        # exist only for one direction become available for the other
        from .g import T as tr

        def add3(pri, method, preds):
            if preds is None or len(preds) != len(qs):
                return
            add(pri + 3, method, [tr(z) for z in preds])
        t1 = time.process_time()
        core([tr(a) for a in tin], [tr(b) for b in tout], [tr(q) for q in qs], t1, budget - (t1 - t0), add3, "diag:")
    for cost, path, preds in sorted(partial, key=lambda s: s[0])[:2]:
        # nothing ranks above these unless it fits every demonstration: the simplest program that fits all
        # demonstrations but one
        add(85 + cost, "partial:" + ">".join(path), preds)
    if PRIOR:
        # learned family precision (gen/learn.py prior): families whose first answers were right more often move up
        cands = [(pri + PRIOR.get(method.replace("norm:", "").replace("diag:", "").split(":")[0].split(">")[0], 0.0), o, method, preds)
                 for pri, o, method, preds in cands]
    if SPEC:
        # properties shared by every demonstration pair, checked on each candidate test answer; a violated
        # property costs more the more reliable it has been (arcsolve/spec_rel.json)
        from . import spec
        sp = spec.mine(tin, tout)
        if sp:
            new = []
            for pri, o, method, preds in cands:
                nv, bad = spec.violations(sp, qs, preds)
                cost = sum(min(8.0, 0.08 / max(SPEC_REL.get(b, 0.05), 0.01)) for b in bad)
                new.append((pri + cost, o, method + ("|spec-%d" % nv if nv else ""), preds))
            cands = new
    if PLAUSIBLE:
        # test predictions that break a regularity every demonstration shares are pushed down
        cands = [(pri + (20 if not plausible(tin, tout, qs, preds) else 0), o, method, preds) for pri, o, method, preds in cands]
    # agreement between different families is evidence: lower the priority of predictions that several
    # distinct families produce
    fams = {}
    for pri, _, method, preds in cands:
        fams.setdefault(tuple(preds), set()).add(method.replace("norm:", "").replace("diag:", "").split(":")[0].split(">")[0])
    cands = [(pri - 3 * (len(fams[tuple(preds)]) - 1), o, method, preds) for pri, o, method, preds in cands]
    cands.sort()
    if info.get("diag") is not None:  # every distinct candidate, in rank order (diagnostics only)
        seen = set()
        for pri, _, method, preds in cands:
            k = tuple(preds)
            if k not in seen:
                seen.add(k)
                info["diag"].append((pri, method, preds))
    attempts = [[] for _ in qs]
    methods = []
    for pri, _, method, preds in cands:
        for i, p in enumerate(preds):
            if p not in attempts[i] and len(attempts[i]) < 2:
                attempts[i].append(p)
        if method not in methods:
            methods.append(method)
        if all(len(a) >= 2 for a in attempts):
            break
    info["method"] = methods[0] if methods else "none"
    info["methods"] = methods[:2]
    info["t_fam"] = list(TIMES)
    return attempts
