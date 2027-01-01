"""Breadth-first composition search over whole-grid transforms, with output dedup and a final colour map."""
import time
from .g import shape, ok
from .transforms import TRANSFORMS, PH


def color_map(pred, tgt, mp):
    """Extend mapping mp so that mp(pred) == tgt cellwise. Returns new dict or None."""
    if shape(pred) != shape(tgt):
        return None
    mp = dict(mp)
    for r, s in zip(pred, tgt):
        for a, b in zip(r, s):
            c = mp.get(a)
            if c is None:
                mp[a] = b
            elif c != b:
                return None
    return mp


def fits(preds, targets):
    mp = {}
    for p, t in zip(preds, targets):
        mp = color_map(p, t, mp)
        if mp is None:
            return None
    return mp


def apply_map(g, mp):
    out = tuple(tuple(mp.get(v, v) for v in r) for r in g)
    if any(v > 9 for r in out for v in r):
        return None
    return out


def map_cost(mp):
    return sum(1 for a, b in mp.items() if a != b)


LOO_PENALTY = 1.5


def loo_ok(states, targets):
    """Leave-one-demo-out check of the colour map: fitted without demonstration j, it must still
    reproduce demonstration j (colours outside the map stay as they are)."""
    for j in range(len(states)):
        mp = fits([s for i, s in enumerate(states) if i != j], [t for i, t in enumerate(targets) if i != j])
        if mp is None:
            return False
        z = apply_map(states[j], mp)
        if z != targets[j]:
            return False
    return True


STATS = {"nodes": 0}
PARTIAL = []  # programs that fit all demonstrations but one (reset per task)
MEMO = {}


KEEP = {}  # per task: transform name -> [calls, shape always kept so far, shape always changed so far]


def reset_memo():
    KEEP.clear()
    MEMO.clear()
    PARTIAL.clear()


def _apply(name, f, g):
    k = (name, g)
    r = MEMO.get(k, MEMO)
    if r is MEMO:
        try:
            r = f(g)
        except Exception:
            r = None
        if r is not None:
            st = KEEP.get(name)
            if st is None:
                st = KEEP[name] = [0, True, True]
            st[0] += 1
            same = len(r) == len(g) and len(r[0]) == len(g[0])
            if not same:
                st[1] = False
            else:
                st[2] = False
        if len(MEMO) > 20000:
            MEMO.clear()
        MEMO[k] = r
    return r
CHILD_ORDER = None  # optional: function(last_transform_name, transforms) -> reordered transforms


def _load_value():
    import json, os
    p = os.path.join(os.path.dirname(__file__), "value.json")
    return json.load(open(p)) if os.path.exists(p) else {}


VALUE = _load_value()   # learned by gen/td_value.py: feature key -> value of a partial program
TRAIN_EQUIV = True      # observational equivalence on the train inputs only (dynamic programming)


def phi(state, train_out, n, last):
    """Coarse features of a partial program's train outputs relative to the targets."""
    shp = all(shape(z) == shape(t) for z, t in zip(state[:n], train_out))
    if shp:
        tot = eq = 0
        for z, t in zip(state[:n], train_out):
            for rz, rt in zip(z, t):
                for a, b in zip(rz, rt):
                    tot += 1
                    eq += a == b
        fr = eq / max(1, tot)
        eqb = 0 if fr < 0.5 else 1 if fr < 0.8 else 2 if fr < 0.95 else 3 if fr < 1 else 4
    else:
        eqb = -1
    need = {v for t in train_out for r in t for v in r}
    have = {v for z in state[:n] for r in z for v in r}
    cs = int(need <= have)
    return (int(shp), eqb, cs, last)


def value_of(key):
    v = VALUE.get(repr(key))
    if v is None:
        v = VALUE.get(repr(key[:3]), 0.0)
    return v


def search(train_in, train_out, test_in, budget=8.0, max_depth=3, transforms=None, max_solutions=6, collect=None,
           record=None):
    """Returns list of (cost, path, test_predictions)."""
    t0 = time.process_time()
    TF = transforms or TRANSFORMS
    STATS["nodes"] = 0
    n = len(train_in)
    inputs = tuple(train_in) + tuple(test_in)
    sols = []
    seen = {inputs}
    seen_train = {inputs[:n]}
    frontier = [((), inputs)]
    tgt0 = train_out[0]
    shp0 = shape(tgt0)
    tshapes = [shape(t) for t in train_out]
    if collect is not None and len(collect) < 5000 and all(shape(a) == s for a, s in zip(inputs, tshapes)):
        collect.append(((), inputs))

    def check(path, state):
        mp = fits(state[:n], train_out)
        if mp is None:
            # icecuber-style fallback: a program that explains all but one demonstration (n >= 3)
            if n >= 3 and len(PARTIAL) < 4:
                for j in range(n):
                    mj = fits([z for i, z in enumerate(state[:n]) if i != j], [t for i, t in enumerate(train_out) if i != j])
                    if mj is not None:
                        preds = [apply_map(g, mj) for g in state[n:]]
                        if all(z is not None for z in preds):
                            PARTIAL.append((len(path) + 0.5 * map_cost(mj), path, preds))
                        break
            return False
        preds = []
        for g in state[n:]:
            z = apply_map(g, mp)
            if z is None:
                return False
            preds.append(z)
        # colour maps that send many colours somewhere else are suspicious; prefer identity
        cost = len(path) + 0.5 * map_cost(mp)
        if n >= 2 and not loo_ok(state[:n], train_out):
            cost += LOO_PENALTY
        sols.append((cost, path, preds))
        return True

    # depth 0: identity with colour map
    check((), inputs)
    for depth in range(1, max_depth + 1):
        nxt = []
        last = depth == max_depth
        for path, state in frontier:
            if record is not None:
                record.append((path, "expanded"))
            order = CHILD_ORDER(path[-1], TF) if (CHILD_ORDER and path) else TF
            wrong0 = shape(state[0]) != shp0
            for name, f in order:
                STATS["nodes"] += 1
                if time.process_time() - t0 > budget:
                    return sorted(sols, key=lambda s: s[0])
                if last:
                    # a transform that has kept the grid shape on every call so far cannot reach the
                    # target shape from a parent of the wrong shape (and one that has always changed it
                    # cannot keep a parent of the right shape): skip it at the last level
                    st = KEEP.get(name)
                    if st is not None and st[0] >= 8 and (st[1] if wrong0 else st[2]):
                        continue
                z0 = _apply(name, f, state[0])
                if z0 is None or not ok(z0):
                    continue
                cand = shape(z0) == shp0 and color_map(z0, tgt0, {}) is not None
                if not cand and last:
                    continue
                new = [z0]
                good = True
                for g in state[1:]:
                    z = _apply(name, f, g)
                    if z is None or not ok(z):
                        good = False
                        break
                    new.append(z)
                if not good:
                    continue
                new = tuple(new)
                if new in seen:
                    continue
                seen.add(new)
                dup = False
                if TRAIN_EQUIV:
                    # dynamic programming over grid states: one partial program per distinct output on the
                    # train inputs is expanded further; a duplicate may still be checked as a solution (its
                    # test outputs can differ), but it is not expanded
                    k = new[:n]
                    if k in seen_train:
                        dup = True
                    else:
                        seen_train.add(k)
                if collect is not None and len(collect) < 5000 and shape(z0) == shp0 and all(shape(z) == s for z, s in zip(new[1:n], tshapes[1:])):
                    collect.append((path + (name,), new))
                p = path + (name,)
                if cand and check(p, new):
                    if "first" not in STATS:
                        STATS["first"] = STATS["nodes"]
                    if len(sols) >= max_solutions:
                        return sorted(sols, key=lambda s: s[0])
                if not last and not dup:
                    nxt.append((p, new))
        if VALUE or record is not None:
            keyed = [(phi(st, train_out, n, pth[-1]), pth, st) for pth, st in nxt]
            if record is not None:
                record.extend((pth, k) for k, pth, st in keyed)
            if VALUE:
                keyed.sort(key=lambda x: -value_of(x[0]))
            nxt = [(pth, st) for k, pth, st in keyed]
        frontier = nxt
        if sols and depth >= 1:
            # stop after the first depth with a solution, but finish quickly
            break
    return sorted(sols, key=lambda s: s[0])
