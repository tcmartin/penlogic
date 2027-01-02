"""Sleep-time synthesis of new primitives (round 2).

Consolidation can only keep and spread programs the wake search found. Blind stream 2 showed the limit: its
recurring steps (move the largest element to the front, swap the two halves, insert a separator between
elements) are not short programs over icl's operations, so nothing was ever verified and nothing was learned.
Here the slow system searches a general *sequence grammar* over the episodes wake refused:

  permutations    out[i] = in[(a*i + b*h + c) mod n] with h = n//2 or (n+1)//2, piecewise by half
                  (rotations, reversal, swapping halves, reversing one half), riffle/de-interleave,
                  outside-in orderings
  selection       move / remove / swap the element at argmax, argmin, first, last, index k
  split & merge   split at the middle, at k from either end, at argmax / argmin; recombine as B+A, rev(A)+B,
                  A+rev(B), interleave(A, B), interleave(B, A)
  insertion       a constant between every pair (the constant is fitted per task), a function of the two
                  neighbours between every pair, a constant at the front / back, each element repeated k times
  map             element code e -> (a*e + b*i + c) [mod M], M = 26 for letters, 10 for digits, none for ints
                  (a, b, c fitted per task)
  filter          keep where a predicate over (e, i, n, previous element) holds; predicates from a small grammar
  fold / scan     adjacent-pair op, running op, reduce op (+, -, *, max, min, |a-b|)

Each candidate is tried on every refused episode through every view of its values (a list as itself, a
string's letters, a number's digits, a grid's rows, columns, or sequence of rows). Candidates are deduplicated
by observational equivalence (their outputs on all episodes' inputs). A candidate becomes a library entry only if
it solves at least MIN_EPISODES refused episodes, with leave-one-out for any fitted constant, and then it still
has to pass the replay gate like every other entry.

Specs are JSON-serialisable (the library stores them); build(spec) returns a function on sequences (tuples),
build_fitter(spec) a fitter (xs, ys) -> predictor for specs with per-task constants.
"""
import itertools
import json

MIN_EPISODES = 2
OPS2 = {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "rsub": lambda a, b: b - a, "mul": lambda a, b: a * b,
    "max": max, "min": min, "absdiff": lambda a, b: abs(a - b),
}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _code(e):
    """Element -> (code, modulus, back). Letters map to 0..25, ints to themselves."""
    if isinstance(e, str) and len(e) == 1 and "a" <= e <= "z":
        return ord(e) - 97, 26, lambda c: chr(97 + c % 26)
    if _is_int(e):
        return e, None, lambda c: c
    return None


# ---------------------------------------------------------------- fixed (parameter-free or enumerated) primitives
def _perm_affine(a, b, c, hmode):
    def f(t):
        n = len(t)
        if n < 2:
            return None
        h = n // 2 if hmode == 0 else (n + 1) // 2
        return tuple(t[(a * i + b * h + c) % n] for i in range(n))
    return f


def _halves(t, odd):
    n = len(t)
    h = n // 2
    if odd == "mid" and n % 2:
        return t[:h], t[h:h + 1], t[h + 1:]
    if odd == "first":
        h = (n + 1) // 2
    return t[:h], (), t[h:]


def _merge(A, M, B, how):
    if how == "BA":
        return B + M + A
    if how == "rA_B":
        return A[::-1] + M + B
    if how == "A_rB":
        return A + M + B[::-1]
    if how == "rA_rB":
        return A[::-1] + M + B[::-1]
    if how == "rB_rA":
        return B[::-1] + M + A[::-1]
    if how == "ilv":
        out = []
        for i in range(max(len(A), len(B))):
            if i < len(A):
                out.append(A[i])
            if i < len(B):
                out.append(B[i])
        return tuple(out) + M
    if how == "ilvBA":
        out = []
        for i in range(max(len(A), len(B))):
            if i < len(B):
                out.append(B[i])
            if i < len(A):
                out.append(A[i])
        return tuple(out) + M
    return None


def _split_at(t, where):
    n = len(t)
    if n < 2:
        return None
    if where == "argmax":
        p = max(range(n), key=lambda i: (t[i], -i))
    elif where == "argmin":
        p = min(range(n), key=lambda i: (t[i], i))
    elif isinstance(where, int):
        p = where if where >= 0 else n + where
    else:
        return None
    if not 0 < p < n:
        return None
    return t[:p], (), t[p:]


def _select(t, sel):
    n = len(t)
    if n == 0:
        return None
    try:
        if sel == "argmax":
            return max(range(n), key=lambda i: (t[i], -i))
        if sel == "argmax_last":
            return max(range(n), key=lambda i: (t[i], i))
        if sel == "argmin":
            return min(range(n), key=lambda i: (t[i], i))
        if sel == "argmin_last":
            return min(range(n), key=lambda i: (t[i], -i))
    except TypeError:
        return None
    if isinstance(sel, int):
        p = sel if sel >= 0 else n + sel
        return p if 0 <= p < n else None
    return None


def build(spec):
    """spec (dict) -> function on tuples, or None when it needs a fitted constant (see build_fitter)."""
    k = spec["k"]
    if k == "perm":
        base = _perm_affine(spec["a"], spec["b"], spec["c"], spec["h"])
        return lambda t: base(t) if isinstance(t, tuple) else None
    if k == "halves":
        def f(t):
            if not isinstance(t, tuple) or len(t) < 2:
                return None
            A, M, B = _halves(t, spec["odd"])
            return _merge(A, M, B, spec["how"])
        return f
    if k == "split":
        def f(t):
            if not isinstance(t, tuple):
                return None
            r = _split_at(t, spec["at"])
            if r is None:
                return None
            A, M, B = r
            return _merge(A, M, B, spec["how"])
        return f
    if k == "outin":
        def f(t):
            if not isinstance(t, tuple) or len(t) < 2:
                return None
            out, lo, hi = [], 0, len(t) - 1
            while lo <= hi:
                out.append(t[lo] if spec["first"] == "lo" else t[hi])
                if lo != hi:
                    out.append(t[hi] if spec["first"] == "lo" else t[lo])
                lo += 1
                hi -= 1
            return tuple(out)
        return f
    if k == "deilv":
        return lambda t: (t[::2] + t[1::2] if spec["order"] == "eo" else t[1::2] + t[::2]) if isinstance(t, tuple) and len(t) > 2 else None
    if k == "move":
        def f(t):
            if not isinstance(t, tuple) or len(t) < 2:
                return None
            p = _select(t, spec["sel"])
            if p is None:
                return None
            rest = t[:p] + t[p + 1:]
            d = spec["to"]
            if d == "front":
                return (t[p],) + rest
            if d == "back":
                return rest + (t[p],)
            return None
        return f
    if k == "remove":
        def f(t):
            if not isinstance(t, tuple) or len(t) < 2:
                return None
            p = _select(t, spec["sel"])
            return None if p is None else t[:p] + t[p + 1:]
        return f
    if k == "swap":
        def f(t):
            if not isinstance(t, tuple) or len(t) < 2:
                return None
            p, q = _select(t, spec["s1"]), _select(t, spec["s2"])
            if p is None or q is None or p == q:
                return None
            l = list(t)
            l[p], l[q] = l[q], l[p]
            return tuple(l)
        return f
    if k == "between":  # insert f(neighbours) between every pair
        op = OPS2.get(spec["op"]) if spec["op"] not in ("left", "right") else None

        def f(t):
            if not isinstance(t, tuple) or len(t) < 2:
                return None
            out = [t[0]]
            for a, b in zip(t, t[1:]):
                if spec["op"] == "left":
                    m = a
                elif spec["op"] == "right":
                    m = b
                else:
                    if not (_is_int(a) and _is_int(b)):
                        return None
                    m = op(a, b)
                out += [m, b]
            return tuple(out)
        return f
    if k == "repeat":
        return lambda t: tuple(e for e in t for _ in range(spec["n"])) if isinstance(t, tuple) and t else None
    if k == "repeat_by_pos":
        return lambda t: tuple(e for i, e in enumerate(t) for _ in range(i + spec["off"])) if isinstance(t, tuple) and t else None
    if k == "pairwise":
        op = OPS2[spec["op"]]
        return lambda t: tuple(op(a, b) for a, b in zip(t, t[1:])) if isinstance(t, tuple) and len(t) > 1 and all(_is_int(e) for e in t) else None
    if k == "scan":
        op = OPS2[spec["op"]]

        def f(t):
            if not isinstance(t, tuple) or not t or not all(_is_int(e) for e in t):
                return None
            s = t if spec["dir"] == "fwd" else t[::-1]
            out, acc = [], None
            for e in s:
                acc = e if acc is None else op(acc, e)
                out.append(acc)
            return tuple(out) if spec["dir"] == "fwd" else tuple(out[::-1])
        return f
    if k == "reduce":
        op = OPS2[spec["op"]]

        def f(t):
            if not isinstance(t, tuple) or not t or not all(_is_int(e) for e in t):
                return None
            acc = t[0]
            for e in t[1:]:
                acc = op(acc, e)
            return acc
        return f
    if k == "filter":
        pred = _pred(spec)
        return lambda t: (lambda r: r if r is not None else None)(_filter(t, pred)) if isinstance(t, tuple) else None
    if k == "chain":
        fs = [build(s) for s in spec["steps"]]
        if any(f is None for f in fs):
            return None

        def f(t):
            for g in fs:
                t = g(t)
                if t is None:
                    return None
            return t
        return f
    if k in HIGHER:
        return HIGHER[k](spec)
    return None  # fitted kinds: see build_fitter


def _filter(t, pred):
    out = []
    for i, e in enumerate(t):
        try:
            ok = pred(e, i, len(t), t[i - 1] if i else None, t)
        except Exception:
            return None
        if ok:
            out.append(e)
    return tuple(out)


VOWELS = set("aeiou")


def _pred(spec):
    p = spec["p"]
    if p == "vowel":
        return lambda e, i, n, prev, t: isinstance(e, str) and e in VOWELS
    if p == "consonant":
        return lambda e, i, n, prev, t: isinstance(e, str) and e.isalpha() and e not in VOWELS
    if p == "neq_prev":
        return lambda e, i, n, prev, t: i == 0 or e != prev
    if p == "gt_prev":
        return lambda e, i, n, prev, t: i == 0 or e > prev
    if p == "lt_prev":
        return lambda e, i, n, prev, t: i == 0 or e < prev
    if p == "gt_first":
        return lambda e, i, n, prev, t: e > t[0]
    if p == "lt_last":
        return lambda e, i, n, prev, t: e < t[-1]
    if p == "unique_in_seq":
        return lambda e, i, n, prev, t: t.count(e) == 1
    if p == "repeated_in_seq":
        return lambda e, i, n, prev, t: t.count(e) > 1
    if p == "idx_mod":
        return lambda e, i, n, prev, t: i % spec["m"] == spec["r"]
    if p == "idx_not_mod":
        return lambda e, i, n, prev, t: i % spec["m"] != spec["r"]
    if p == "not_ends":
        return lambda e, i, n, prev, t: 0 < i < n - 1
    if p == "gt_mean":
        return lambda e, i, n, prev, t: e > sum(t) / n
    if p == "lt_mean":
        return lambda e, i, n, prev, t: e < sum(t) / n
    if p == "key_eq":
        kf = _key(spec["key"])
        return lambda e, i, n, prev, t: kf(e, t) == spec["v"]
    if p == "is_max_so_far":
        return lambda e, i, n, prev, t: all(e > x for x in t[:i])
    return lambda e, i, n, prev, t: False


# ---------------------------------------------------------------- primitives with a per-task constant (fitters)
def _apply_fitted(spec, t, c):
    k = spec["k"]
    if not isinstance(t, tuple):
        return None
    if k == "sep":  # insert constant c between every pair
        if len(t) < 2:
            return None
        out = [t[0]]
        for e in t[1:]:
            out += [c, e]
        return tuple(out)
    if k == "pad":  # constant at the front / back / both
        return {"front": (c,) + t, "back": t + (c,), "both": (c,) + t + (c,)}[spec["where"]]
    if k == "mapcode":  # e -> (a*e + b*i + c0) [mod M]
        a, b, c0 = c
        out = []
        for i, e in enumerate(t):
            r = _code(e)
            if r is None:
                return None
            code, M, back = r
            v = a * code + b * i + c0
            if spec.get("mod") and M is None:
                M = spec["mod"]
            out.append(back(v % M) if M else back(v))
        return tuple(out)
    if k == "cmp_filter":  # keep elements e (op) c
        op = spec["op"]
        try:
            return tuple(e for e in t if (e > c if op == "gt" else e < c if op == "lt" else e != c if op == "ne" else e == c))
        except TypeError:
            return None
    if k == "replace_sel":  # element at a selected position becomes c
        p = _select(t, spec["sel"])
        if p is None:
            return None
        l = list(t)
        l[p] = c
        return tuple(l)
    return None


def _const_candidates(spec, xs, ys):
    """Possible constants, read off the examples (never a free search over large ranges). ys are the outputs seen
    as sequences (the view applied to them) when possible."""
    k = spec["k"]
    if k in ("sep", "pad", "replace_sel"):
        cands = set()
        for y in ys:
            if isinstance(y, (tuple, str)):
                cands.update(y)
        return sorted(cands, key=repr)[:40]
    if k == "cmp_filter":
        cands = set()
        for x in xs:
            if isinstance(x, tuple):
                cands.update(x)
        return sorted(cands, key=repr)[:40]
    if k == "mapcode":
        return [(a, b, c) for a in (1, -1, 2, 3) for b in (-2, -1, 0, 1, 2) for c in range(-3, 4) if (a, b, c) != (1, 0, 0)]
    return []


def fit_const(spec, xs, ys):
    """The constants consistent with every (x, y) pair (xs, ys already seen as sequences)."""
    ok = []
    for c in _const_candidates(spec, xs, ys):
        if all(_apply_fitted(spec, x, c) == y for x, y in zip(xs, ys)):
            ok.append(c)
    return ok


def build_fitter(spec):
    """Fitter (icl format: fit(xs, ys) -> predictor or None) for a spec with a per-task constant; the constant
    must be unique given the examples."""
    def fit(xs, ys):
        xs = [tuple(x) if isinstance(x, (list, tuple)) else x for x in xs]
        ok = fit_const(spec, xs, list(ys))
        if len(ok) != 1:
            return None
        c = ok[0]
        return lambda q: _apply_fitted(spec, q if not isinstance(q, list) else tuple(q), c)
    return fit


FITTED_KINDS = {"sep", "pad", "mapcode", "cmp_filter", "replace_sel"}


def is_fitted(spec):
    return spec["k"] in FITTED_KINDS


# ---------------------------------------------------------------- the grammar
def grammar():
    """All specs (fixed and fitted), about 600."""
    G = []
    for a in (1, -1, 2):
        for b in (0, 1, -1):
            for c in range(-2, 3):
                for h in (0, 1):
                    if b == 0 and h == 1:
                        continue
                    G.append({"k": "perm", "a": a, "b": b, "c": c, "h": h})
    for odd in ("mid", "first", "last"):
        for how in ("BA", "rA_B", "A_rB", "rA_rB", "rB_rA", "ilv", "ilvBA"):
            G.append({"k": "halves", "odd": odd, "how": how})
    for at in ("argmax", "argmin", 1, 2, 3, -1, -2, -3):
        for how in ("BA", "rA_B", "A_rB", "rA_rB", "ilv"):
            G.append({"k": "split", "at": at, "how": how})
    G += [{"k": "outin", "first": f} for f in ("lo", "hi")]
    G += [{"k": "deilv", "order": o} for o in ("eo", "oe")]
    sels = ["argmax", "argmax_last", "argmin", "argmin_last", 0, 1, 2, -1, -2]
    for sel in sels:
        for to in ("front", "back"):
            G.append({"k": "move", "sel": sel, "to": to})
        G.append({"k": "remove", "sel": sel})
    for s1, s2 in itertools.combinations(sels, 2):
        G.append({"k": "swap", "s1": s1, "s2": s2})
    G += [{"k": "between", "op": op} for op in list(OPS2) + ["left", "right"]]
    G += [{"k": "repeat", "n": n} for n in (2, 3)]
    G += [{"k": "repeat_by_pos", "off": o} for o in (0, 1)]
    G += [{"k": "pairwise", "op": op} for op in OPS2]
    G += [{"k": "scan", "op": op, "dir": d} for op in ("add", "mul", "max", "min", "sub") for d in ("fwd", "bwd")]
    G += [{"k": "reduce", "op": op} for op in OPS2]
    preds = ["vowel", "consonant", "neq_prev", "gt_prev", "lt_prev", "gt_first", "lt_last", "unique_in_seq",
             "repeated_in_seq", "not_ends", "gt_mean", "lt_mean", "is_max_so_far"]
    G += [{"k": "filter", "p": p} for p in preds]
    G += [{"k": "filter", "p": p, "m": m, "r": r} for p in ("idx_mod", "idx_not_mod") for m in (2, 3) for r in range(m)]
    # fitted
    G += [{"k": "sep"}]
    G += [{"k": "pad", "where": w} for w in ("front", "back", "both")]
    G += [{"k": "mapcode", "mod": m} for m in (None, 10)]
    G += [{"k": "cmp_filter", "op": op} for op in ("gt", "lt", "ne", "eq")]
    G += [{"k": "replace_sel", "sel": s} for s in ("argmax", "argmin", 0, -1)]
    return G


# ---------------------------------------------------------------- views: how a domain value is seen as a sequence
def views():
    """name -> (to_seq, back, target kind). back(None) never called; back may return None."""
    from .library import _digits, _from_digits, _chars, _from_chars, _valid_grid

    def grid_rows(g):
        return tuple(g) if isinstance(g, tuple) and g and all(isinstance(r, tuple) for r in g) else None

    def back_grid(v):
        return v if _valid_grid(v) else None

    return {
        "list": (lambda v: v if isinstance(v, tuple) and all(not isinstance(e, tuple) for e in v) else None, lambda v: v, "list"),
        "str.chars": (_chars, _from_chars, "str"),
        "int.digits": (_digits, _from_digits, "int"),
        "grid.seq": (grid_rows, back_grid, "grid"),
    }


def _norm(v):
    from .engine import freeze
    return freeze(v)


def synthesize(episodes, min_episodes=MIN_EPISODES, time_budget=None, log=None, extra=()):
    """episodes: list of dicts with "examples" [[x, y], ...] (refused by wake). Returns a list of
    (spec, view, [episode indices solved]) with at least min_episodes episodes each, best (most episodes) first.
    Grid row-wise / column-wise application comes later through the library's carriers, not here."""
    import time
    t0 = time.time()
    V = views()
    G = grammar() + list(extra)
    found = {}
    for ei, ep in enumerate(episodes):
        ex = [(_norm(x), _norm(y)) for x, y in ep["examples"]]
        if len(ex) < 3:
            continue
        for vname, (to, back, tk) in V.items():
            xs = [to(x) for x, _ in ex]
            if any(x is None for x in xs):
                continue
            ys = [y for _, y in ex]
            for spec in G:
                if time_budget and time.time() - t0 > time_budget:
                    break
                key = json.dumps(spec, sort_keys=True)
                if is_fitted(spec):
                    ok = _solves_fitted(spec, xs, ys, back, [to(y) for y in ys])
                else:
                    f = build(spec)
                    ok = f is not None and _solves(f, xs, ys, back)
                if ok:
                    found.setdefault((key, vname), set()).add(ei)
    out = []
    for (key, vname), eps in found.items():
        if len(eps) >= min_episodes:
            out.append((json.loads(key), vname, sorted(eps)))
    # observational equivalence across the found set: keep one spec per (view, solved-episode set, outputs)
    out.sort(key=lambda t: (-len(t[2]), _spec_cost(t[0])))
    uniq, seen = [], set()
    for spec, vname, eps in out:
        sig = (vname, tuple(eps))
        if sig in seen:
            continue
        seen.add(sig)
        uniq.append((spec, vname, eps))
    if log:
        log(f"synth: {len(episodes)} refused episodes, {len(G)} specs x {len(V)} views, {len(found)} fits, "
            f"{len(uniq)} candidates solving >= {min_episodes} episodes, {time.time() - t0:.1f}s")
    return uniq


def _spec_cost(spec):
    return (1 if is_fitted(spec) else 0, len(json.dumps(spec)))


def _solves(f, xs, ys, back):
    for x, y in zip(xs, ys):
        try:
            r = f(x)
        except Exception:
            return False
        if r is None:
            return False
        r = back(_norm(r))
        if r is None or r != y:
            return False
    return True


def _solves_fitted(spec, xs, ys, back, ys_view):
    """A unique constant fits all examples, and leave-one-out: the constant fitted without example i predicts i."""
    yv = [y for y in ys_view if y is not None]

    def ok_with(idx):
        cands = []
        for c in _const_candidates(spec, xs, [yv[j] for j in idx if j < len(yv)] if len(yv) == len(ys) else yv):
            good = True
            for j in idx:
                r = _apply_fitted(spec, xs[j], c)
                if r is None or back(_norm(r)) != ys[j]:
                    good = False
                    break
            if good:
                cands.append(c)
        return cands
    allc = ok_with(range(len(xs)))
    if len(allc) != 1:
        return False
    for i in range(len(xs)):
        c = ok_with([j for j in range(len(xs)) if j != i])
        if len(c) != 1:
            return False
    return True


# ================================================================ round 3: the grammar grows itself
# Higher-order combinators take *arguments* that are themselves grammar specs, icl ops, library entries or earlier
# accepted extensions. Each sleep proposes combinator instances over the current argument pool (composition), plus
# one-argument variants of every spec it accepted before (anti-unification: keep the rest, free one slot), and
# keeps only those that solve >= 2 refused episodes under leave-one-out and then pass the replay gate. Accepted
# specs are appended to library/grammar.jsonl and become arguments in later sleeps, so the grammar deepens with use.
#
#   sortby(key, desc)            stable sort by a key
#   groupby(key, order)          equal-key elements brought together; groups by first appearance or key order
#   select_apply(pred, f)        apply a sequence function f to the subsequence where pred holds; other positions fixed
#   blocks(n, f)                 apply f to consecutive blocks of n
#   pairs(rel)                   number of pairs i < j with rel(t[i], t[j])
#   mapfold(g, fold)             map an element function g, then fold
#   mapseq(g)                    map an element function g
#   then(f, g)                   g after f (two sequence functions)
# Element keys / functions g: value, count in the sequence, first index, parity, letter code, vowel flag, digit
# sum, and every one-argument integer op of icl's registry whose name starts with num: (square, factorial, ...).

RESOLVE = {}   # name -> callable, filled by the caller: icl ops ("list:reverse") and library entries ("lib:L5")


def _key(name):
    if name == "value":
        return lambda e, t: e
    if name == "count":
        return lambda e, t: t.count(e)
    if name == "neg_count":
        return lambda e, t: -t.count(e)
    if name == "first_index":
        return lambda e, t: t.index(e)
    if name == "parity":
        return lambda e, t: e % 2 if _is_int(e) else None
    if name == "code":
        return lambda e, t: (_code(e) or (None,))[0]
    if name == "is_vowel":
        return lambda e, t: int(isinstance(e, str) and e in VOWELS)
    if name == "digitsum":
        return lambda e, t: sum(int(c) for c in str(abs(e))) if _is_int(e) else None
    if name.startswith("op:"):
        fn = RESOLVE.get(name[3:])
        return (lambda e, t: fn(e)) if fn else None
    return None


def _keyfn(spec_key):
    """A key is a name or a list of names (lexicographic)."""
    names = spec_key if isinstance(spec_key, list) else [spec_key]
    fs = [_key(n) for n in names]
    if any(f is None for f in fs):
        return None

    def kf(e, t):
        vals = tuple(f(e, t) for f in fs)
        if any(v is None for v in vals):
            raise ValueError
        return vals
    return kf


def _seqfn(arg):
    """A sequence-function argument: a grammar spec (dict) or a resolvable name (str)."""
    if isinstance(arg, dict):
        return build(arg)
    if isinstance(arg, str):
        return RESOLVE.get(arg)
    return None


def _h_sortby(spec):
    kf = _keyfn(spec["key"])
    if kf is None:
        return None

    def f(t):
        if not isinstance(t, tuple) or len(t) < 2:
            return None
        try:
            return tuple(sorted(t, key=lambda e: kf(e, t), reverse=spec.get("desc", False)))
        except Exception:
            return None
    return f


def _h_groupby(spec):
    kf = _keyfn(spec["key"])
    if kf is None:
        return None

    def f(t):
        if not isinstance(t, tuple) or len(t) < 2:
            return None
        try:
            groups = {}
            for e in t:
                groups.setdefault(kf(e, t), []).append(e)
            keys = list(groups)
            if spec["order"] == "key_asc":
                keys = sorted(keys)
            elif spec["order"] == "key_desc":
                keys = sorted(keys, reverse=True)
            return tuple(e for k in keys for e in groups[k])
        except Exception:
            return None
    return f


def _h_select_apply(spec):
    pred = _pred(spec["pred"])
    g = _seqfn(spec["f"])
    if g is None:
        return None

    def f(t):
        if not isinstance(t, tuple) or len(t) < 2:
            return None
        try:
            idx = [i for i, e in enumerate(t) if pred(e, i, len(t), t[i - 1] if i else None, t)]
        except Exception:
            return None
        if len(idx) < 2 or len(idx) == len(t):
            return None
        sub = g(tuple(t[i] for i in idx))
        if not isinstance(sub, tuple) or len(sub) != len(idx):
            return None
        out = list(t)
        for i, v in zip(idx, sub):
            out[i] = v
        return tuple(out)
    return f


def _h_blocks(spec):
    g = _seqfn(spec["f"])
    n = spec["n"]
    if g is None:
        return None

    def f(t):
        if not isinstance(t, tuple) or len(t) <= n:
            return None
        out = []
        for i in range(0, len(t), n):
            b = t[i:i + n]
            r = g(b) if len(b) > 1 else b
            if not isinstance(r, tuple):
                return None
            out.extend(r)
        return tuple(out)
    return f


REL = {"gt": lambda a, b: a > b, "lt": lambda a, b: a < b, "eq": lambda a, b: a == b}


def _h_pairs(spec):
    rel = REL[spec["rel"]]

    def f(t):
        if not isinstance(t, tuple) or len(t) < 2:
            return None
        try:
            return sum(1 for i in range(len(t)) for j in range(i + 1, len(t)) if rel(t[i], t[j]))
        except Exception:
            return None
    return f


def _h_mapseq(spec):
    kf = _key(spec["g"])
    if kf is None:
        return None

    def f(t):
        if not isinstance(t, tuple) or not t:
            return None
        try:
            out = tuple(kf(e, t) for e in t)
        except Exception:
            return None
        return None if any(v is None or not _is_int(v) for v in out) else out
    return f


def _h_mapfold(spec):
    m = _h_mapseq({"g": spec["g"]})
    red = build({"k": "reduce", "op": spec["fold"]})
    if m is None:
        return None

    def f(t):
        v = m(t)
        return None if v is None else red(v)
    return f


def _h_then(spec):
    a, b = _seqfn(spec["f"]), _seqfn(spec["g"])
    if a is None or b is None:
        return None

    def f(t):
        v = a(t)
        if v is None:
            return None
        v = _norm(v)
        return b(v) if isinstance(v, tuple) else None
    return f


HIGHER = {"sortby": _h_sortby, "groupby": _h_groupby, "select_apply": _h_select_apply, "blocks": _h_blocks,
          "pairs": _h_pairs, "mapseq": _h_mapseq, "mapfold": _h_mapfold, "then": _h_then}

BASIC_KEYS = ["value", "count", "neg_count", "first_index", "parity", "code", "is_vowel", "digitsum"]
PRED_ARGS = [{"k": "filter", "p": p} for p in ("vowel", "consonant", "gt_mean", "lt_mean", "unique_in_seq",
                                               "repeated_in_seq", "not_ends", "is_max_so_far")] + \
            [{"k": "filter", "p": p, "m": m, "r": r} for p in ("idx_mod",) for m in (2, 3) for r in range(m)] + \
            [{"k": "filter", "p": "key_eq", "key": "parity", "v": v} for v in (0, 1)]


def seq_args(base_names=(), lib_names=(), accepted=()):
    """Sequence-function arguments for combinators: length-preserving grammar specs, icl list ops, library
    entries, and specs accepted by earlier sleeps."""
    args = [{"k": "perm", "a": a, "b": 0, "c": c, "h": 0} for a in (1, -1) for c in (-1, 0, 1) if (a, c) != (1, 0)]
    args += [{"k": "halves", "odd": "mid", "how": h} for h in ("BA", "rA_rB")]
    args += [{"k": "outin", "first": "lo"}, {"k": "deilv", "order": "eo"},
             {"k": "move", "sel": "argmax", "to": "front"}, {"k": "move", "sel": "argmin", "to": "front"},
             {"k": "swap", "s1": 0, "s2": -1}]
    args += [{"k": "sortby", "key": "value", "desc": d} for d in (False, True)]
    args += list(base_names) + list(lib_names) + [a for a in accepted if isinstance(a, dict)]
    return args


def element_ops(base_names=()):
    return BASIC_KEYS + ["op:" + n for n in base_names]


def proposals(base_list_ops=(), base_int_ops=(), lib_names=(), accepted=()):
    """Combinator instances over the current argument pool, plus one-slot variants of accepted specs."""
    F = seq_args(base_list_ops, lib_names, accepted)
    G = element_ops(base_int_ops)
    P = []
    for key in BASIC_KEYS + [[k, "first_index"] for k in ("neg_count", "count", "value", "code", "parity")]:
        for d in (False, True):
            P.append({"k": "sortby", "key": key, "desc": d})
        for order in ("first", "key_asc", "key_desc"):
            P.append({"k": "groupby", "key": key, "order": order})
    for pred in PRED_ARGS:
        for f in F:
            P.append({"k": "select_apply", "pred": pred, "f": f})
    for n in (2, 3, 4):
        for f in F:
            P.append({"k": "blocks", "n": n, "f": f})
    P += [{"k": "pairs", "rel": r} for r in REL]
    for g in G:
        P.append({"k": "mapseq", "g": g})
        for fold in ("add", "mul", "max", "min"):
            P.append({"k": "mapfold", "g": g, "fold": fold})
    # anti-unification: for each accepted spec, free one slot at a time and refill it from the same role's pool
    for a in accepted:
        if not isinstance(a, dict):
            continue
        for slot, pool in (("f", F), ("pred", PRED_ARGS), ("g", G), ("key", BASIC_KEYS)):
            if slot in a:
                for v in pool:
                    if v != a[slot]:
                        b = dict(a)
                        b[slot] = v
                        P.append(b)
        # composition depth grows: accepted spec followed by / preceded by each sequence function
        for f in F[:40]:
            P.append({"k": "then", "f": a, "g": f})
            P.append({"k": "then", "f": f, "g": a})
    seen, out = set(), []
    for p in P:
        key = json.dumps(p, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out
