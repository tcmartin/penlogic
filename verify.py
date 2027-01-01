"""Checking candidates without hidden tests.

1. Inputs: typed random inputs shaped like the prompt's examples (gen.py),
   plus shuffled and scaled copies for pair properties, plus small-domain
   exhaustive inputs.
2. Behaviour: every candidate runs on every input in one sandboxed process
   (behave_run.py). The result is a signature: one output repr per input.
3. Properties: checks a correct program is expected to pass, evaluated on the
   outputs (permutation of an argument, sorted, same length, subset, member,
   non-negative, bounds, idempotent, order-invariant, homogeneous degree k,
   monotone, non-constant, output type). Which properties a task needs is
   predicted from its words (specs.py); here we only measure them.
4. Clusters: candidates with identical signatures form one cluster.
"""
import ast
import json
import math
import os
import random
import subprocess
import tempfile

import gen
import sandbox

HERE = os.path.dirname(os.path.abspath(__file__))
SAFE = {"__builtins__": {}, "set": set, "frozenset": frozenset, "float": float, "inf": float("inf"),
        "nan": float("nan")}

# ------------------------------------------------------------------ inputs


class Inputs:
    """base inputs + derived ones; pairs link a derived input to its base."""

    def __init__(self, args, pairs, nbase):
        self.args = args
        self.pairs = pairs      # (kind, base_idx, derived_idx, info)
        self.nbase = nbase


def _shuffled(v, rng):
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        lst = list(v)
        for _ in range(4):
            rng.shuffle(lst)
            if lst != list(v):
                break
        return type(v)(lst)
    if isinstance(v, str) and len(v) >= 2:
        lst = list(v)
        rng.shuffle(lst)
        return "".join(lst)
    return None


def make_inputs(examples, n=36, seed=0):
    if not examples:
        return Inputs([], [], 0)
    base = [tuple(e.args) for e in examples] + gen.generate(examples, n, seed=seed)
    rng = random.Random(seed + 11)
    args = list(base)
    pairs = []
    nb = len(base)
    # shuffled copies of each sequence argument (order invariance)
    seqpos = [i for i, a in enumerate(examples[0].args) if isinstance(a, (list, tuple, str))]
    for i in seqpos:
        cnt = 0
        for b in range(nb):
            if cnt >= 6:
                break
            a = list(args[b])
            if i >= len(a):
                continue
            s = _shuffled(a[i], rng)
            if s is None:
                continue
            a[i] = s
            pairs.append(("shuf", b, len(args), i))
            args.append(tuple(a))
            cnt += 1
    # one-element changes of the longest sequence argument: does the output depend on
    # every position, or only on a few (a sign of a coincidental fit like arg0[2])?
    cnt = 0
    for b in range(nb):
        if cnt >= 8:
            break
        a = list(args[b])
        cands_i = [i for i in seqpos if i < len(a) and isinstance(a[i], (list, tuple, str)) and len(a[i]) >= 3]
        if not cands_i:
            continue
        i = max(cands_i, key=lambda k: len(a[k]))
        seq = list(a[i])
        j = rng.randrange(len(seq))
        old = seq[j]
        if type(old) is int:
            new = old + rng.choice([7, -5, 13, 1])
        elif type(old) is float:
            new = old + 2.5
        elif type(old) is str:
            new = (chr(ord(old[0]) + 1) + old[1:]) if old else "q"
        elif isinstance(old, (list, tuple)) and old and type(old[0]) is int:
            new = type(old)([old[0] + 3] + list(old[1:]))
        else:
            continue
        seq[j] = new
        a[i] = "".join(seq) if isinstance(args[b][i], str) else type(args[b][i])(seq)
        pairs.append(("pos", b, len(args), i))
        args.append(tuple(a))
        cnt += 1
    # scaled copies (all numeric args times 2): homogeneity
    ex0 = examples[0].args
    if ex0 and all(type(a) in (int, float) for a in ex0):
        cnt = 0
        for b in range(nb):
            if cnt >= 6:
                break
            a = args[b]
            if any(abs(x) > 10 ** 6 for x in a) or all(x == 0 for x in a):
                continue
            pairs.append(("scale", b, len(args), 2))
            args.append(tuple(x * 2 for x in a))
            cnt += 1
    return Inputs(args, pairs, nb)


# ------------------------------------------------------------------ behaviour


def run_behaviour(name, codes, inputs, idem=False, secs=0.25, total=None, prefix=""):
    """List (per candidate) of (outs, again) where outs are repr strings."""
    if not codes:
        return []
    try:
        ins = [repr(tuple(a)) for a in inputs.args]
        for s in ins:
            eval(s, dict(SAFE))
    except Exception:
        return [(["!LOAD"], None)] * len(codes)
    total = total or min(60, 4 + 0.5 * len(codes))
    job = json.dumps({"cands": [prefix + c for c in codes], "name": name, "inputs": ins, "idem": idem,
                      "secs": secs, "total": total})
    with tempfile.TemporaryDirectory(prefix="plb-") as d:
        cmd = [sandbox.PY, "-I", os.path.join(HERE, "behave_run.py")]
        if sandbox.HAVE_UNSHARE:
            cmd = ["unshare", "-rn"] + cmd
        try:
            p = subprocess.run(cmd, input=job, capture_output=True, text=True, cwd=d,
                               timeout=total * 3 + 30, preexec_fn=sandbox._limits(int(total) + 10),
                               env={"PATH": "/usr/bin:/bin", "HOME": d, "PYTHONHASHSEED": "0"})
            out = p.stdout
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
    lines = out.split("@@START@@\n", 1)[-1].split("\n")
    res = []
    for ln in lines[:len(codes)]:
        try:
            r = json.loads(ln)
            res.append((r[0], r[1] if len(r) > 1 else None))
        except Exception:
            res.append((["!LOAD"], None))
    while len(res) < len(codes):
        res.append((["!LOAD"], None))
    return res


_PARSE = {}


def parse(r):
    """Value from a repr string, or ERR marker."""
    if r.startswith("!"):
        return ERR
    v = _PARSE.get(r)
    if v is not None:
        return v[0]
    try:
        val = ast.literal_eval(r)
    except Exception:
        val = OPAQUE
        if len(r) < 600 and (r.startswith(("set(", "frozenset(")) or "inf" in r or "nan" in r):
            try:
                val = eval(r, dict(SAFE))
            except Exception:
                val = OPAQUE
    if len(_PARSE) > 200000:
        _PARSE.clear()
    _PARSE[r] = (val,)
    return val


class _Mark:
    def __init__(self, n):
        self.n = n

    def __repr__(self):
        return self.n


ERR = _Mark("ERR")
OPAQUE = _Mark("OPAQUE")


def norm_sig(outs):
    """Signature for clustering: floats rounded so float noise does not split clusters."""
    sig = []
    for r in outs:
        if r.startswith("!"):
            sig.append("!" if not r.startswith("!TIME") else "!T")
            continue
        v = parse(r)
        sig.append(_canon(v))
    return tuple(sig)


def _canon(v):
    t = type(v)
    if t is float:
        if v != v or v in (float("inf"), float("-inf")):
            return repr(v)
        return "%.6g" % v
    if t in (list, tuple):
        return t.__name__[0] + "[" + ",".join(_canon(x) for x in v) + "]"
    if t in (set, frozenset):
        return "s{" + ",".join(sorted(_canon(x) for x in v)) + "}"
    if t is dict:
        return "d{" + ",".join(sorted(_canon(k) + ":" + _canon(x) for k, x in v.items())) + "}"
    if t is int and abs(v) < 2 ** 53 and False:
        return "%.6g" % v
    return repr(v)


# ------------------------------------------------------------------ types


def tsig(v, depth=0):
    t = type(v)
    if v is None:
        return "none"
    if t is bool:
        return "bool"
    if t is int:
        return "int"
    if t is float:
        return "float"
    if t is str:
        return "str"
    if depth > 2:
        return t.__name__
    if t in (list, tuple, set, frozenset):
        el = {tsig(x, depth + 1) for x in v}
        if el <= {"int", "float"} and "float" in el:
            el = {"float"}
        e = el.pop() if len(el) == 1 else ("?" if not el else "mixed")
        return f"{t.__name__}[{e}]"
    if t is dict:
        ks = {tsig(x, depth + 1) for x in v}
        vs = {tsig(x, depth + 1) for x in v.values()}
        k = ks.pop() if len(ks) == 1 else ("?" if not ks else "mixed")
        w = vs.pop() if len(vs) == 1 else ("?" if not vs else "mixed")
        return f"dict[{k},{w}]"
    return t.__name__


def type_compat(a, b):
    """Is type signature a compatible with b ('?' matches anything, int~float)."""
    if a == b or "?" in (a, b):
        return True
    if {a, b} <= {"int", "float"}:
        return True
    ia, ib = a.find("["), b.find("[")
    if ia < 0 or ib < 0:
        return False
    if a[:ia] != b[:ib]:
        return False
    ia_in, ib_in = a[ia + 1:-1], b[ib + 1:-1]
    if a.startswith("dict"):
        pa, pb = _split_top(ia_in), _split_top(ib_in)
        return len(pa) == len(pb) and all(type_compat(x, y) for x, y in zip(pa, pb))
    return type_compat(ia_in, ib_in)


def _split_top(s):
    out, depth, cur = [], 0, ""
    for c in s:
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
        if c == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += c
    out.append(cur)
    return out


# ------------------------------------------------------------------ properties

def _num(v):
    return type(v) in (int, float)


def _seq(v):
    return type(v) in (list, tuple, str)


def _msort(v):
    try:
        return sorted(v)
    except TypeError:
        return sorted(map(repr, v))


def _in(x, s):
    try:
        return x in s
    except TypeError:
        return False


def point_props(args, y):
    """{prop: bool} for every property applicable to this (args, output)."""
    p = {}
    if y is ERR or y is OPAQUE:
        return p
    ty = type(y)
    if _num(y) and ty is not bool:
        p["nonneg"] = y >= 0
        p["int_valued"] = True if ty is int else (float(y) == int(y) if math.isfinite(y) else False)
    if ty in (list, tuple) and len(y) >= 2:
        try:
            p["sorted_asc"] = all(a <= b for a, b in zip(y, y[1:]))
            p["sorted_desc"] = all(a >= b for a, b in zip(y, y[1:]))
        except TypeError:
            pass
    if ty in (list, tuple) and len(y) >= 1:
        p["distinct"] = _distinct(y)
    for i, a in enumerate(args):
        ta = type(a)
        if ta in (list, tuple, str, set, dict):
            if ta is dict:
                a_seq = list(a.keys())
            else:
                a_seq = a
            if ty in (list, tuple, str, set, dict):
                p[f"len_eq{i}"] = len(y) == len(a)
                p[f"len_le{i}"] = len(y) <= len(a)
                if len(a) > 0 and ty is not dict:
                    items = list(y)
                    p[f"subset{i}"] = all(_in(x, a_seq) for x in items)
                    if ty in (list, tuple) and ta in (list, tuple):
                        p[f"perm{i}"] = len(y) == len(a) and _msort(list(y)) == _msort(list(a))
                    if ty is str and ta is str:
                        p[f"perm{i}"] = sorted(y) == sorted(a)
                        p[f"substr{i}"] = y in a
            elif _num(y) and ty is not bool:
                if ta is not str:
                    p[f"member{i}"] = _in(y, a_seq)
                p[f"count_le{i}"] = 0 <= y <= len(a) and float(y) == int(y)
                if a and all(_num(x) and type(x) is not bool for x in a_seq):
                    p[f"inrange{i}"] = min(a_seq) <= y <= max(a_seq)
            elif ty is str and ta in (list, tuple):
                p[f"member{i}"] = _in(y, a_seq)
        elif _num(a) and ta is not bool and _num(y) and ty is not bool:
            p[f"gt{i}"] = y > a
            p[f"ge{i}"] = y >= a
            p[f"le{i}"] = y <= a
    return p


def _distinct(y):
    try:
        return len(set(y)) == len(y)
    except TypeError:
        return len({repr(x) for x in y}) == len(y)


def _close(a, b):
    if _num(a) and _num(b):
        try:
            return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))
        except OverflowError:
            return a == b
    return a == b


def profile(inputs, outs, again=None, ex_out=None):
    """Property profile of one behaviour.

    Returns dict prop -> (n_applicable, n_violated) plus global entries.
    """
    vals = [parse(r) for r in outs]
    nb = inputs.nbase
    prof = {}

    def add(k, ok):
        a, v = prof.get(k, (0, 0))
        prof[k] = (a + 1, v + (0 if ok else 1))

    good = 0
    for k in range(nb):
        y = vals[k] if k < len(vals) else ERR
        if y is ERR:
            continue
        good += 1
        try:
            pp = point_props(inputs.args[k], y)
        except (OverflowError, ValueError, TypeError):
            pp = {}
        for name, ok in pp.items():
            add(name, ok)
        if again is not None and k < len(again) and not again[k].startswith("!"):
            y2 = parse(again[k])
            if y2 is not ERR and len(inputs.args[k]) == 1 and type(y) is type(inputs.args[k][0]):
                add("idem", y2 == y)
        if ex_out is not None:
            add("type", type_compat(tsig(y), ex_out))
    for kind, b, d, info in inputs.pairs:
        if b >= len(vals) or d >= len(vals):
            continue
        yb, yd = vals[b], vals[d]
        if yb is ERR or yd is ERR:
            continue
        if kind == "shuf":
            add(f"orderinv{info}", _close(yb, yd) if _num(yb) else (
                _msort(list(yb)) == _msort(list(yd)) if type(yb) in (list, tuple, str) and type(yd) is type(yb)
                else yb == yd))
            add(f"orderexact{info}", yb == yd)
        elif kind == "pos":
            a, v = prof.get("_pos", (0, 0))
            same = _close(yb, yd) if _num(yb) and _num(yd) else yb == yd
            prof["_pos"] = (a + 1, v + (0 if same else 1))
        elif kind == "scale" and _num(yb) and _num(yd) and type(yb) is not bool:
            for kdeg in (1, 2, 3):
                add(f"homog{kdeg}", _close(yd, yb * (2 ** kdeg)))
    # global: non-constant, monotone in a single numeric argument
    okv = [(inputs.args[k], vals[k]) for k in range(min(nb, len(vals))) if vals[k] is not ERR]
    reps = {repr(v) for _, v in okv}
    if len(okv) >= 4:
        prof["nonconst"] = (1, 0 if len(reps) > 1 else 1)
        if all(type(v) is bool for _, v in okv):
            prof["bool_both"] = (1, 0 if len(reps) == 2 else 1)
    one = [(a[0], v) for a, v in okv if len(a) == 1 and _num(a[0]) and _num(v) and type(v) is not bool]
    if len(one) >= 5:
        one.sort(key=lambda t: t[0])
        prof["monotone"] = (1, 0 if all(x[1] <= y[1] for x, y in zip(one, one[1:])) else 1)
        prof["antitone"] = (1, 0 if all(x[1] >= y[1] for x, y in zip(one, one[1:])) else 1)
    prof["_err"] = (nb, nb - good)
    return prof


def holds(prof, name, min_app=3):
    """True/False/None (not enough evidence)."""
    a, v = prof.get(name, (0, 0))
    if name in ("nonconst", "bool_both", "monotone", "antitone"):
        return None if a == 0 else v == 0
    if a < min_app:
        return None
    return v == 0


PROPS = ["nonneg", "int_valued", "sorted_asc", "sorted_desc", "distinct", "idem", "nonconst", "bool_both",
         "monotone", "antitone", "homog1", "homog2", "homog3", "type"]
for _i in range(4):
    PROPS += [f"len_eq{_i}", f"len_le{_i}", f"subset{_i}", f"perm{_i}", f"member{_i}", f"count_le{_i}",
              f"inrange{_i}", f"substr{_i}", f"gt{_i}", f"ge{_i}", f"le{_i}", f"orderinv{_i}", f"orderexact{_i}"]


def example_ok(examples, name):
    """Could property `name` hold given the visible examples? (per-point props only)"""
    for e in examples:
        if e.cmp not in ("eq", "close"):
            continue
        pp = point_props(e.args, e.out)
        if name in pp and not pp[name]:
            return False
    return True


# ------------------------------------------------------------------ clusters


def clusters(sigs, keys):
    """sigs: list of signatures (None for unusable); keys: identity of each candidate's origin.
    Returns per-candidate (cluster_id, n_distinct_origins_in_cluster)."""
    groups = {}
    for i, s in enumerate(sigs):
        if s is None:
            continue
        groups.setdefault(s, []).append(i)
    out = [(-1, 0)] * len(sigs)
    for cid, (s, idx) in enumerate(sorted(groups.items(), key=lambda kv: -len({keys[i] for i in kv[1]}))):
        n = len({keys[i] for i in idx})
        for i in idx:
            out[i] = (cid, n)
    return out
