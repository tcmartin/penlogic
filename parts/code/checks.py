"""Cheap semantic sanity checks on candidate expressions, using only the
prompt's own examples: a candidate whose output does not change when the
inputs are perturbed is almost surely a coincidence fit."""
import collections
import copy
import itertools
import math
import random
import re
import signal
import statistics
import heapq

ENV = {"math": math, "collections": collections, "statistics": statistics, "itertools": itertools,
       "re": re, "heapq": heapq}


class _TO(Exception):
    pass


def _alarm(*a):
    raise _TO


def mutate(v, rng):
    t = type(v)
    if t is bool:
        return not v
    if t is int:
        return rng.choice([v + 1, v - 1, v * 2 + 1, v + rng.randint(2, 9), abs(v) // 2 + 3, v + 7])
    if t is float:
        return rng.choice([v + 1.5, v * 2 + 0.25, v - 0.75])
    if t is str:
        if not v:
            return rng.choice(["a", "ab", "xyz"])
        ops = [lambda s: s[::-1], lambda s: s[1:], lambda s: s + s[0], lambda s: s.swapcase(),
               lambda s: "".join(rng.sample(s, len(s))), lambda s: s[:-1] + "q"]
        return rng.choice(ops)(v)
    if t in (list, tuple):
        if not v:
            return t([1, 2])
        lst = list(v)
        k = rng.randint(0, 4)
        if k == 0:
            lst = lst[::-1]
        elif k == 1:
            lst = lst[1:]
        elif k == 2:
            lst = lst + [mutate(lst[0], rng)]
        elif k == 3:
            i = rng.randrange(len(lst))
            lst[i] = mutate(lst[i], rng)
        else:
            rng.shuffle(lst)
        return t(lst)
    if t is dict:
        d = dict(v)
        if d:
            k = rng.choice(list(d))
            d[k] = mutate(d[k], rng)
        return d
    if t is set:
        return set(mutate(list(v), rng))
    return v


def compile_expr(params, expr):
    return eval(f"lambda {', '.join(params)}: {expr}", dict(ENV))


def call_safe(fn, args, secs=1):
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, secs)
    try:
        return True, fn(*copy.deepcopy(args))
    except BaseException:
        return False, None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def sensitivity(params, expr, examples, n=12, seed=0):
    """(number of perturbed calls that ran, number of distinct outputs incl. examples)."""
    try:
        fn = compile_expr(params, expr)
    except Exception:
        return 0, 0
    rng = random.Random(seed)
    outs = set()
    for e in examples:
        outs.add(repr(e.out))
    ran = 0
    for k in range(n):
        base = examples[k % len(examples)].args
        args = list(base)
        j = rng.randrange(len(args)) if args else 0
        if args:
            args[j] = mutate(args[j], rng)
        ok, out = call_safe(fn, args)
        if ok:
            ran += 1
            outs.add(repr(out))
    return ran, len(outs)


def mutate_shape(v, rng):
    """Perturb a value but keep its type, sign and container lengths."""
    t = type(v)
    if t is bool:
        return v
    if t is int:
        if v >= 0:
            return rng.choice([v + 1, v + 2, v * 2 + 1, v + 5, max(0, v - 1) if v > 2 else v + 3])
        return rng.choice([v - 1, v - 2, v * 2 - 1])
    if t is float:
        return rng.choice([v + 1.5, v * 2 + 0.25, v + 0.5 if v >= 0 else v - 0.5])
    if t is str:
        if len(v) <= 1:
            return v
        k = rng.randint(0, 3)
        if k == 0:
            return v[::-1]
        if k == 1:
            return v[1:] + v[0]
        if k == 2:
            return "".join(rng.sample(v, len(v)))
        return v.swapcase()
    if t in (list, tuple):
        lst = list(v)
        if not lst:
            return v
        k = rng.randint(0, 2)
        if k == 0:
            lst = lst[::-1]
        elif k == 1:
            rng.shuffle(lst)
        else:
            lst = [mutate_shape(x, rng) for x in lst]
        return t(lst)
    if t is dict:
        return {k: mutate_shape(x, rng) for k, x in v.items()}
    return v


def probe_args(examples, n, seed=1):
    rng = random.Random(seed)
    out = []
    tries = 0
    seen = {repr(e.args) for e in examples}
    while len(out) < n and tries < 20 * n:
        tries += 1
        base = examples[len(out) % len(examples)].args
        args = [mutate_shape(a, rng) if rng.random() < 0.7 else a for a in base]
        if repr(args) in seen or repr(tuple(args)) in seen:
            continue
        seen.add(repr(args))
        out.append(tuple(args))
    return out


def probe_args_fresh(examples, n, seed=1):
    """Probe inputs drawn fresh from the examples' types (gen.py), half of them, the rest as
    before. Reordered copies alone leave order-invariant outputs (counts, sums, max) unchanged,
    and the search then drops the correct program as 'constant on the probes'."""
    import gen
    k = (n + 1) // 2
    fresh = []
    for a in gen.generate(examples, 4 * k, seed=seed, exhaustive=False):
        if any(isinstance(x, (list, tuple, str, dict)) and len(x) < 2 for x in a):
            continue
        fresh.append(tuple(a))
        if len(fresh) >= k:
            break
    rest = probe_args(examples, n - len(fresh), seed=seed)
    return fresh + rest
