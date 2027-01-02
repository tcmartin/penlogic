"""Specification mining and checking.

A library of simple, exactly checkable properties of an (input, output) pair. The properties that hold on
every demonstration pair are taken as the task's specification; a candidate test prediction is checked
against them, and each violated property costs priority. The search already verifies programs against
the demonstrations exactly; this adds a second, independent check on the test answer itself: a program
that fits the demonstrations but breaks a regularity all of them share is probably the wrong program.

Only properties that do not hold trivially are used (for example "output colours are a subset of input
colours" is skipped if it would be true of any grid by construction in this task).
"""
from collections import Counter
from .g import shape, bg_of, objects


def _cols(g):
    return {v for r in g for v in r}


def _nonbg(g, bg):
    return sum(1 for r in g for v in r if v != bg)


PROPS = {}


def prop(fn):
    PROPS[fn.__name__] = fn
    return fn


@prop
def same_shape(a, b):
    return shape(a) == shape(b)


@prop
def same_height(a, b):
    return len(a) == len(b)


@prop
def same_width(a, b):
    return len(a[0]) == len(b[0])


@prop
def out_smaller(a, b):
    return len(b) * len(b[0]) < len(a) * len(a[0])


@prop
def out_larger(a, b):
    return len(b) * len(b[0]) > len(a) * len(a[0])


@prop
def out_square(a, b):
    return len(b) == len(b[0])


@prop
def colours_subset(a, b):
    return _cols(b) <= _cols(a)


@prop
def colours_equal(a, b):
    return _cols(b) == _cols(a)


@prop
def colours_superset(a, b):
    return _cols(b) >= _cols(a)


@prop
def same_bg(a, b):
    return bg_of(a) == bg_of(b)


@prop
def keeps_nonbg(a, b):
    """Every non-background input cell is unchanged (the rule only adds)."""
    if shape(a) != shape(b):
        return False
    bg = bg_of(a)
    return all(u == v for ra, rb in zip(a, b) for u, v in zip(ra, rb) if u != bg)


@prop
def only_removes(a, b):
    if shape(a) != shape(b):
        return False
    bg = bg_of(a)
    return all(v == u or v == bg for ra, rb in zip(a, b) for u, v in zip(ra, rb))


@prop
def changes_only_bg(a, b):
    if shape(a) != shape(b):
        return False
    bg = bg_of(a)
    return all(u == v or u == bg for ra, rb in zip(a, b) for u, v in zip(ra, rb))


@prop
def same_histogram(a, b):
    return Counter(v for r in a for v in r) == Counter(v for r in b for v in r)


@prop
def same_nonbg_count(a, b):
    return _nonbg(a, bg_of(a)) == _nonbg(b, bg_of(a))


@prop
def more_nonbg(a, b):
    return _nonbg(b, bg_of(a)) > _nonbg(a, bg_of(a))


@prop
def fewer_nonbg(a, b):
    return _nonbg(b, bg_of(a)) < _nonbg(a, bg_of(a))


@prop
def sym_lr(a, b):
    return all(r == r[::-1] for r in b)


@prop
def sym_ud(a, b):
    return b == b[::-1]


@prop
def sym_rot180(a, b):
    return b == tuple(r[::-1] for r in b[::-1])


@prop
def sym_T(a, b):
    return len(b) == len(b[0]) and b == tuple(zip(*b))


@prop
def same_object_count(a, b):
    bg = bg_of(a)
    return len(objects(a, bg, True, False)) == len(objects(b, bg, True, False))


@prop
def rows_uniform(a, b):
    return all(len(set(r)) == 1 for r in b)


@prop
def cols_uniform(a, b):
    return all(len(set(c)) == 1 for c in zip(*b))


@prop
def one_colour_out(a, b):
    return len(_cols(b)) <= 2


@prop
def out_in_input(a, b):
    """The output appears somewhere in the input as a sub-grid (a crop)."""
    H, W = shape(a)
    h, w = shape(b)
    if h > H or w > W or (h, w) == (H, W):
        return False
    for y in range(H - h + 1):
        for x in range(W - w + 1):
            if all(a[y + i][x:x + w] == b[i] for i in range(h)):
                return True
    return False


def mine(tin, tout):
    """Properties true on every demonstration pair (at least two pairs needed to trust any)."""
    if len(tin) < 2:
        return []
    out = []
    for name, f in PROPS.items():
        try:
            if all(f(a, b) for a, b in zip(tin, tout)):
                out.append(name)
        except Exception:
            continue
    return out


def violations(spec, qs, preds):
    n = 0
    bad = []
    for name in spec:
        f = PROPS[name]
        try:
            if not all(f(q, p) for q, p in zip(qs, preds)):
                n += 1
                bad.append(name)
        except Exception:
            n += 1
            bad.append(name)
    return n, bad
