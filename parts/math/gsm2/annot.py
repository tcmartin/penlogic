"""A learned annotator for the formal check, trained with z3 as the reward.

Each number of a story gets one *option*: an event type, an owner and (for transfers,
comparisons, multipliers and percentages) a second party:
  set, total, gain, loss, give, get, cmp+, cmp-, lin+, lin- ("5 more than twice as many"),
  mul ("half as many as"), pct+ / pct- ("20% more / less than"), pctof ("40% of").
Owners and second parties are named relative to the text (the nearest person before the
number, the second nearest, the first one after it, ...) so the same option carries over
to a variant of the problem with other names and numbers. The question gets a target
option: one owner's final or first stock, the total, or a difference.

Mining (reward): for a training problem with known answer, options are enumerated best
first; an option set is *accepted* when its constraints make z3 force the known answer on
the original problem and on its number-swapped variants; a set that forces a wrong answer
is a negative. Learning: a perceptron over option features (words around the number,
verb class, option shape) moves toward accepted options. Inference: best-first search
over option sets by learned score; the first set whose constraints force a value gives
the answer, with its score margin as confidence.
"""
import heapq
import itertools
import json
import re
from collections import defaultdict
from fractions import Fraction

import z3

from quant import stem
from state import entities, GAIN, LOSS, GIVE

HAS = {"has", "had", "have", "is", "was", "are", "were", "owns", "owned", "contains", "holds", "scored", "weighs"}
MORE_W = {"more", "older", "longer", "taller", "heavier", "bigger", "larger", "greater", "higher"}
LESS_W = {"less", "fewer", "younger", "shorter", "lighter", "smaller", "cheaper", "lower"}
TOTAL_W = re.compile(r"\b(total|together|combined|in all|altogether|sum|both|between them)\b")


# --------------------------------------------------------------------------- options

def ent_lists(prob):
    """For every quantity: distinct entities before it (nearest first) and after it in its sentence."""
    ents = entities(prob)
    sent = prob["sent"]
    out = []
    for q in prob["quants"]:
        a, b = q["pos"][0], q["pos"][-1]
        before = []
        for i, k in reversed(ents):
            if i < a and k not in before:
                before.append(k)
        after = []
        for i, k in ents:
            if i > b and sent[i] == sent[a] and k not in after:
                after.append(k)
        out.append((before[:3], after[:2]))
    qs = prob["qstart"]
    low = prob["low"]
    qw = [i for i in range(qs, len(low)) if low[i] in ("how", "what", "calculate", "find")]
    qfrom = qw[-1] if qw else qs
    qents = []
    for i, k in ents:
        if i >= qfrom and k not in qents:
            qents.append(k)
    allents = list(dict.fromkeys(k for _, k in ents))
    return out, qents, allents


def window(prob, q):
    low = prob["low"]
    a, b = q["pos"][0], q["pos"][-1]
    return low[max(0, a - 6):a], low[b + 1:b + 6]


def number_options(prob, qi, el):
    """Options for one number over *slots* (the amounts the story has named so far).
    ('set',) new amount; ('add'|'sub', k) change the k-th latest amount; ('cmp+'|'cmp-'|'mul'|
    'pct+'|'pct-'|'part', k) new amount from the k-th latest (k='u' means from an amount
    not yet known); ('scale+'|'scale-', k) multiply the k-th latest by 1+v / 1-v;
    ('lin+'|'lin-', k) k-th latest times the next number plus or minus this one;
    ('total',) all the amounts named add up to this number."""
    Q = prob["quants"]
    q = Q[qi]
    left, right = window(prob, q)
    ks = list(range(min(qi, 3)))
    opts = []
    if q["pct"]:
        for k in ks + ["u"]:
            opts += [("pct+", k), ("pct-", k), ("part", k), ("scale-", k), ("scale+", k)]
        return [o for o in opts if not (o[0].startswith("scale") and o[1] == "u")]
    if q["kind"] in ("mult", "frac"):
        for k in ks + ["u"]:
            opts += [("mul", k)]
            if q["kind"] == "frac":
                opts += [("scale-", k), ("part", k)]
        return [o for o in opts if not (o[0].startswith("scale") and o[1] == "u")]
    if any(w in MORE_W | LESS_W for w in right[:3]) and "than" in right[:7]:
        nxt = Q[qi + 1] if qi + 1 < len(Q) else None
        lin = nxt is not None and nxt["kind"] == "mult" and nxt["pos"][0] <= q["pos"][-1] + 4
        for k in ks + ["u"]:
            opts += [("lin+", k), ("lin-", k)] if lin else [("cmp+", k), ("cmp-", k)]
        return opts
    opts.append(("set",))
    lw = set(left)
    for k in ks:
        opts += [("add", k), ("sub", k)]
        if lw & {"each", "every", "per"} or set(right[:4]) & {"each", "every", "per", "apiece"}:
            opts.append(("mul", k))
    opts.append(("total",))
    return opts


def target_options(prob, qents, allents):
    return [("last",), ("sum",), ("first",), ("k", 1), ("k", 2), ("diff",), ("rdiff",)]


def resolve(desc, before, after):
    return None


# --------------------------------------------------------------------------- z3 model

class Bad(Exception):
    pass


def model(prob, choice, tchoice, el=None, qents=None, allents=None):
    """Build constraints for an option set over slots; return (solver, target term)."""
    Q = prob["quants"]
    money = any(q.get("cls") == "$" for q in Q)
    s = z3.Solver()
    s.set("timeout", 500)
    slots = []          # list of lists of versions
    totals = []
    cnt = [0]

    def var():
        cnt[0] += 1
        v = z3.Real("v%d" % cnt[0]) if money else z3.Int("v%d" % cnt[0])
        s.add(v >= 0)
        return v

    def num(x):
        x = Fraction(x)
        return z3.RealVal("%d/%d" % (x.numerator, x.denominator))

    def ref(k):
        if k == "u":
            v = var()
            slots.append([v])
            return v
        if k >= len(slots):
            raise Bad
        return slots[-1 - k][-1]

    skip = set()
    for qi, opt in enumerate(choice):
        if qi in skip:
            continue
        q = Q[qi]
        v = num(q["val"] / 100 if q["pct"] else q["val"])
        ev = opt[0]
        k = opt[1] if len(opt) > 1 else None
        if ev == "set":
            x = var(); s.add(x == v); slots.append([x])
        elif ev == "total":
            totals.append(v)
        elif ev in ("add", "sub"):
            if k >= len(slots):
                raise Bad
            old = slots[-1 - k][-1]
            x = var(); s.add(x == (old + v if ev == "add" else old - v)); slots[-1 - k].append(x)
        elif ev in ("scale+", "scale-"):
            if k >= len(slots):
                raise Bad
            old = slots[-1 - k][-1]
            x = var(); s.add(x == old * ((1 + v) if ev == "scale+" else (1 - v))); slots[-1 - k].append(x)
        else:
            r = ref(k)
            x = var()
            if ev == "cmp+":
                s.add(x == r + v)
            elif ev == "cmp-":
                s.add(x == r - v)
            elif ev in ("mul", "part"):
                s.add(x == r * v)
            elif ev == "pct+":
                s.add(x == r * (1 + v))
            elif ev == "pct-":
                s.add(x == r * (1 - v))
            elif ev in ("lin+", "lin-"):
                kk = num(Q[qi + 1]["val"])
                s.add(x == r * kk + (v if ev == "lin+" else -v))
                skip.add(qi + 1)
            else:
                raise Bad
            slots.append([x])
    if not slots:
        raise Bad
    finals = [sl[-1] for sl in slots]
    for tv in totals:
        s.add(z3.Sum(finals) == tv)
    tk = tchoice[0]
    if tk == "last":
        t = finals[-1]
    elif tk == "sum":
        if len(finals) < 2:
            raise Bad
        t = z3.Sum(finals)
    elif tk == "first":
        t = slots[0][0]
    elif tk == "k":
        if tchoice[1] >= len(finals):
            raise Bad
        t = finals[-1 - tchoice[1]]
    elif tk in ("diff", "rdiff"):
        if len(finals) < 2:
            raise Bad
        t = finals[-1] - finals[-2] if tk == "diff" else finals[-2] - finals[-1]
    else:
        raise Bad
    return s, t


def forced(s, t):
    if s.check() != z3.sat:
        return None
    val = s.model().eval(t, model_completion=True)
    s.push()
    s.add(t != val)
    r = s.check()
    s.pop()
    if r != z3.unsat:
        return None
    try:
        return Fraction(str(val.as_fraction())) if z3.is_rational_value(val) else Fraction(val.as_long())
    except Exception:
        return None


def applicable(prob):
    Q = prob["quants"]
    if not 1 <= len(Q) <= 6:
        return False
    if any(q.get("cls") not in (None, "$") and not q["scalar"] for q in Q):
        return False
    t = " ".join(prob["low"][prob["qstart"]:])
    if re.search(r"\b(average|percent|percentage|hours?|minutes?|days?|weeks?)\b", t):
        return False
    return True


# --------------------------------------------------------------------------- features and scores

def verb_class(words):
    ws = set(words)
    return "L" if ws & LOSS else ("G" if ws & GAIN else ("H" if ws & HAS else "-"))


def opt_feats(prob, qi, opt):
    q = prob["quants"][qi]
    left, right = window(prob, q)
    ev = opt[0]
    tag = "%s|%s" % (ev, opt[1] if len(opt) > 1 else "-")
    f = ["o:" + ev, "o:" + tag, "o:%s|vc:%s" % (ev, verb_class(left)), "o:%s|k:%s" % (ev, q["kind"])]
    for w in left[-4:]:
        f.append("o:%s|L:%s" % (ev, stem(w)))
    for w in right[:3]:
        f.append("o:%s|R:%s" % (ev, stem(w)))
    if q["inq"]:
        f.append("o:%s|inq" % ev)
    return f


def target_feats(prob, topt):
    t = prob["low"][prob["qstart"]:]
    f = ["t:" + topt[0], "t:" + "|".join(map(str, topt))]
    for w in set(t):
        if re.match(r"[a-z]{2,}$", w):
            f.append("t:%s|%s" % (topt[0], stem(w)))
    return f


def score(w, feats):
    return sum(w.get(x, 0.0) for x in feats)


def prior(prob, qi, opt, rank):
    """Hand prior for the first round: nearest owner, verb agreement."""
    ev = opt[0]
    k = opt[1] if len(opt) > 1 else None
    left, right = window(prob, prob["quants"][qi])
    vc = verb_class(left)
    p = -0.2 * rank
    if k == 0:
        p += 0.5
    if (vc == "L" and ev == "sub") or (vc == "G" and ev == "add") or (vc in ("H", "-") and ev == "set"):
        p += 1.5
    if ev == "total" and TOTAL_W.search(" ".join(left + right)):
        p += 2
    if ev == "total" and not TOTAL_W.search(" ".join(left + right)):
        p -= 3
    return p


def options_scored(prob, w, el, qents, allents):
    per = []
    for qi in range(len(prob["quants"])):
        opts = number_options(prob, qi, el)
        if not opts:
            return None
        sc = [(score(w or {}, opt_feats(prob, qi, o)) + prior(prob, qi, o, r), o) for r, o in enumerate(opts)]
        sc.sort(key=lambda x: -x[0])
        per.append(sc)
    tops = target_options(prob, qents, allents)
    if not tops:
        return None
    ts = sorted(((score(w or {}, target_feats(prob, t)), t) for t in tops), key=lambda x: -x[0])
    return per, ts


def best_first(per, ts, cap):
    """Yield (score, choice indices, target index) in decreasing score, up to cap."""
    lists = per + [ts]
    start = tuple(0 for _ in lists)
    tot = lambda idx: sum(lists[i][j][0] for i, j in enumerate(idx))
    heap = [(-tot(start), start)]
    seen = {start}
    n = 0
    while heap and n < cap:
        negs, idx = heapq.heappop(heap)
        n += 1
        yield -negs, idx
        for i in range(len(lists)):
            if idx[i] + 1 < len(lists[i]):
                nxt = idx[:i] + (idx[i] + 1,) + idx[i + 1:]
                if nxt not in seen:
                    seen.add(nxt)
                    heapq.heappush(heap, (-tot(nxt), nxt))


def solve_consensus(prob, w, cap=80, need=3):
    """Answer only when the first `need` option sets that force a value all force the same one."""
    if not applicable(prob):
        return None
    el, qents, allents = ent_lists(prob)
    sc = options_scored(prob, w, el, qents, allents)
    if sc is None:
        return None
    per, ts = sc
    vals = []
    for s, idx in best_first(per, ts, cap):
        choice = [per[i][j][1] for i, j in enumerate(idx[:-1])]
        try:
            S, T = model(prob, choice, ts[idx[-1]][1])
        except Bad:
            continue
        v = forced(S, T)
        if v is None:
            continue
        vals.append(v)
        if len(vals) >= need:
            break
    if len(vals) >= need and len(set(vals)) == 1:
        return vals[0]
    return None


def solve(prob, w, cap=60):
    """Answer from the first option set (best first) whose constraints force a value.
    Returns (value, score, margin to the next forcing set with another value) or None."""
    if not applicable(prob):
        return None
    el, qents, allents = ent_lists(prob)
    sc = options_scored(prob, w, el, qents, allents)
    if sc is None:
        return None
    per, ts = sc
    found = None
    for s, idx in best_first(per, ts, cap):
        choice = [per[i][j][1] for i, j in enumerate(idx[:-1])]
        tch = ts[idx[-1]][1]
        try:
            S, T = model(prob, choice, tch, el, qents, allents)
        except Bad:
            continue
        v = forced(S, T)
        if v is None:
            continue
        if found is None:
            found = (v, s, choice, tch)
        elif v != found[0]:
            return found[0], found[1], found[1] - s, found[2], found[3]
    if found:
        return found[0], found[1], float("inf"), found[2], found[3]
    return None
