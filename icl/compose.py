"""Task recognition, fitting and composition for any request that carries examples.

The search is dynamic programming over value tuples. A state is the tuple of intermediate values that a
partial program produces on every example input (plus the query). Two partial programs that give the same
values on the examples are the same hypothesis as far as the examples can tell, so the DP keeps only the
cheapest path to each value tuple (observational equivalence; Bellman update on cost). From every state the
solver tries to finish the task three ways:

  reach     the state's values equal the targets                  (known op, or a composition of known ops)
  fit       a fitted map from the state's values to the targets    (known ops, then a fitted step)
  pre-fit   a fitted map to g^-1(targets), then a known op g       (a fitted step, then a known op); g^-1 is any
            function with g(g^-1(y)) == y checked on every target, so it is verified, not assumed

Candidates are scored by leave-one-out on the examples (fitted steps are refit without the held-out example;
the path of known ops is fixed) minus a description-length cost (ops and fitters have costs; longer paths
cost more). The best candidate answers; confidence is the Beta-smoothed LOO accuracy.

Value kinds: str, int, float, list (tuple of scalars), grid (tuple of tuples). Everything is converted to
hashable tuples internally; grids come back as lists of lists.
"""
from dataclasses import dataclass, field
import math
import numpy as np

# ---------------------------------------------------------------- values


def kind(v):
    if isinstance(v, bool):
        return "int"
    if isinstance(v, (int, np.integer)):
        return "int"
    if isinstance(v, (float, np.floating)):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, tuple):
        if v and all(isinstance(r, tuple) for r in v):
            return "grid"
        return "list"
    return "other"


def freeze(v):
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, list):
        return tuple(freeze(x) for x in v)
    if isinstance(v, tuple):
        return tuple(freeze(x) for x in v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def thaw(v):
    if kind(v) == "grid":
        return [list(r) for r in v]
    if isinstance(v, tuple):
        return list(v)
    return v


def G(v):
    return np.array(v, dtype=int)


def g2t(a):
    return tuple(tuple(int(x) for x in r) for r in np.asarray(a))


# ---------------------------------------------------------------- known operations, by input kind
def _isprime(n):
    return n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1))


def _crop(g):
    a = G(g)
    vals, cnt = np.unique(a, return_counts=True)
    bg = vals[np.argmax(cnt)]
    ys, xs = np.nonzero(a != bg)
    if len(ys) == 0:
        return None
    return g2t(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


def base_ops():
    """name -> (input kind, fn, cost). fn returns None when it does not apply."""
    from .words import string_ops
    ops = {}
    for n, f in string_ops().items():
        if n.startswith("caesar") and n not in ("caesar1", "caesar13", "caesar25"):
            continue
        ops["str:" + n] = ("str", f, 0.02)
    ops["str:letters"] = ("str", lambda s: tuple(s), 0.03)
    num = {
        "neg": lambda x: -x, "abs": abs, "square": lambda x: x * x, "cube": lambda x: x ** 3, "double": lambda x: 2 * x,
        "half": lambda x: x // 2 if x % 2 == 0 else None, "succ": lambda x: x + 1, "pred": lambda x: x - 1,
        "digitsum": lambda x: sum(int(c) for c in str(abs(x))), "revdigits": lambda x: int(str(abs(x))[::-1]) * (1 if x >= 0 else -1),
        "ndigits": lambda x: len(str(abs(x))), "factorial": lambda x: math.factorial(x) if 0 <= x <= 12 else None,
        "isprime": lambda x: int(_isprime(x)), "parity": lambda x: x % 2, "triangular": lambda x: x * (x + 1) // 2,
        "tostr": lambda x: str(x),
    }
    for n, f in num.items():
        ops["num:" + n] = ("int", f, 0.02)
    lst = {
        "reverse": lambda l: l[::-1], "sort": lambda l: tuple(sorted(l)), "sortdesc": lambda l: tuple(sorted(l, reverse=True)),
        "unique": lambda l: tuple(dict.fromkeys(l)), "sum": lambda l: sum(l) if all(kind(x) in ("int", "float") for x in l) else None,
        "len": len, "max": lambda l: max(l) if l else None, "min": lambda l: min(l) if l else None,
        "first": lambda l: l[0] if l else None, "last": lambda l: l[-1] if l else None, "tail": lambda l: l[1:], "init": lambda l: l[:-1],
        "evens": lambda l: tuple(x for x in l if isinstance(x, int) and x % 2 == 0),
        "odds": lambda l: tuple(x for x in l if isinstance(x, int) and x % 2),
        "cumsum": lambda l: tuple(np.cumsum(l).tolist()) if all(isinstance(x, int) for x in l) else None,
        "diff": lambda l: tuple(l[i + 1] - l[i] for i in range(len(l) - 1)) if all(isinstance(x, int) for x in l) else None,
        "map_square": lambda l: tuple(x * x for x in l) if all(isinstance(x, int) for x in l) else None,
        "map_double": lambda l: tuple(2 * x for x in l) if all(isinstance(x, int) for x in l) else None,
        "map_succ": lambda l: tuple(x + 1 for x in l) if all(isinstance(x, int) for x in l) else None,
        "map_neg": lambda l: tuple(-x for x in l) if all(isinstance(x, int) for x in l) else None,
        "join": lambda l: "".join(l) if all(isinstance(x, str) for x in l) else None,
        "count_distinct": lambda l: len(set(l)), "evens_pos": lambda l: l[::2], "odds_pos": lambda l: l[1::2],
    }
    for n, f in lst.items():
        ops["list:" + n] = ("list", f, 0.02)
    grid = {
        "rot90": lambda g: g2t(np.rot90(G(g), -1)), "rot180": lambda g: g2t(np.rot90(G(g), 2)), "rot270": lambda g: g2t(np.rot90(G(g), 1)),
        "flip_lr": lambda g: g2t(G(g)[:, ::-1]), "flip_ud": lambda g: g2t(G(g)[::-1]), "transpose": lambda g: g2t(G(g).T),
        "crop": _crop, "upscale2": lambda g: g2t(np.kron(G(g), np.ones((2, 2), int))),
        "tile2x1": lambda g: g2t(np.hstack([G(g), G(g)])), "mirror_h": lambda g: g2t(np.hstack([G(g), G(g)[:, ::-1]])),
        "mirror_v": lambda g: g2t(np.vstack([G(g), G(g)[::-1]])), "left_half": lambda g: g2t(G(g)[:, :G(g).shape[1] // 2]),
        "top_half": lambda g: g2t(G(g)[:G(g).shape[0] // 2]),
    }
    for n, f in grid.items():
        ops["grid:" + n] = ("grid", f, 0.02)
    return ops


def word_relation_ops(list_subset=None):
    """Known word relations (hand lists, rules induced from them, Glimmer heads; no embedding search so the
    DP stays fast). Loaded lazily because it reads the relation tables."""
    from .words import WordOps
    W = WordOps(lists=True, weights=True, strings=False, compose=False, list_subset=list_subset, dirs=False)
    return {k: ("str", f, 0.015) for k, f in W.cheap.items()}


# pseudo-inverses for the pre-fit route: g -> function y -> x with g(x) == y checked before use
INVERSES = {
    "str:upper": str.lower, "str:lower": lambda y: y, "str:capitalize": lambda y: y[:1].lower() + y[1:], "str:reverse": lambda y: y[::-1],
    "str:double": lambda y: y[:len(y) // 2], "list:reverse": lambda y: y[::-1], "num:neg": lambda y: -y, "num:succ": lambda y: y - 1,
    "num:pred": lambda y: y + 1, "num:double": lambda y: y // 2, "num:tostr": lambda y: int(y) if isinstance(y, str) and y.lstrip("-").isdigit() else None,
    "grid:flip_lr": lambda y: g2t(G(y)[:, ::-1]), "grid:flip_ud": lambda y: g2t(G(y)[::-1]), "grid:transpose": lambda y: g2t(G(y).T),
    "grid:rot90": lambda y: g2t(np.rot90(G(y), 1)), "grid:rot180": lambda y: g2t(np.rot90(G(y), 2)), "grid:rot270": lambda y: g2t(np.rot90(G(y), -1)),
    "list:map_double": lambda y: tuple(v // 2 for v in y), "list:map_succ": lambda y: tuple(v - 1 for v in y), "list:map_neg": lambda y: tuple(-v for v in y),
}


# ---------------------------------------------------------------- fitters: (xs, ys) -> predictor or None
def fit_lookup(xs, ys):
    d = {}
    for x, y in zip(xs, ys):
        if d.setdefault(x, y) != y:
            return None
    return lambda q: d.get(q)


def fit_affine(xs, ys):
    """y = a x + b exactly, with rational a, b (integers when the data are integers)."""
    if not all(kind(x) in ("int", "float") and kind(y) in ("int", "float") for x, y in zip(xs, ys)):
        return None
    pts = sorted(set(zip(xs, ys)))
    if len({p[0] for p in pts}) < 2:
        return None
    from fractions import Fraction
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    if x0 == x1:
        return None
    a = Fraction(y1 - y0) / Fraction(x1 - x0) if all(isinstance(v, int) for v in (x0, x1, y0, y1)) else (y1 - y0) / (x1 - x0)
    b = y0 - a * x0
    if any(a * x + b != y for x, y in zip(xs, ys)):
        return None
    if a == 0:
        return None

    def f(q):
        if kind(q) not in ("int", "float"):
            return None
        v = a * q + b
        if hasattr(v, "denominator"):
            return int(v) if v.denominator == 1 else float(v)
        return v
    return f


def fit_poly2(xs, ys):
    if not all(kind(x) in ("int", "float") and kind(y) in ("int", "float") for x, y in zip(xs, ys)) or len(set(xs)) < 4:
        return None
    X = np.array(xs, float); Y = np.array(ys, float)
    c, *_ = np.linalg.lstsq(np.vander(X, 3), Y, rcond=None)
    if np.abs(np.vander(X, 3) @ c - Y).max() > 1e-6 * (1 + np.abs(Y).max()):
        return None

    def f(q):
        if kind(q) not in ("int", "float"):
            return None
        v = float(np.vander(np.array([q], float), 3) @ c)
        return int(round(v)) if abs(v - round(v)) < 1e-6 else v
    return f


def fit_map_elements(xs, ys):
    """list -> list of the same length, element by element, with one fitted element map (affine or lookup)."""
    if not all(kind(x) == "list" and kind(y) == "list" and len(x) == len(y) for x, y in zip(xs, ys)):
        return None
    ex = [a for x in xs for a in x]; ey = [b for y in ys for b in y]
    if not ex:
        return None
    g = fit_affine(ex, ey) or fit_lookup(ex, ey)
    if g is None:
        return None

    def f(q):
        if kind(q) != "list":
            return None
        out = tuple(g(v) for v in q)
        return None if any(v is None for v in out) else out
    return f


def fit_word_learner(name):
    from . import words as W
    fn = {"cipher": W.fit_cipher, "suffix_rules": W.fit_suffix_rules, "prefix_rule": W.fit_prefix_rules, "charmap": W.fit_charmap,
          "positions": W.fit_position_map, "label_feature": W.fit_label_by_feature, "word_number": W.fit_word_number}[name]

    def fit(xs, ys):
        if not all(isinstance(x, str) for x in xs):
            return None
        ex = [(x, y if name != "word_number" else str(y)) for x, y in zip(xs, ys)]
        if name != "word_number" and name != "label_feature" and not all(isinstance(y, str) for y in ys):
            return None
        p = fn(ex)
        if p is None:
            return None
        if name == "word_number":
            return lambda q: (lambda v: None if v is None else int(v))(p(q)) if isinstance(q, str) else None
        return lambda q: p(q) if isinstance(q, str) else None
    return fit


def fit_grid_cells(xs, ys):
    from .grids import fit_declist
    if not all(kind(x) == "grid" and kind(y) == "grid" and G(x).shape == G(y).shape for x, y in zip(xs, ys)):
        return None
    f = fit_declist([(G(x), G(y)) for x, y in zip(xs, ys)])
    if f is None:
        return None
    return lambda q: (lambda o: None if o is None else g2t(o))(f(G(q))) if kind(q) == "grid" else None


def fit_numeric(xs, ys):
    """Tuples of numbers -> a number: the numeric learners chosen by leave-one-out (icl.numeric)."""
    from . import numeric as N
    if not all(kind(x) == "list" and all(kind(v) in ("int", "float") for v in x) for x in xs) or not all(kind(y) in ("int", "float") for y in ys):
        return None
    if len({len(x) for x in xs}) != 1 or len(xs) < 4:
        return None
    X = np.array(xs, float); y = np.array(ys, float)
    s = N.select(X, y, N.REG_LEARNERS)
    if s is None:
        return None
    _, g, _, _ = s
    intish = all(float(v).is_integer() for v in ys)

    def f(q):
        if kind(q) != "list" or len(q) != X.shape[1]:
            return None
        v = float(g(np.array([q], float))[0])
        return int(round(v)) if intish else v
    return f


def fit_modk(xs, ys):
    """y = x mod k or y = x // k for a constant k found from the examples (round 3)."""
    if not all(isinstance(x, int) and isinstance(y, int) for x, y in zip(xs, ys)):
        return None
    for k in range(2, 101):
        if all(x % k == y for x, y in zip(xs, ys)) and len(set(ys)) > 1:
            return lambda q, k=k: q % k if isinstance(q, int) else None
    for k in range(2, 101):
        if all(x // k == y for x, y in zip(xs, ys)) and len(set(ys)) > 1:
            return lambda q, k=k: q // k if isinstance(q, int) else None
    return None


def fit_count_render(xs, ys):
    from .gridops import fit_count_render as f
    if not all(kind(x) == "grid" and kind(y) == "grid" for x, y in zip(xs, ys)):
        return None
    return f(xs, ys)


FITTERS = {  # name -> (fit, cost, input kinds)
    "modk": (fit_modk, 0.04, ("int",)),
    "cipher": (fit_word_learner("cipher"), 0.04, ("str",)),
    "wordnet": (lambda xs, ys: __import__("icl.wordnet_rel", fromlist=["x"]).fit_wordnet(xs, ys), 0.03, ("str",)),
    "count_render": (fit_count_render, 0.04, ("grid",)),
    "lookup": (fit_lookup, 0.05, ("int", "float", "str", "list")),
    "affine": (fit_affine, 0.03, ("int", "float")),
    "poly2": (fit_poly2, 0.06, ("int", "float")),
    "map_elements": (fit_map_elements, 0.05, ("list",)),
    "suffix_rules": (fit_word_learner("suffix_rules"), 0.04, ("str",)),
    "prefix_rule": (fit_word_learner("prefix_rule"), 0.04, ("str",)),
    "charmap": (fit_word_learner("charmap"), 0.05, ("str",)),
    "positions": (fit_word_learner("positions"), 0.04, ("str",)),
    "label_feature": (fit_word_learner("label_feature"), 0.05, ("str",)),
    "word_number": (fit_word_learner("word_number"), 0.04, ("str",)),
    "grid_cells": (fit_grid_cells, 0.08, ("grid",)),  # round 3: a fitted rule list costs more than one known op
    "numeric": (fit_numeric, 0.06, ("list",)),
}


# ---------------------------------------------------------------- the DP solver
def _closeness(key, ys):
    """How close a state's values are to the targets (beam pruning for deep compositions)."""
    from collections import Counter
    tot = 0.0
    for a, b in zip(key, ys):
        ka, kb = kind(a), kind(b)
        if a == b:
            tot += 3.0
            continue
        if ka != kb:
            continue
        if ka in ("int", "float"):
            tot += 1.0 / (1.0 + abs(math.log1p(abs(a)) - math.log1p(abs(b))))
        elif ka in ("str", "list"):
            ca, cb = Counter(a), Counter(b)
            inter = sum((ca & cb).values()); uni = sum((ca | cb).values()) or 1
            tot += inter / uni + (len(a) == len(b))
        elif ka == "grid":
            A_, B_ = G(a), G(b)
            tot += 1.0 + (A_ == B_).mean() if A_.shape == B_.shape else 0.3
    return tot / len(ys)


class OpTimeout(BaseException):
    """An operation took too long on this input (e.g. a combinatorial library function on a long list)."""


OP_CPU_LIMIT = 0.25  # seconds of CPU per operation call


def _op_timeout(*a):
    raise OpTimeout


def _guarded_call(fn, v):
    """Call an operation under a CPU-time limit. Uses ITIMER_PROF / SIGPROF, so it does not disturb a caller's own
    SIGALRM-based time limit; outside the main thread it calls fn directly."""
    import signal, threading
    if threading.current_thread() is not threading.main_thread():
        return fn(v)
    old = signal.signal(signal.SIGPROF, _op_timeout)
    signal.setitimer(signal.ITIMER_PROF, OP_CPU_LIMIT)
    try:
        return fn(v)
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, old)


# ---------------------------------------------------------------- description length (round 3)
def _bits_value(y):
    """Rough information content of one example output, in bits."""
    k = kind(y)
    if k == "int":
        return min(12.0, 1.0 + math.log2(1 + abs(y)))
    if k == "float":
        return 12.0
    if k == "str":
        return min(24.0, 4.0 * len(y) + 1)
    if k == "list":
        return min(30.0, 1.0 + sum(_bits_value(v) if kind(v) in ("int", "float", "str") else 4.0 for v in y))
    if k == "grid":
        return min(40.0, float(sum(len(r) for r in y)))
    return 4.0


BITS_OVERRIDES = {}  # hook: name -> bits, e.g. cheaper for operations a continual learner has verified often


def _bits_part(p):
    """Bits to name one step of a program: common hand-written ops are cheap, mined and grammar-generated ones
    cost more, fitted steps cost what their parameters cost."""
    if p.startswith("fit:"):
        return {"wordnet": 6, "cipher": 7, "affine": 6, "modk": 7, "lookup": 12, "poly2": 12, "map_elements": 8, "suffix_rules": 8, "prefix_rule": 6,
                "charmap": 10, "positions": 6, "label_feature": 6, "word_number": 8, "grid_cells": 10, "numeric": 12,
                "count_render": 8}.get(p[4:], 10)
    if p.startswith("gram:"):
        return 12  # a grammar op is itself a 3-part expression
    if p.startswith(("std:", "re:", "intfmt:", "mit:", "ndi:", "wn:")):
        return 7
    if p.startswith(("rel:", "cycle:")):
        return 5
    if p.startswith("macro:"):
        return 7
    if p.startswith("gnp:"):
        return 6
    if p.startswith("grid:") and "_" in p[5:]:
        return 6
    return 5


def mdl_factor(prog, ys, scale=3.0):
    """Probability-like factor that the examples explain the program: sigmoid((data bits - program bits) / scale).
    With a big operation library, a long program that fits 3 small outputs is likely a coincidence."""
    if prog == "identity":
        return 1.0
    pb = sum(BITS_OVERRIDES.get(p.strip(), _bits_part(p.strip())) for p in prog.split(" . "))
    db = sum(_bits_value(y) for y in ys)
    return 1.0 / (1.0 + math.exp(-(db - pb) / scale))


MINED_PREFIXES = ("std:", "gram:", "mit:", "re:", "intfmt:", "gnp:", "ndi:", "macro:", "lg:", "arc:")


@dataclass
class Answer:
    answer: object = None
    confidence: float = 0.0
    program: str = ""
    kind: str = ""          # identity | recognize | compose | learn | compose+learn
    refused: bool = True
    loo: tuple = (0, 0)
    candidates: list = field(default_factory=list)
    features: list = field(default_factory=list)   # v1.1: per-candidate features (for learned rankers), best first
    routes: dict = field(default_factory=dict)      # v1.5: what each route (programs, representation fit, words) said

    def __repr__(self):
        a = "REFUSED" if self.refused else repr(self.answer)
        return f"Answer({a}, conf={self.confidence:.2f}, program={self.program}, loo={self.loo[0]}/{self.loo[1]})"


class ComposeSolver:
    def __init__(self, ops=None, fitters=None, max_depth=2, fit_depth=1, prefit=True, threshold=0.6, max_states=4000,
                 depth_cost=0.02, a=1.0, b=1.0):
        self.ops = ops if ops is not None else base_ops()
        self.fitters = fitters if fitters is not None else FITTERS
        self.max_depth, self.fit_depth, self.prefit = max_depth, fit_depth, prefit
        self.threshold, self.max_states, self.depth_cost = threshold, max_states, depth_cost
        self.a, self.b = a, b
        self.ranker = None
        self.grid_fit_top = 8
        self.grid_beam = 20
        self.cost_overrides = {}  # hook: op name or "fit:<fitter>" -> cost, used instead of the op's own cost
        self.beam = 80
        self.mdl_margin = 0.0  # round 5 ("v2"): refuse unless data bits exceed program bits by this margin
        self.mdl_scale = 3.0
        self.agree_penalty = 0.5  # round 5: deep or mined-op answers without an independent second route
        self.mdl = False       # round 3: confidence discounted by description length (on in api v1.2)
        self.budget_s = None   # round 3: anytime search; past this many seconds, return the best candidate so far
        self._deadline = None

    def learn_prior(self, programs, strength=0.02):
        """Library learning from solved tasks: operations and fitters that appear in programs that turned out
        right get cheaper (cost lowered by up to `strength`, in proportion to log usage). A simple learned prior
        over the search space, in the spirit of DreamCoder's learned grammar; it only reorders ties and near-ties."""
        from collections import Counter
        use = Counter()
        for prog in programs:
            for part in prog.split(" . "):
                use[part.strip()] += 1
        if not use:
            return self
        top = math.log1p(max(use.values()))
        ops = {}
        for name, (k, fn, c) in self.ops.items():
            ops[name] = (k, fn, max(0.0, c - strength * math.log1p(use.get(name, 0)) / top))
        self.ops = ops
        fits = {}
        for name, (fit, c, kinds) in self.fitters.items():
            fits[name] = (fit, max(0.0, c - strength * math.log1p(use.get("fit:" + name, 0)) / top), kinds)
        self.fitters = fits
        self.prior = dict(use)
        return self

    def add_ops(self, ops):
        self.ops = dict(self.ops)
        self.ops.update(ops)
        return self

    def _apply(self, fn, vals):
        if self._deadline is not None and self._late(1.0):
            return None  # round 7: the time budget is a hard stop
        out = []
        for v in vals:
            try:
                r = _guarded_call(fn, v)
            except OpTimeout:
                return None
            except Exception:
                return None
            if r is None:
                return None
            r = freeze(r)
            if isinstance(r, float) and not math.isfinite(r):
                return None
            out.append(r)
        return tuple(out)

    @staticmethod
    def _grid_score(key, ys):
        """Heuristic closeness of a state to the targets for grids (beam pruning): equal shapes and equal cells,
        else overlap of colour histograms."""
        tot = 0.0
        for a, b in zip(key, ys):
            A_, B_ = G(a), G(b)
            if A_.shape == B_.shape:
                tot += 1.0 + (A_ == B_).mean()
            else:
                ha = np.bincount(A_.ravel(), minlength=10)[:10]; hb = np.bincount(B_.ravel(), minlength=10)[:10]
                tot += 0.5 * float((ha > 0) @ (hb > 0)) / max(1, (hb > 0).sum())
        return tot / len(ys)

    def states(self, xs, ys=None):
        """DP over value tuples: returns {example-values key: (cost, path, values incl. query)}.
        For grids the layer expanded next is pruned to the `grid_beam` states closest to the targets."""
        layer = {xs[:-1]: (0.0, (), xs)}
        best = dict(layer)
        for depth in range(1, self.max_depth + 1):
            nxt = {}
            ops_sorted = sorted(self.ops.items(), key=lambda kv: self.cost_overrides.get(kv[0], kv[1][2]))
            cap = self.max_states if depth == 1 else max(self.max_states, 60000)
            for key, (cost, path, vals) in sorted(layer.items(), key=lambda kv: kv[1][0]):
                if self._late(0.5):
                    break
                for name, (k, fn, c) in ops_sorted:  # post-freeze-4: cheapest states and ops first
                    if any(kind(v) != k for v in vals[:-1]):
                        continue
                    nv = self._apply(fn, vals)
                    if nv is None or nv[:-1] == vals[:-1]:
                        continue
                    nk = nv[:-1]
                    nc = cost + self.cost_overrides.get(name, c) + self.depth_cost
                    if nk in best and best[nk][0] <= nc:
                        continue  # a cheaper path already reaches these values: keep only the best (Bellman)
                    best[nk] = nxt[nk] = (nc, path + (name,), nv)
                    if len(best) > cap:
                        break
            layer = nxt
            if ys is not None and tuple(ys) in best:
                break  # the targets are reached at this depth; deeper paths cost more and cannot win
            if ys is not None and self.grid_beam and len(layer) > self.grid_beam and all(kind(y) == "grid" for y in ys):
                top = sorted(layer.items(), key=lambda kv: -self._grid_score(kv[0], ys))[:self.grid_beam]
                layer = dict(top)
            elif ys is not None and depth + 1 >= 2 and len(layer) > self.beam:
                # round 4: depth 3 for every kind, expanding only the states closest to the targets (beam)
                top = sorted(layer.items(), key=lambda kv: (-_closeness(kv[0], ys), kv[1][0]))[:self.beam]
                layer = dict(top)
            if not layer:
                break
        return best

    def _prog_bits(self, prog, npool):
        """Round 5: bits to name a program in the search space actually explored: log2(pool size of the step's
        input kind) per known op, log2(number of fitters) plus parameter bits per fitted step."""
        if prog == "identity":
            return 0.0
        tot = 0.0
        for p in prog.split(" . "):
            p = p.strip()
            if p in BITS_OVERRIDES:
                tot += BITS_OVERRIDES[p]
            elif p.startswith("fit:"):
                tot += math.log2(max(2, len(self.fitters))) + _bits_part(p)
            elif p in self.ops:
                tot += math.log2(max(2, npool.get(self.ops[p][0], 2)))
            else:
                tot += _bits_part(p)
        return tot

    def _late(self, frac=1.0):
        import time
        if self._deadline is None:
            return False
        start, total = self._deadline
        return time.time() > start + frac * total

    def _loo_fit(self, fit, xs, ys):
        n = len(ys)
        h = 0
        for i in range(n):
            if self._deadline is not None and self._late(1.0):
                break  # hard stop: the remaining held-out examples count as misses
            tx = xs[:i] + xs[i + 1:]; ty = ys[:i] + ys[i + 1:]
            try:
                g = fit(list(tx), list(ty))
                p = g(xs[i]) if g is not None else None
            except Exception:
                p = None
            h += p is not None and freeze(p) == ys[i]
        return h, n

    def solve(self, examples, query):
        import time
        self._deadline = (time.time(), self.budget_s) if self.budget_s else None
        from . import grids as _grids
        _grids.DEADLINE[0] = time.time() + self.budget_s if self.budget_s else None
        ex = [(freeze(x), freeze(y)) for x, y in examples]
        q = freeze(query)
        xs = tuple(x for x, _ in ex) + (q,)
        ys = tuple(y for _, y in ex)
        n = len(ex)
        cands = []
        S = self.states(xs, ys)
        # a path of known ops that reproduces every example beats any fitted step after a path of the same length
        # (same leave-one-out, higher cost), so fitted steps after ops are skipped once such a path exists
        reached = any(key == ys for key in S) and all(kind(y) == "grid" for y in ys)  # grids only: speed
        # grids: fitted steps after known ops only on the states closest to the targets (share of equal cells),
        # because a cell-rule fit per state is expensive (round 2)
        fit_ok = None
        if all(kind(y) == "grid" for y in ys):
            sims = []
            for key, (cost, path, vals) in S.items():
                if len(path) == 0:
                    continue
                try:
                    if all(G(a).shape == G(b).shape for a, b in zip(key, ys)):
                        sims.append((float(np.mean([(G(a) == G(b)).mean() for a, b in zip(key, ys)])), key))
                except Exception:
                    pass
            sims.sort(key=lambda t: -t[0])
            fit_ok = {k for _, k in sims[:self.grid_fit_top]}
        for key, (cost, path, vals) in S.items():
            depth = len(path)
            if fit_ok is not None and depth >= 1 and key not in fit_ok:
                if key == ys:
                    prog = " . ".join(reversed(path))
                    cands.append((cost, prog, "recognize" if depth == 1 else "compose", (n, n), vals[-1]))
                continue
            prog = " . ".join(reversed(path)) if path else "identity"
            # reach: the path itself produces the targets
            if key == ys:
                kindname = "identity" if depth == 0 else ("recognize" if depth == 1 else "compose")
                cands.append((cost, prog, kindname, (n, n), vals[-1]))
            # fit: known path, then a fitted step (skipped once the time budget is spent: anytime search)
            if depth <= self.fit_depth and not (reached and depth >= 1) and not (depth >= 1 and self._late(0.9)):
                for fname, (fit, fc, kinds) in self.fitters.items():
                    fc = self.cost_overrides.get("fit:" + fname, fc)
                    if self._deadline is not None and self._late(1.0):
                        break
                    if kinds is not None and any(kind(v) not in kinds for v in key):
                        continue
                    try:
                        g = fit(list(key), list(ys))
                    except Exception:
                        g = None
                    if g is None:
                        continue
                    try:
                        ans = g(vals[-1])
                    except Exception:
                        ans = None
                    if ans is None:
                        continue
                    h, t = self._loo_fit(fit, key, ys)
                    kn = "learn" if depth == 0 else "compose+learn"
                    cands.append((cost + fc, f"fit:{fname}" + (" . " + prog if path else ""), kn, (h, t), freeze(ans)))
        # pre-fit: a fitted step, then a known op g (targets mapped back through a checked inverse of g)
        if self.prefit and not reached and not self._late(0.9):
            for gname, inv in INVERSES.items():
                if gname not in self.ops:
                    continue
                k, gfn, gc = self.ops[gname]
                try:
                    pre = tuple(freeze(inv(y)) for y in ys)
                    if any(p is None for p in pre) or any(freeze(gfn(p)) != y for p, y in zip(pre, ys)):
                        continue
                except Exception:
                    continue
                if pre == ys:
                    continue
                for fname, (fit, fc, kinds) in self.fitters.items():
                    fc = self.cost_overrides.get("fit:" + fname, fc)
                    if fname == "lookup" or (kinds is not None and any(kind(v) not in kinds for v in xs[:-1])):
                        continue
                    try:
                        f1 = fit(list(xs[:-1]), list(pre))
                        mid = f1(q) if f1 is not None else None
                        ans = freeze(gfn(mid)) if mid is not None else None
                    except Exception:
                        ans = None
                    if ans is None:
                        continue
                    h, t = self._loo_fit(lambda a, b: (lambda f: None if f is None else (lambda z: (lambda m: None if m is None else gfn(m))(f(z))))(fit(a, [freeze(inv(y)) for y in b])), xs[:-1], ys)
                    cands.append((gc + fc + self.depth_cost, f"{gname} . fit:{fname}", "learn+compose", (h, t), ans))
        if not cands:
            return Answer(refused=True)
        # agreement: how many candidates (distinct programs) give the same answer (a vote across hypotheses)
        from collections import Counter
        votes = Counter(repr(c[4]) for c in cands)
        # round 5: independent routes per answer (different first step of the program)
        routes = {}
        for c in cands:
            routes.setdefault(repr(c[4]), set()).add(c[1].split(" . ")[-1])
        npool = Counter(v[0] for v in self.ops.values())
        db = sum(_bits_value(y) for y in ys)
        scored = []
        for cost, prog, kn, (h, t), ans in cands:
            conf = (h + self.a) / (t + self.a + self.b)
            pb2 = self._prog_bits(prog, npool)
            nroutes = len(routes[repr(ans)])
            mined = any(p.strip().startswith(MINED_PREFIXES) for p in prog.split(" . "))
            depth_ = len(prog.split(" . ")) if prog != "identity" else 0
            if self.mdl == "v2":
                conf *= 1.0 / (1.0 + math.exp(-(db - pb2 - self.mdl_margin) / self.mdl_scale))
                if (depth_ >= 3 or mined) and nroutes < 2:
                    conf *= self.agree_penalty
            elif self.mdl:
                conf *= mdl_factor(prog, ys)
            feat = {"program": prog, "kind": kn, "h": h, "t": t, "n": n, "cost": cost, "depth": len(prog.split(" . ")),
                    "votes": votes[repr(ans)], "ncands": len(cands), "loo_conf": conf, "db": db, "pb2": pb2,
                    "nroutes": nroutes, "mined": mined}
            if self.ranker is not None:
                conf = float(self.ranker.prob(feat))
                scored.append((conf, conf, prog, kn, (h, t), ans, feat))
            else:
                scored.append((conf - cost, conf, prog, kn, (h, t), ans, feat))
        scored.sort(key=lambda r: (r[0], -len(r[2])), reverse=True)
        s = scored[0]
        return Answer(answer=thaw(s[5]), confidence=s[1], program=s[2], kind=s[3], loo=s[4], refused=s[1] < self.threshold,
                      candidates=[(r[2], round(r[1], 3), r[4], thaw(r[5])) for r in scored[:8]],
                      features=[dict(r[6], answer=r[5]) for r in scored[:40]])
