"""The slow system's symbolic weights: library entries and cost priors, versioned.

Entry (append-only, entries.jsonl): {"id", "parts": [op names in application order], "fit": fitter name or None,
"home": input kind, "carrier": None or a lift name, "source": id of the entry it was lifted/abstracted from,
"template": None or {"slot": i, "fillers": [...]} for anti-unified entries, "origin": {domains, support, gain}}.
A template entry expands into one op per filler at load time.

Version (versions/vNNN.json): {"vid", "parent", "active": [entry ids], "costs": {name: search cost},
"bits": {name: description bits}, "counts": {...}, "weights": {...}, "gate": {...}}. Loading a version =
building its ops/fitters from the active entries (Version.ops_and_fitters) and passing costs/bits to icl.
"""
import json
import math
import os

from .engine import base_registry, freeze, kind, C
from .store import AppendOnlyLog

# ---------------------------------------------------------------- typed generic forms (carriers)
# A carrier views a value of one kind as a value of the entry's home kind, applies the entry, and maps back.


def _digits(n):
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        return None
    return tuple(int(c) for c in str(n))


def _from_digits(t):
    if isinstance(t, int) and not isinstance(t, bool):
        return t
    if isinstance(t, tuple) and t and all(isinstance(d, int) and not isinstance(d, bool) and 0 <= d <= 9 for d in t):
        return int("".join(map(str, t)))
    return None


def _letters(l):
    if isinstance(l, tuple) and l and all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < 26 for x in l):
        return "".join(chr(97 + x) for x in l)
    return None


def _from_letters(s):
    if isinstance(s, int) and not isinstance(s, bool):
        return s
    if isinstance(s, str) and s and all("a" <= c <= "z" for c in s):
        return tuple(ord(c) - 97 for c in s)
    return None


def _chars(s):
    return tuple(s) if isinstance(s, str) and s else None


def _from_chars(t):
    if isinstance(t, (int, str)) and not isinstance(t, bool):
        return t
    if isinstance(t, tuple) and all(isinstance(c, str) and len(c) == 1 for c in t):
        return "".join(t)
    return None


def _digitstr(n):
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        return None
    return str(n)


def _from_digitstr(s):
    if isinstance(s, int) and not isinstance(s, bool):
        return s
    if isinstance(s, str) and s and s.isdigit():
        return int(s)
    return None


def _is_grid(g):
    return isinstance(g, tuple) and g and all(isinstance(r, tuple) for r in g)


def _valid_grid(g):
    """An ARC-style grid: rectangular, cells are ints 0-9 (icl's grid code assumes this)."""
    return (_is_grid(g) and len({len(r) for r in g}) == 1 and len(g[0]) > 0 and
            all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 9 for r in g for x in r))


def _rows_map(f):
    def g(grid):
        if not _is_grid(grid):
            return None
        out = []
        for r in grid:
            v = f(r)
            if not isinstance(v, tuple) or not all(isinstance(x, int) and not isinstance(x, bool) for x in v):
                return None
            out.append(v)
        out = tuple(out)
        return out if _valid_grid(out) else None
    return g


def _cols_map(f):
    rm = _rows_map(f)

    def g(grid):
        if not _is_grid(grid):
            return None
        t = tuple(zip(*grid))
        r = rm(t)
        if r is None:
            return None
        r = tuple(zip(*r))
        return r if _valid_grid(r) else None
    return g


def _seq_rows(f):
    def g(grid):
        if not _is_grid(grid):
            return None
        v = f(tuple(grid))
        return v if _valid_grid(v) else None
    return g


def _row1(l):
    if isinstance(l, tuple) and l and all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 9 for x in l):
        return (l,)
    return None


def _from_row1(g):
    if isinstance(g, int) and not isinstance(g, bool):
        return g
    if _is_grid(g) and len(g) == 1:
        return g[0]
    return None


def _map_list(f):
    def g(l):
        if not isinstance(l, tuple) or not l or not all(isinstance(x, int) and not isinstance(x, bool) for x in l):
            return None
        out = []
        for x in l:
            v = f(x)
            if not isinstance(v, int) or isinstance(v, bool):
                return None
            out.append(v)
        return tuple(out)
    return g


def _map_cells(f):
    def g(grid):
        if not _valid_grid(grid):
            return None
        out = []
        for r in grid:
            row = []
            for x in r:
                v = f(x)
                if not isinstance(v, int) or isinstance(v, bool):
                    return None
                row.append(v)
            out.append(tuple(row))
        out = tuple(out)
        return out if _valid_grid(out) else None
    return g


def _as_is(v):
    """Back-conversion that keeps the home kind's result: a list (tuple of ints) or an int."""
    if isinstance(v, int) and not isinstance(v, bool):
        return v
    if isinstance(v, tuple) and v and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
        return v
    return None


def _rows_to_list(cols=False):
    def wrap(f):
        def g(grid):
            if not _valid_grid(grid):
                return None
            rows = tuple(zip(*grid)) if cols else grid
            out = []
            for r in rows:
                v = f(tuple(r))
                if not isinstance(v, int) or isinstance(v, bool):
                    return None
                out.append(v)
            return tuple(out)
        return g
    return wrap


# carrier name -> (home kind, target kind, wrapper(f) -> g)
def _wrap(to, back):
    def w(f):
        def g(v):
            h = to(v)
            if h is None:
                return None
            r = f(h)
            if r is None:
                return None
            return back(freeze(r))
        return g
    return w


CARRIERS = {
    "str.chars": ("list", "str", _wrap(_chars, _from_chars)),
    "int.digits": ("list", "int", _wrap(_digits, _from_digits)),
    "grid.rows": ("list", "grid", _rows_map),
    "grid.cols": ("list", "grid", _cols_map),
    "grid.seq": ("list", "grid", _seq_rows),
    "list.letters": ("str", "list", _wrap(_letters, _from_letters)),
    "int.digitstr": ("str", "int", _wrap(_digitstr, _from_digitstr)),
    "list.row1": ("grid", "list", _wrap(_row1, _from_row1)),
    "list.map": ("int", "list", _map_list),
    # round 2: carriers that change kind (a list op on a number's digits returns a list; a list -> int op on each
    # grid row or column returns a list), so lifted steps compose with the target domain's own ops
    "int.digits>list": ("list", "int", _wrap(_digits, _as_is)),
    "grid.rows>list": ("list", "grid", _rows_to_list(False)),
    "grid.cols>list": ("list", "grid", _rows_to_list(True)),
    "grid.cells": ("int", "grid", _map_cells),
}

PROBES = {
    "str": ["banana", "letter", "abcab", "zebra"],
    "int": [3142, 907, 55, 12021],
    "list": [(3, 1, 4, 1, 5), (2, 7, 1, 8, 2, 8), (9, 0, 3), (4, 4, 2, 6)],
    "grid": [((1, 0, 2), (0, 3, 0), (4, 0, 5)), ((1, 1, 0, 2), (0, 2, 2, 0)), ((5, 0), (0, 6), (7, 7))],
}


_CODE = {}
SAFE_BUILTINS = {n: getattr(__import__("builtins"), n) for n in (
    "abs all any bool chr dict divmod enumerate filter float frozenset int isinstance len list map max min ord "
    "range reversed round set sorted str sum tuple zip iter next Exception ValueError TypeError IndexError "
    "KeyError ZeroDivisionError StopIteration").split()}


def code_fn(src):
    """A program from the statement-sequence synthesiser (parts/code stmt9, core/synth_code.py): `def f(arg0)` in
    plain Python over the standard modules it imports. It runs with a small set of builtins and no I/O; values
    come in as icl's tuples and go out frozen."""
    if src not in _CODE:
        import collections, heapq, itertools, math, re as _re, statistics
        mods = {"math": math, "collections": collections, "statistics": statistics, "itertools": itertools,
                "re": _re, "heapq": heapq}

        def _imp(name, *a, **k):
            if name in mods:
                return mods[name]
            raise ImportError(name)
        g = {"__builtins__": dict(SAFE_BUILTINS, __import__=_imp)}
        try:
            exec(compile(src, "<synth>", "exec"), g)
            fn = g.get("f")
        except Exception:
            fn = None

        def run(v, fn=fn):
            if fn is None:
                return None
            try:
                arg = [list(x) if isinstance(x, tuple) else x for x in v] if isinstance(v, tuple) else v
                return freeze(fn(arg))
            except Exception:
                return None
        _CODE[src] = run
    return _CODE[src]


def _guard(f):
    """Outputs must be values icl's search can hold: grids must be valid ARC grids, no floats that aren't finite."""
    def g(v):
        r = f(v)
        if r is None:
            return None
        if isinstance(r, tuple) and r and all(isinstance(x, tuple) for x in r) and not _valid_grid(r):
            return None
        if isinstance(r, float) and r != r:
            return None
        return r
    return g


def chain(fns):
    def f(v):
        for fn in fns:
            v = fn(v)
            if v is None:
                return None
            v = freeze(v)
        return v
    return f


class Library:
    """Append-only entries + versions on disk."""

    def __init__(self, root):
        self.root = root
        os.makedirs(os.path.join(root, "versions"), exist_ok=True)
        self.log = AppendOnlyLog(os.path.join(root, "entries.jsonl"))
        self.entries = {r["id"]: r for r in self.log}
        self._reg = None
        self.versions = {}

    @property
    def registry(self):
        if self._reg is None:
            self._reg = base_registry()
        return self._reg

    def add_entry(self, e):
        key = self.key(e)
        for r in self.entries.values():
            if self.key(r) == key:
                return r
        e = dict(e)
        e["id"] = "L%d" % len(self.entries)
        r = self.log.append(e)
        self.entries[r["id"]] = r
        return r

    @staticmethod
    def key(e):
        return json.dumps([e.get("parts"), e.get("fit"), e.get("carrier"), e.get("template"), e.get("home"), e.get("view")], sort_keys=True)

    # ------------------------------------------------ building functions
    def ensure_resolve(self):
        """Fill synth.RESOLVE: icl list ops and num ops by name, and every plain list-home library entry as lib:Lx
        (grammar specs can take those as arguments)."""
        from . import synth as SY
        for n, (k, fn, c) in self.registry.items():
            if (k == "list" and n.startswith("list:")) or (k == "int" and n.startswith("num:")):
                SY.RESOLVE.setdefault(n, fn)
        for eid, e in self.entries.items():
            if e.get("home") == "list" and not e.get("carrier") and not e.get("fit") and not e.get("template"):
                if ("lib:" + eid) not in SY.RESOLVE:
                    SY.RESOLVE["lib:" + eid] = (lambda e=e: (lambda t: (self.entry_fn(e) or (lambda _: None))(t)))()
        return SY.RESOLVE

    def part_fn(self, p):
        if p.startswith("code:"):
            return code_fn(p[5:])
        if p.startswith("synth:"):
            from .synth import build
            self.ensure_resolve()
            return build(json.loads(p[6:]))
        if p.startswith("lib:"):
            return self.entry_fn(self.entries[p[4:].split("[")[0]], p)
        r = self.registry.get(p)
        return None if r is None else r[1]

    def entry_fn(self, e, name=None):
        """Known-op entry -> callable (for template entries, `name` carries the filler: lib:L3[filler])."""
        parts = list(e["parts"])
        if e.get("template"):
            filler = name.split("[", 1)[1][:-1] if name and "[" in name else None
            if filler is None:
                return None
            parts[e["template"]["slot"]] = filler
        fns = [self.part_fn(p) for p in parts]
        if any(f is None for f in fns):
            return None
        f = chain(fns)
        if e.get("carrier"):
            f = CARRIERS[e["carrier"]][2](f)
        return _guard(f)

    def names(self, e):
        """Op names an entry contributes (one per filler for templates)."""
        if e.get("template"):
            return ["lib:%s[%s]" % (e["id"], f) for f in e["template"]["fillers"]]
        return ["lib:" + e["id"]]

    def target_kind(self, e):
        return CARRIERS[e["carrier"]][1] if e.get("carrier") else e["home"]

    def save_version(self, v, head=True):
        path = os.path.join(self.root, "versions", "%s.json" % v.vid)
        if os.path.exists(path):
            raise ValueError("versions are immutable: " + v.vid)
        with open(path, "w") as f:
            json.dump(v.to_json(), f, indent=1, sort_keys=True)
        self.versions[v.vid] = v
        if head:
            self.set_head(v.vid)

    def set_head(self, vid):
        with open(os.path.join(self.root, "HEAD"), "w") as f:
            f.write(vid)

    def head(self):
        p = os.path.join(self.root, "HEAD")
        if not os.path.exists(p):
            return None
        vid = open(p).read().strip()
        return self.load_version(vid)

    def load_version(self, vid):
        if vid not in self.versions:
            d = json.load(open(os.path.join(self.root, "versions", vid + ".json")))
            self.versions[vid] = Version.from_json(self, d)
        return self.versions[vid]


class Version:
    def __init__(self, lib, vid, parent=None, active=(), costs=None, bits=None, counts=None, weights=None, gate=None, note="",
                 rep=None):
        self.lib, self.vid, self.parent = lib, vid, parent
        self.active = list(active)
        self.costs = dict(costs or {})
        self.bits = dict(bits or {})
        self.counts = dict(counts or {})
        self.weights = dict(weights or {})
        self.gate = dict(gate or {})
        self.note = note
        self.rep = rep            # round 2: file (under library/rep/) with consolidated ridge clusters, or None
        self._rep_clusters = None
        self._built = None

    def to_json(self):
        return {"vid": self.vid, "parent": self.parent, "active": self.active, "costs": self.costs, "bits": self.bits,
                "counts": self.counts, "weights": self.weights, "gate": self.gate, "note": self.note,
                "rep": self.rep, "icl_commit": os.environ.get("ICL_COMMIT", "freeze-6")}

    @classmethod
    def from_json(cls, lib, d):
        return cls(lib, d["vid"], d.get("parent"), d.get("active", []), d.get("costs"), d.get("bits"), d.get("counts"),
                   d.get("weights"), d.get("gate"), d.get("note", ""), d.get("rep"))

    def derive(self, vid, **kw):
        d = self.to_json()
        d.update(kw)
        d["vid"] = vid
        d["parent"] = self.vid
        return Version.from_json(self.lib, d)

    def ops_and_fitters(self):
        if self._built is not None:
            return self._built
        ops, fitters = {}, {}
        for eid in self.active:
            e = self.lib.entries[eid]
            tk = self.lib.target_kind(e)
            if e.get("fit"):
                fit = _entry_fitter(self.lib, e)
                if fit is not None:
                    base_fit = C.FITTERS.get(e["fit"])
                    kinds = (tk,)
                    fitters["lib:" + eid] = (fit, self.costs.get("fit:lib:" + eid, 0.03), kinds)
                continue
            for name in self.lib.names(e):
                fn = self.lib.entry_fn(e, name)
                if fn is not None:
                    ops[name] = (tk, fn, self.costs.get(name, 0.015))
        for i, c in enumerate(self.rep_clusters()):
            from .repweights import RepMemory
            fitters["rep%d" % i] = (RepMemory().fitter(c), self.costs.get("fit:rep%d" % i, 0.04),
                                    ({"grid": "grid", "list": "list", "int": "int", "list_int": "list"}[c["route"]],))
        self._built = (ops, fitters)
        return self._built

    def rep_clusters(self):
        if self._rep_clusters is None:
            self._rep_clusters = []
            if self.rep:
                import pickle
                with open(os.path.join(self.lib.root, "rep", self.rep), "rb") as f:
                    self._rep_clusters = pickle.load(f)
        return self._rep_clusters


def synth_fitter(spec, view):
    """A synthesized primitive with a per-task constant, seen through one view (list / letters / digits / rows)."""
    from .synth import fit_const, _apply_fitted, views
    to, back, tk = views()[view]

    def fit(xs, ys):
        xv = [to(freeze(x)) for x in xs]
        yv = [to(freeze(y)) for y in ys]
        if any(v is None for v in xv) or any(v is None for v in yv):
            return None
        cands = [c for c in fit_const(spec, xv, yv)
                 if all(back(freeze(_apply_fitted(spec, x, c))) == freeze(y) for x, y in zip(xv, ys)
                        if _apply_fitted(spec, x, c) is not None)]
        if len(cands) != 1:
            return None
        c = cands[0]

        def predict(q):
            v = to(freeze(q))
            if v is None:
                return None
            r = _apply_fitted(spec, v, c)
            return None if r is None else back(freeze(r))
        return predict
    return fit


def _entry_fitter(lib, e):
    """A path of known ops followed by a fitted step, as one fitter (a macro-fitter)."""
    if str(e.get("fit", "")).startswith("synth:"):
        return synth_fitter(json.loads(e["fit"][6:]), e.get("view", "list"))
    base = C.FITTERS.get(e["fit"])
    if base is None:
        return None
    fit0 = base[0]
    fns = [lib.part_fn(p) for p in e["parts"]]
    if any(f is None for f in fns):
        return None
    pre = chain(fns) if fns else (lambda v: v)
    if e.get("carrier"):
        return None  # lifted fitters are not supported

    def fit(xs, ys):
        mids = [pre(freeze(x)) for x in xs]
        if any(m is None for m in mids):
            return None
        g = fit0(mids, ys)
        if g is None:
            return None

        def predict(q):
            m = pre(freeze(q))
            return None if m is None else g(m)
        return predict
    return fit
