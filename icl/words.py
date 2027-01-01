"""Word-level in-context learning: known operations (task recognition) and fitted mappings (task learning).

Feature maps come from model weights (data/wordvec.npz: Qwen3.5-0.8B embeddings, Glimmer input embeddings and
output-head rows reduced to 256 dims) or are hand-built (letters, length, endings). Known relations come from
two separate sources so they can be measured apart:
  lists    hand-written pairs (icl/wordsets.py), the way PenLogic stores knowledge
  weights  Glimmer's relation heads (nonneural-lm/mechanisms-deep/tables) and embedding offsets
"""
import os, string, json
from functools import lru_cache
import numpy as np
from . import wordsets as WS
from .core import FnLearner

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TABLES = "/home/trevor/Projects/Research/nonneural-lm/mechanisms-deep/tables"


# ---------------------------------------------------------------- feature maps from weights
class Vectors:
    def __init__(self, path=os.path.join(ROOT, "data", "wordvec.npz")):
        z = np.load(path, allow_pickle=True)
        self.words = [str(w) for w in z["words"]]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.rank = z["rank"]
        self.qid = z["qid"]
        self.mats = {}
        for k in ("q08", "glim", "glimout"):
            M = z[k].astype(np.float32)
            M = M - M.mean(0)
            M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-8
            self.mats[k] = M
        self.qid_index = {int(q): i for i, q in enumerate(self.qid)}
        self.cand = np.where(self.rank < 10000)[0]
        self.cmats = {k: M[self.cand] for k, M in self.mats.items()}

    def has(self, w):
        return w in self.index

    def vec(self, space, w):
        i = self.index.get(w)
        return None if i is None else self.mats[space][i]

    def nearest(self, space, v, exclude=(), k=1):
        """Nearest words among the 10,000 most frequent (the decoding vocabulary)."""
        v = np.asarray(v, dtype=np.float32)
        s = self.cmats[space] @ v
        m = min(k + len(exclude), len(s) - 1)
        top = np.argpartition(-s, m)[: m + 1]
        top = top[np.argsort(-s[top])]
        ex = set(exclude)
        out = [self.words[self.cand[i]] for i in top if self.words[self.cand[i]] not in ex]
        return out[:k]


_VEC = None


def vectors():
    global _VEC
    if _VEC is None:
        _VEC = Vectors()
    return _VEC


# ---------------------------------------------------------------- Glimmer relation heads as tables
HEADS = {  # relation -> head table picked on held-out pairs (FINDINGS-DEEP.md section 3)
    "antonym": "L44H16", "next_month": "L44H16", "next_day": "L44H16", "next_number": "L44H16", "plural": "L51H27",
    "past": "L47H9", "ing": "L51H19", "adjective": "L40H27", "language": "L40H27", "singular": "L50H11", "country_of": "L50H12",
}


@lru_cache(None)
def head_table(name):
    z = np.load(os.path.join(TABLES, f"glimmer_head_{name}.npz"))
    V = vectors()
    import json, glob
    qtok = glob.glob("/home/trevor/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/tokenizer.json")[0]
    voc = json.load(open(qtok))["model"]["vocab"]
    inv = {i: s for s, i in voc.items()}

    def dec(i):
        s = inv.get(int(i), "")
        return s[1:] if s.startswith("Ġ") else None

    out = {}
    for s, d, zz in zip(z["src"], z["dst"], z["z"]):
        a, b = dec(s), dec(d)
        if a and b and a.lower() != b.lower():
            out.setdefault(a, []).append((b, float(zz)))
    return out


# ---------------------------------------------------------------- known operations
def _inv(d):
    out = {}
    for a, b in d.items():
        out.setdefault(b, a)
    return out


def _symmetric(d):
    """Antonymy goes both ways: add b -> a for every a -> b not already listed (round 3)."""
    out = dict(d)
    for a, b in d.items():
        out.setdefault(b, a)
    return out


def relation_lists():
    ant = WS.antonyms()
    R = {
        "antonym": _symmetric({a: v[0] for a, v in ant.items()}),
        "plural": WS.PLURAL, "singular": _inv(WS.PLURAL), "past": WS.PAST, "present": _inv(WS.PAST), "ing": WS.ING,
        "comparative": WS.COMPARATIVE, "superlative": WS.SUPERLATIVE, "capital": WS.CAPITAL, "country_of": _inv(WS.CAPITAL),
        "language": WS.LANGUAGE, "adjective": WS.ADJECTIVE, "next_month": WS.NEXT_MONTH, "next_day": WS.NEXT_DAY,
        "prev_day": WS.PREV_DAY, "next_number": WS.NEXT_NUMWORD, "number_digit": WS.NUMWORD_DIGIT,
        "ordinal": WS.NUM_ORDINAL, "female": WS.GENDER, "male": _inv(WS.GENDER),
    }
    return R


def string_ops():
    vow = set("aeiouAEIOU")
    ops = {
        "upper": str.upper, "lower": str.lower, "capitalize": lambda w: w[:1].upper() + w[1:],
        "reverse": lambda w: w[::-1], "first_letter": lambda w: w[:1], "last_letter": lambda w: w[-1:],
        "first2": lambda w: w[:2], "first3": lambda w: w[:3], "last2": lambda w: w[-2:], "last3": lambda w: w[-3:],
        "drop_first": lambda w: w[1:], "drop_last": lambda w: w[:-1], "double": lambda w: w + w,
        "sort_letters": lambda w: "".join(sorted(w)), "no_vowels": lambda w: "".join(c for c in w if c not in vow),
        "vowels_only": lambda w: "".join(c for c in w if c in vow), "length": lambda w: str(len(w)),
        "n_vowels": lambda w: str(sum(c in vow for c in w)), "swap_ends": lambda w: w[-1:] + w[1:-1] + w[:1] if len(w) > 1 else w,
        "rotate_left": lambda w: w[1:] + w[:1], "rotate_right": lambda w: w[-1:] + w[:-1],
        "dedupe": lambda w: "".join(dict.fromkeys(w)), "initial_upper_last": lambda w: w[-1:].upper(),
        "first_upper": lambda w: w[:1].upper(), "identity": lambda w: w,
    }
    for k in range(1, 26):
        ops[f"caesar{k}"] = (lambda k: lambda w: "".join(
            chr((ord(c) - 97 + k) % 26 + 97) if c.islower() else chr((ord(c) - 65 + k) % 26 + 65) if c.isupper() else c for c in w))(k)
    return ops


def case_fold(f):
    def g(w):
        if not isinstance(w, str):
            return None
        y = f(w)
        if y is not None or not w:
            return y
        for v in (w.capitalize(), w.lower(), w.title()):
            if v != w:
                y = f(v)
                if isinstance(y, str):
                    if w.islower():
                        return y.lower()
                    if w.isupper():
                        return y.upper()
                    return y
        return None
    return g


class WordOps:
    """Known operations for task recognition. Sources can be switched on and off for ablations.

    Each known relation R is one operation that answers from every available source in turn:
      lists    hand-written pairs (PenLogic-style knowledge; a subset in the benchmark)
      head     the Glimmer head picked for R (a weight-derived table)
      dir      a stored relation direction: the mean offset y - x over R's known pairs in the embedding space
               where that offset best predicts the known pairs (leave-one-out over the pairs). This is the
               code analogue of a function vector (Todd et al. 2023): one fixed vector per task, added to x.
    Recognition picks R when R's answers match every in-context example.
    """

    def __init__(self, lists=True, weights=True, strings=True, compose=True, list_subset=None, dirs=True, rules=True, wordnet=False):
        self.ops = {}  # name -> (fn, source, cost)
        self.cheap = {}  # the same operations without embedding search, for compositions
        if strings:
            for n, f in string_ops().items():
                self.ops["str:" + n] = (f, "strings", 0.0 if not n.startswith("caesar") else 0.01)
                if not n.startswith("caesar"):
                    self.cheap["str:" + n] = f
        full = relation_lists()
        self.rel = full
        if list_subset is not None:
            self.rel = {r: {a: b for a, b in d.items() if a in list_subset.get(r, d)} for r, d in full.items()}
        for r, d in self.rel.items():
            lst = d if lists else {}
            hf = None
            if weights:
                extra = os.path.join(ROOT, "data", f"head_{r}.json")
                if os.path.exists(extra):  # round 2: heads found for this relation (weights/glimmer_gender_capital_heads.py)
                    hf = self._table_fn(json.load(open(extra))["table"], r, d)
                elif r in HEADS:
                    hf = self._head_fn(HEADS[r], r, d)
            df = self._dir_fn(r, d) if (weights and dirs) else None
            # knowledge as rules: suffix rules induced from the relation's known pairs (regular morphology)
            rf = None
            if lists and rules and len(d) >= 8:
                items = list(d.items())
                half = fit_suffix_rules(items[::2])
                held = items[1::2]
                hits = sum(half(a) == b for a, b in held) if half else 0
                if hits >= 0.6 * len(held):  # rules learned on half the known pairs predict the other half
                    rf = fit_suffix_rules(items)
            if not lst and hf is None and df is None and rf is None:
                continue
            self.ops["rel:" + r] = (self._fuse(lst, hf, df, rf), "fused", 0.01 if lists else 0.02)
            self.cheap["rel:" + r] = self._fuse(lst, hf, None, rf)
        if strings:
            for cname, cyc in (("month", WS.MONTHS), ("day", WS.DAYS), ("numword", WS.NUMWORDS[:13])):
                for step in (1, -1, 2):
                    f = (lambda cyc, step: lambda w: cyc[(cyc.index(w) + step) % len(cyc)] if w in cyc else None)(cyc, step)
                    self.ops[f"cycle:{cname}{step:+d}"] = (f, "strings", 0.0)
                    self.cheap[f"cycle:{cname}{step:+d}"] = f
        # round 4: WordNet relations (hypernym, hyponym, synonym, antonym, part/member, derivational forms, ...)
        if wordnet:
            try:
                from .wordnet_rel import relations as _wnrel
                for r, d in _wnrel().items():
                    f = (lambda d: lambda w: d.get(w))(d)
                    self.ops["wn:" + r] = (f, "wordnet", 0.01)
                    self.cheap["wn:" + r] = f
            except Exception:
                pass
        # round 3: relations and cycles answer regardless of the input's capitalisation, and give the answer back
        # in the input's style ("france" -> "paris", "France" -> "Paris", "FRANCE" -> "PARIS")
        for k in list(self.ops):
            if k.startswith(("rel:", "cycle:", "wn:")):
                f, src, cost = self.ops[k]
                self.ops[k] = (case_fold(f), src, cost)
                if k in self.cheap:
                    self.cheap[k] = case_fold(self.cheap[k])
        self.compose = compose

    @staticmethod
    def _fuse(lst, hf, df, rf=None):
        """Answer from the hand list, else the learned rules (when the relation is rule-like), else the Glimmer
        head, else the stored direction."""
        def f(w):
            if w in lst:
                return lst[w]
            if rf is not None:
                y = rf(w)
                if y is not None:
                    return y
            if hf is not None:
                y = hf(w)
                if y is not None:
                    return y
            if df is not None:
                return df(w)
            return None
        return f

    def _dir_fn(self, rel, pairs):
        V = vectors()
        P = [(a, b) for a, b in pairs.items() if V.has(a) and V.has(b)]
        if len(P) < 3:
            return None
        best = None
        for sp in ("q08", "glim", "glimout"):
            X = np.stack([V.vec(sp, a) for a, _ in P]); Y = np.stack([V.vec(sp, b) for _, b in P])
            D = Y - X
            tot = D.sum(0)
            hits = 0
            for k, (a, b) in enumerate(P[:40]):
                off = (tot - D[k]) / (len(P) - 1)
                t = X[k] + off
                hits += V.nearest(sp, t / (np.linalg.norm(t) + 1e-8), exclude=[a], k=1)[0] == b
            acc = hits / min(len(P), 40)
            if best is None or acc > best[0]:
                best = (acc, sp, tot / len(P))
        acc, sp, off = best
        self.dir_info = getattr(self, "dir_info", {})
        self.dir_info[rel] = (sp, round(acc, 3), len(P))
        if acc < 0.3:
            return None  # the direction does not predict the known pairs: not stored
        # domain gate: apply the direction only to words that look like the relation's known inputs
        X = np.stack([V.vec(sp, a) for a, _ in P])
        cen = X.mean(0); cen /= np.linalg.norm(cen) + 1e-8
        gate = float(np.percentile(X @ cen, 10))

        def make(ogate):
            def f(w):
                v = V.vec(sp, w)
                if v is None or float(v @ cen) < gate:
                    return None
                t = v + off
                for b in V.nearest(sp, t / (np.linalg.norm(t) + 1e-8), exclude=[w], k=5):
                    if ogate(b):
                        return b
                return None
            return f
        return self._validated(make, dict(list(pairs.items())[:30]))

    @staticmethod
    def _out_gate(known):
        """Output-domain gate (round 2): an answer must look like the relation's known outputs (cosine to their
        centroid in the Qwen3.5-0.8B embedding at least the 10th percentile of the known outputs'). This stops
        the capital head answering an adjective ("France" -> "French") when a city is wanted."""
        V = vectors()
        outs = [b for b in set(known.values()) if isinstance(b, str) and V.has(b)]
        if len(outs) < 4:
            return lambda b: True
        X = np.stack([V.vec("q08", b) for b in outs])
        cen = X.mean(0); cen /= np.linalg.norm(cen) + 1e-8
        thr = float(np.percentile(X @ cen, 10))
        return lambda b: (lambda v: v is not None and float(v @ cen) >= thr)(V.vec("q08", b))

    @staticmethod
    def _validated(make, known):
        """Use the output gate only if it answers more of the relation's known pairs correctly (round 2)."""
        if not known:
            return make(lambda b: True)
        items = list(known.items())[:60]
        g = WordOps._out_gate(known)
        f0, f1 = make(lambda b: True), make(g)
        s0 = sum(f0(a) == b for a, b in items); s1 = sum(f1(a) == b for a, b in items)
        return f1 if s1 > s0 else f0

    def _head_fn(self, h, rel, known=None):
        return self._validated(lambda gate: self._head_fn_g(h, rel, gate), known)

    def _head_fn_g(self, h, rel, gate):
        T = head_table(h)

        def f(w):
            c = T.get(w)
            if not c:
                return None
            for b, z in c:
                if rel == "capitalize":
                    if b.lower() == w.lower():
                        return b
                elif b.lower() != w.lower() and gate(b):
                    return b
            return None
        return f

    def _table_fn(self, table, rel, known=None):
        return self._validated(lambda gate: self._table_fn_g(table, gate), known)

    def _table_fn_g(self, table, gate):
        def f(w):
            for b, z in table.get(w, []):
                if b.lower() != w.lower() and z >= 3.0 and gate(b):
                    return b
            return None
        return f

    def learners(self):
        L = []
        for name, (f, src, cost) in self.ops.items():
            L.append(FnLearner(name, (lambda f: lambda ex: f)(f), kind="recognize", cost=cost))
        if self.compose:
            L.append(ComposeLearner(self.cheap))
        return L


class ComposeLearner:
    """Depth-2 compositions of known operations (g after f), chosen on the examples. Costs a little more."""
    kind = "recognize"
    cost = 0.05
    name = "compose"

    def __init__(self, ops):
        self.ops = dict(ops)

    def fit(self, ex):
        x0, y0 = ex[0]
        # first find f candidates whose output on x0 can be mapped by some g to y0
        for fn, f in self.ops.items():
            try:
                m0 = f(x0)
            except Exception:
                m0 = None
            if m0 is None or m0 == x0:
                continue
            for gn, g in self.ops.items():
                if gn == fn:
                    continue
                try:
                    if g(m0) != y0:
                        continue
                    ok = all(g(f(x)) == y for x, y in ex[1:] if f(x) is not None) and all(f(x) is not None for x, _ in ex)
                except Exception:
                    ok = False
                if ok:
                    self.name = f"compose:{gn}∘{fn}"
                    return (lambda f, g: lambda w: (lambda m: None if m is None else g(m))(f(w)))(f, g)
        return None


# ---------------------------------------------------------------- task learning over word inputs
def _edit(x, y):
    """Minimal (strip, add) suffix edit turning x into y: longest common prefix."""
    p = 0
    while p < min(len(x), len(y)) and x[p] == y[p]:
        p += 1
    return (len(x) - p, y[p:])


def fit_suffix_rules(ex):
    """Rule induction for morphology-like mappings: the edit (strip k letters, append s) is predicted from the
    input's ending, most specific matching ending first (a decision list over endings of length 3, 2, 1, 0).
    Also learns prefix edits when every example changes only the start."""
    if not all(isinstance(x, str) and isinstance(y, str) for x, y in ex):
        return None
    edits = [(x, _edit(x, y)) for x, y in ex]
    table = {}
    for x, e in edits:
        for k in (3, 2, 1, 0):
            if len(x) >= k:
                table.setdefault((k, x[len(x) - k:] if k else ""), {}).setdefault(e, 0)
                table[(k, x[len(x) - k:] if k else "")][e] += 1

    def pred(q):
        for k in (3, 2, 1, 0):
            key = (k, q[len(q) - k:] if k else "")
            c = table.get(key)
            if c and len(c) == 1:
                (strip, add), = c.keys()
                if strip > len(q):
                    return None
                return q[: len(q) - strip] + add
        # no consistent rule: majority edit at the most specific level that exists
        for k in (3, 2, 1, 0):
            c = table.get((k, q[len(q) - k:] if k else ""))
            if c:
                (strip, add), n = max(c.items(), key=lambda t: t[1])
                if sum(c.values()) >= 3 and n / sum(c.values()) > 0.6 and strip <= len(q):
                    return q[: len(q) - strip] + add
                return None
        return None
    return pred


def fit_prefix_rules(ex):
    if not all(isinstance(x, str) and isinstance(y, str) for x, y in ex):
        return None
    eds = set()
    for x, y in ex:
        s = 0
        while s < min(len(x), len(y)) and x[-1 - s] == y[-1 - s]:
            s += 1
        eds.add((len(x) - s, y[: len(y) - s]))
    if len(eds) != 1:
        return None
    (strip, add), = eds
    return lambda q: add + q[strip:] if strip <= len(q) else None


def fit_charmap(ex):
    """A per-character substitution learned from aligned examples (same length): a made-up cipher."""
    m = {}
    for x, y in ex:
        if not isinstance(x, str) or not isinstance(y, str) or len(x) != len(y):
            return None
        for a, b in zip(x, y):
            if m.setdefault(a, b) != b:
                return None
    return lambda q: "".join(m[c] for c in q) if all(c in m for c in q) else None


def fit_position_map(ex):
    """Output letters picked from fixed input positions (e.g. 'first + last letter', 'letters 2,4')."""
    if not all(isinstance(x, str) and isinstance(y, str) for x, y in ex):
        return None
    L = {len(y) for _, y in ex}
    if len(L) != 1:
        return None
    n = L.pop()
    if n == 0 or n > 6:
        return None
    plan = []
    for j in range(n):
        cands = None
        for x, y in ex:
            here = {i for i in range(-len(x), len(x)) if x[i] == y[j]}
            cands = here if cands is None else cands & here
        if not cands:
            return None
        plan.append(min(cands, key=lambda i: (abs(i) if i < 0 else i, i < 0)))
    return lambda q: "".join(q[i] for i in plan) if all(-len(q) <= i < len(q) for i in plan) else None


WORD_FEATS = ["len", "vowels", "consonants", "first_ord", "last_ord", "upper", "double_letters", "distinct"]


def word_features(w):
    v = set("aeiou")
    lw = w.lower()
    return np.array([len(w), sum(c in v for c in lw), sum(c.isalpha() and c not in v for c in lw),
                     ord(lw[0]) - 96 if lw[:1].isalpha() else 0, ord(lw[-1]) - 96 if lw[-1:].isalpha() else 0,
                     sum(c.isupper() for c in w), sum(lw[i] == lw[i + 1] for i in range(len(lw) - 1)), len(set(lw))], float)


def fit_word_number(ex, lam=1e-3):
    """Numbers computed from a word: least squares over hand features (length, vowel count, ...), rounded.
    Sparse first: try single features, then pairs, then all (smallest model that fits all examples)."""
    try:
        ys = np.array([float(y) for _, y in ex])
    except (TypeError, ValueError):
        return None
    if not all(isinstance(x, str) for x, _ in ex):
        return None
    X = np.stack([word_features(x) for x, _ in ex])
    n, d = X.shape
    from itertools import combinations
    for size in (1, 2, 3):
        if size + 1 > n:
            break
        for S in combinations(range(d), size):
            A = np.c_[X[:, S], np.ones(n)]
            w, *_ = np.linalg.lstsq(A, ys, rcond=None)
            if np.abs(A @ w - ys).max() < 1e-6:
                wr = np.round(w * 2) / 2

                def pred(q, S=S, w=w):
                    v = float(np.r_[word_features(q)[list(S)], 1] @ w)
                    return str(int(round(v))) if abs(v - round(v)) < 1e-3 else None
                return pred
    return None


def fit_embed_map(space, ridge=1.0, offset_only=False, restrict_outputs=False):
    """Learn y = W x (+ offset) in an embedding space from the examples, decode by nearest word.
    offset_only: the classic vector-offset method (the mean of y - x). Otherwise ridge regression on the
    residual y - x, so with few examples it shrinks to the offset (this is one-step GD from the offset)."""

    def fit(ex):
        V = vectors()
        P = [(V.vec(space, x), V.vec(space, y)) for x, y in ex if V.has(x) and V.has(y)]
        if len(P) < 1 or len(P) < len(ex):
            return None
        Xs = np.stack([p[0] for p in P]); Ys = np.stack([p[1] for p in P])
        off = (Ys - Xs).mean(0)
        if offset_only or len(P) < 2:
            W = None
        else:
            R = Ys - Xs - off
            Xc = Xs - Xs.mean(0)
            # ridge in dual form: W = R^T (Xc Xc^T + r I)^-1 Xc
            K = Xc @ Xc.T
            W = R.T @ np.linalg.solve(K + ridge * np.eye(len(P)), Xc)
            xm = Xs.mean(0)
        outs = [y for _, y in ex]

        def pred(q):
            v = V.vec(space, q)
            if v is None:
                return None
            t = v + off + (W @ (v - xm) if W is not None else 0)
            ex_words = [q] + [x for x, _ in ex]
            return V.nearest(space, t / (np.linalg.norm(t) + 1e-8), exclude=ex_words, k=1)[0]
        return pred
    return fit


def fit_label_knn(space, k=1, method="centroid"):
    """Outputs drawn from a small label set (made-up class labels): classify the query by its embedding,
    nearest class centroid or k-nearest examples. This is task learning in the sense of Pan et al. 2023."""

    def fit(ex):
        V = vectors()
        labels = [y for _, y in ex]
        if len(set(labels)) == len(labels) or len(set(labels)) > max(2, len(ex) // 2):
            return None
        P = [(V.vec(space, x), y) for x, y in ex]
        if any(p[0] is None for p in P):
            return None
        X = np.stack([p[0] for p in P])
        if method == "centroid":
            labs = sorted(set(labels))
            C = np.stack([X[[i for i, y in enumerate(labels) if y == l]].mean(0) for l in labs])
            C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-8

            def pred(q):
                v = V.vec(space, q)
                return None if v is None else labs[int(np.argmax(C @ v))]
        else:
            def pred(q):
                v = V.vec(space, q)
                if v is None:
                    return None
                s = X @ v
                top = np.argsort(-s)[:k]
                from collections import Counter
                return Counter(labels[i] for i in top).most_common(1)[0][0]
        return pred
    return fit


def fit_label_by_feature(ex):
    """Made-up labels that depend on a surface feature (first letter, length, ending): a one-feature
    decision table learned from the examples."""
    labels = [y for _, y in ex]
    if len(set(labels)) == len(labels) or not all(isinstance(x, str) for x, _ in ex):
        return None
    feats = {"len": len, "first": lambda w: w[:1].lower(), "last": lambda w: w[-1:], "vowel_start": lambda w: w[:1].lower() in "aeiou",
             "cap": lambda w: w[:1].isupper(), "len_parity": lambda w: len(w) % 2, "long": lambda w: len(w) > 5}
    for fn, f in feats.items():
        tab = {}
        ok = True
        for x, y in ex:
            if tab.setdefault(f(x), y) != y:
                ok = False
                break
        if ok and len(tab) < len(ex):
            return lambda q, f=f, tab=tab: tab.get(f(q))
    return None


def fit_exact_memory(ex):
    """Pure retrieval: the query already appears among the examples (what an induction head does)."""
    d = {}
    for x, y in ex:
        d.setdefault(x, y)
    return lambda q: d.get(q)


def _fit_wordnet_ex(ex):
    from .wordnet_rel import fit_wordnet
    return fit_wordnet([x for x, _ in ex], [y for _, y in ex])


def word_learners(spaces=("q08", "glim", "glimout"), rules=True, embed=True, labels=True, numbers=True, memory=True, wordnet=True):
    L = []
    if wordnet:  # round 5: WordNet relation chosen by the examples (sense selection)
        L.append(FnLearner("wordnet", _fit_wordnet_ex, kind="recognize", cost=0.01))
    if memory:
        L.append(FnLearner("memory", fit_exact_memory, kind="induce", cost=0.0))
    if rules:
        L += [FnLearner("suffix_rules", fit_suffix_rules, cost=0.02), FnLearner("prefix_rule", fit_prefix_rules, cost=0.02),
              FnLearner("charmap", fit_charmap, cost=0.03), FnLearner("positions", fit_position_map, cost=0.02)]
    if numbers:
        L.append(FnLearner("word_number", fit_word_number, cost=0.02))
    if labels:
        L.append(FnLearner("label_feature", fit_label_by_feature, cost=0.02))
        for s in spaces:
            L.append(FnLearner(f"label_centroid@{s}", fit_label_knn(s), cost=0.03))
            L.append(FnLearner(f"label_1nn@{s}", fit_label_knn(s, k=1, method="knn"), cost=0.035))
    if embed:
        for s in spaces:
            L.append(FnLearner(f"offset@{s}", fit_embed_map(s, offset_only=True), cost=0.05))
        L.append(FnLearner("ridge@q08", fit_embed_map("q08", ridge=1.0), cost=0.06))
    return L


# ---------------------------------------------------------------- round 4: ciphers that generalise to unseen letters
ALPH = "abcdefghijklmnopqrstuvwxyz"


def _letter_map(ex):
    m = {}
    for x, y in ex:
        if not isinstance(x, str) or not isinstance(y, str) or len(x) != len(y):
            return None
        for a, b in zip(x.lower(), y.lower()):
            if a.isalpha() != b.isalpha():
                return None
            if not a.isalpha():
                if a != b:
                    return None
                continue
            if m.setdefault(a, b) != b:
                return None
    return m


def fit_cipher(ex):
    """A letter cipher fitted to the examples that also covers letters the examples never show: a shift
    (Caesar), an affine map (a*i + b mod 26), the reversed alphabet (atbash), or a keyword alphabet (the keyword's
    letters first, then the rest of the alphabet in order). Simplest consistent family wins."""
    m = _letter_map(ex)
    if not m or len(m) < 2:
        return None
    idx = {c: i for i, c in enumerate(ALPH)}
    cands = []
    for a in (1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25):
        for b in range(26):
            if all(ALPH[(a * idx[p] + b) % 26] == c for p, c in m.items()):
                cands.append(("shift" if a == 1 else "affine", {p: ALPH[(a * i + b) % 26] for i, p in enumerate(ALPH)}))
    if not cands:
        # keyword alphabet: plain letter i maps to cipher alphabet position i, where the cipher alphabet is a keyword
        # (distinct letters) followed by the unused letters in order. Try keyword lengths from short to long.
        for L in range(1, 12):
            head = [m.get(ALPH[i]) for i in range(L)]
            if any(h is None for h in head) or len(set(head)) < L:
                continue
            rest = [c for c in ALPH if c not in head]
            table = {ALPH[i]: (head[i] if i < L else rest[i - L]) for i in range(26)}
            if all(table[p] == c for p, c in m.items()):
                cands.append(("keyword", table))
                break
    if not cands:
        return None
    _, table = cands[0]

    def pred(q):
        if not isinstance(q, str):
            return None
        out = []
        for ch in q:
            lo = ch.lower()
            if lo in table:
                t = table[lo]
                out.append(t.upper() if ch.isupper() else t)
            else:
                out.append(ch)
        return "".join(out)
    return pred
