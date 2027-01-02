"""Numeric weights that learn continually without forgetting.

Built on astra's Glimmer features (penlogic/glimmer-v1, read-only: five int8 tables, input/output word tables
and key projections from blocks 0, 26, 51; loaded the way weight_space.Space and episode_fit.py load them).

Every learned linear quantity keeps sufficient statistics, so learning in sequence is the same computation as
learning on everything at once (checked numerically in bench/weights_stream.py):

  SuffRidge         A = XᵀX, b = Xᵀy, n  -> w = (A + lam I)^-1 b           (kernel mixture 5, ridge scorer 39)
  Bank              M = Σ qᵀ(a_correct - mean a)                           (astra's 512x512 correlation memory)
  Scatter adapter   Sw = Σ within-class scatter, Sb = Σ between-class-mean scatter, accumulated per episode;
                    W = top-r generalized eigenvectors of (Sb, Sw + shrinkage) -> low-rank adapter on the
                    frozen space, shared by all domains
  Checker           a small tree ensemble P(answer right | answer features), retrained from scratch on the whole
                    replay store at every sleep (nonlinear: no sufficient statistics; replay + gate instead)
"""
import json
import math
import os
import sys

import numpy as np

PENLOGIC = "/home/trevor/Projects/Research/penlogic/adaptive-chat"
GLIMMER = "/home/trevor/Projects/Research/penlogic/glimmer-v1"
WIDTHS = (512, 256, 256, 256, 512)


# ---------------------------------------------------------------- sufficient-statistic learners
class SuffRidge:
    def __init__(self, d, k=1, lam=1.0):
        self.A = np.zeros((d, d))
        self.b = np.zeros((d, k))
        self.n = 0
        self.lam = lam

    def update(self, X, Y):
        X = np.asarray(X, float)
        Y = np.asarray(Y, float).reshape(len(X), -1)
        self.A += X.T @ X
        self.b += X.T @ Y
        self.n += len(X)
        return self

    def merge(self, other):
        self.A += other.A
        self.b += other.b
        self.n += other.n
        return self

    def solve(self):
        return np.linalg.solve(self.A + self.lam * np.eye(len(self.A)), self.b)

    def state(self):
        return {"A": self.A, "b": self.b, "n": self.n}


class Scatter:
    """Within-class and between-class scatter, accumulated episode by episode (additive)."""

    def __init__(self, d):
        self.Sw = np.zeros((d, d))
        self.Sb = np.zeros((d, d))
        self.nw = 0
        self.nb = 0

    def update(self, X, labels):
        X = np.asarray(X, float)
        labels = np.asarray(labels)
        means = []
        for c in np.unique(labels):
            Z = X[labels == c]
            if len(Z) >= 2:
                D = Z - Z.mean(0)
                self.Sw += D.T @ D
                self.nw += len(Z) - 1
            means.append(Z.mean(0))
        means = np.array(means)
        for i in range(len(means)):
            for j in range(i + 1, len(means)):
                d = means[i] - means[j]
                self.Sb += np.outer(d, d)
                self.nb += 1
        return self

    def adapter(self, r=32, shrink=0.5):
        """W (r x d): directions that separate class means relative to within-class spread (closed form)."""
        d = len(self.Sw)
        if self.nw == 0 or self.nb == 0:
            return None
        Sw = self.Sw / self.nw
        Sb = self.Sb / self.nb
        Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / d * np.eye(d)
        ev, U = np.linalg.eigh(Sw)
        ev = np.maximum(ev, 1e-9)
        Wh = U / np.sqrt(ev)          # whitening: Wh.T Sw Wh = I
        M = Wh.T @ Sb @ Wh
        e2, V = np.linalg.eigh(M)
        idx = np.argsort(-e2)[:r]
        W = (Wh @ V[:, idx]).T        # r x d
        # scale so that the projected between-class spread is comparable to the raw features' norm (1 per channel)
        W *= 1.0 / max(1e-9, np.sqrt(np.mean(np.sum((W @ np.linalg.cholesky(Sb + 1e-9 * np.eye(d))) ** 2, 1))))
        return W, e2[idx]


# ---------------------------------------------------------------- Glimmer feature space (astra's tables)
class GlimmerSpace:
    _inst = None

    def __init__(self, root=GLIMMER):
        terms = json.load(open(os.path.join(root, "terms.json")))
        self.index = {w: i for i, w in enumerate(terms)}
        self.terms = terms
        self.tables = []
        for j, w in enumerate(WIDTHS):
            m = np.fromfile(os.path.join(root, str(j)), dtype=np.int8).reshape(-1, w).astype(np.float32) / 500
            m /= np.maximum(1e-8, np.linalg.norm(m, axis=1, keepdims=True))
            self.tables.append(m)
        self.kernel0 = json.load(open(os.path.join(root, "kernel.json")))  # astra's learned mixture (frozen baseline)

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = GlimmerSpace()
        return cls._inst

    def ids(self, words):
        return [self.index.get(w.lower()) if isinstance(w, str) else None for w in words]

    def feats(self, idx, mix):
        """Concatenated channels scaled by sqrt(mixture weight) (astra's combine())."""
        return np.hstack([self.tables[j][idx] * np.sqrt(max(0.0, float(mix[j]))) for j in range(5)])

    def raw(self, idx):
        return np.hstack([self.tables[j][idx] for j in range(5)])


def kernel_ridge_predict(Fs, ys, Fq, ridge=0.15):
    """astra's few-shot classifier: scores = Fq Fsᵀ (Fs Fsᵀ + 0.15 I)^-1 Y."""
    classes = sorted(set(ys))
    Y = np.array([[c == y for c in classes] for y in ys], float)
    K = Fs @ Fs.T
    S = Fq @ Fs.T @ np.linalg.solve(K + ridge * np.eye(len(K)), Y)
    return S, classes


class CategoryLearner:
    """Few-shot word categories on the Glimmer space: a kernel mixture (5 weights) and a low-rank adapter, both
    from sufficient statistics accumulated over labelled support sets (an episode's own examples: no query
    labels are needed)."""

    def __init__(self, r=32, beta=1.0, use_adapter=True, use_mix=True):
        self.space = GlimmerSpace.get()
        self.mix = SuffRidge(5, 1, lam=1.0)
        self.scatter = Scatter(sum(WIDTHS))
        self.r, self.beta = r, beta
        self.use_adapter, self.use_mix = use_adapter, use_mix
        self._solved = None
        self.episodes = 0

    def update(self, idx, labels):
        """One support set: word rows and their labels (>= 2 classes)."""
        idx = list(idx)
        labels = list(labels)
        if len(set(labels)) < 2:
            return self
        X = self.space.raw(idx)
        self.scatter.update(X, labels)
        # kernel-mixture statistics: leave-one-out inside the support set, one score column per channel
        rows, ys = [], []
        classes = sorted(set(labels))
        for i in range(len(idx)):
            others = [j for j in range(len(idx)) if j != i]
            if len({labels[j] for j in others}) < len(classes):
                continue
            per = []
            for ch in range(5):
                T = self.space.tables[ch]
                S, cl = kernel_ridge_predict(T[[idx[j] for j in others]], [labels[j] for j in others], T[[idx[i]]])
                per.append(S[0])
            per = np.array(per).T            # classes x 5
            per = per - per.mean(0, keepdims=True)
            rows.append(per)
            ys.append(np.array([c == labels[i] for c in cl], float) - 1.0 / len(cl))
        if rows:
            self.mix.update(np.vstack(rows), np.concatenate(ys))
        self.episodes += 1
        self._solved = None
        return self

    def solve(self):
        if self._solved is None:
            if self.use_mix and self.mix.n > 0:
                w = np.maximum(0, self.mix.solve()[:, 0])
                w = w * 2 / w.sum() if w.sum() > 0 else np.array(self.space.kernel0)
            else:
                w = np.array(self.space.kernel0)
            A = self.scatter.adapter(self.r) if self.use_adapter else None
            self._solved = (w, None if A is None else A[0])
        return self._solved

    def features(self, idx):
        w, W = self.solve()
        F = self.space.feats(idx, w)
        if W is not None:
            Z = self.space.raw(idx) @ W.T
            Z /= max(1e-9, np.sqrt(self.r))
            F = np.hstack([F, np.sqrt(self.beta) * Z])
        return F

    def classify(self, support_idx, labels, query_idx):
        Fs = self.features(support_idx)
        Fq = self.features(query_idx)
        S, classes = kernel_ridge_predict(Fs, labels, Fq)
        return [classes[i] for i in S.argmax(1)], S

    def __getstate__(self):
        # the Glimmer tables (astra's files) are not part of the learned state; versions pickled before this
        # (freeze-1 .. freeze-3b) carried a 100+ MB copy of them each
        d = dict(self.__dict__)
        d.pop("space", None)
        d["_solved"] = None
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        if "space" not in d:
            self.space = GlimmerSpace.get()

    def save(self, path):
        np.savez_compressed(path, mixA=self.mix.A, mixb=self.mix.b, mixn=self.mix.n, Sw=self.scatter.Sw, Sb=self.scatter.Sb,
                            nw=self.scatter.nw, nb=self.scatter.nb, episodes=self.episodes, r=self.r, beta=self.beta)

    @classmethod
    def load(cls, path, **kw):
        z = np.load(path)
        c = cls(r=int(z["r"]), beta=float(z["beta"]), **kw)
        c.mix.A, c.mix.b, c.mix.n = z["mixA"], z["mixb"], int(z["mixn"])
        c.scatter.Sw, c.scatter.Sb, c.scatter.nw, c.scatter.nb = z["Sw"], z["Sb"], int(z["nw"]), int(z["nb"])
        c.episodes = int(z["episodes"])
        return c

    def copy(self):
        c = CategoryLearner.__new__(CategoryLearner)
        c.__dict__.update(self.__dict__)
        c.mix = SuffRidge(5, 1, 1.0); c.mix.A = self.mix.A.copy(); c.mix.b = self.mix.b.copy(); c.mix.n = self.mix.n
        c.scatter = Scatter.__new__(Scatter)
        c.scatter.Sw = self.scatter.Sw.copy(); c.scatter.Sb = self.scatter.Sb.copy()
        c.scatter.nw, c.scatter.nb = self.scatter.nw, self.scatter.nb
        c._solved = None
        return c


# ---------------------------------------------------------------- weights used by the icl stream
KINDS = ["identity", "recognize", "compose", "learn", "compose+learn", "learn+compose", "sequence"]
DOMS = ["lists", "strings", "numbers", "grids", "words"]


def answer_features(a, examples, query, domain):
    from .engine import C, split_program
    prog = a.program or ""
    parts = split_program(prog)
    try:
        pb = sum(C._bits_part(p) for p in parts)
        db = sum(C._bits_value(C.freeze(y)) for _, y in examples)
    except Exception:
        pb, db = 0.0, 0.0
    h, t = (list(a.loo) + [0, 0])[:2] if a.loo else (0, 0)
    cands = a.candidates or []
    same = sum(1 for c in cands[:8] if len(c) >= 4 and repr(c[3]) == repr(a.answer)) / max(1, min(8, len(cands)))
    second = cands[1][1] if len(cands) > 1 and len(cands[1]) > 1 else 0.0
    f = [float(a.confidence or 0), h, t, h / max(1, t), len(examples), len(parts), pb, db, db - pb,
         float(any(p.startswith("fit:") for p in parts)), float(any(p.startswith(("lib:", "fit:lib:")) for p in parts)),
         float(a.refused), len(cands), same, float(a.confidence or 0) - float(second or 0),
         float(any(p.startswith(("rel:", "wn:")) for p in parts) or not prog.count(":"))]
    f += [float(a.kind == k) for k in KINDS]
    f += [float(domain == d) for d in DOMS]
    return f


MIN_DOMAIN_ROWS = 20


class Checker:
    """P(answer right | features): gradient-boosted trees retrained from scratch on all rows (replay). It only
    overrides icl's decision in domains it has at least MIN_DOMAIN_ROWS training rows for (dev run 1: trained on
    lists/strings/numbers, it refused right grid answers, a domain it had never seen)."""

    def __init__(self):
        self.domain_rows = {}
        self.model = None
        self.t_refuse = 0.0   # answered with p below this -> refused
        self.t_accept = 1.1   # refused with p at or above this -> answered
        self.n = 0

    def fit(self, X, y, seed=0, domains=None):
        from collections import Counter as _C
        self.domain_rows = dict(_C(domains or []))
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.model_selection import StratifiedKFold
        X = np.asarray(X, float); y = np.asarray(y, int)
        self.n = len(y)
        if len(y) < 40 or len(set(y)) < 2 or min(np.bincount(y)) < 5:
            self.model = None
            return self
        mk = lambda: GradientBoostingClassifier(n_estimators=60, max_depth=2, learning_rate=0.1, subsample=0.8, random_state=seed)
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            m = mk().fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        refused = X[:, 11] > 0.5
        answered_base = ~refused
        best = (0.0, 0.0, 1.1)
        for tr_ in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
            for ta in [1.1, 0.95, 0.9, 0.85, 0.8]:
                ans = (answered_base & (p >= tr_)) | (refused & (p >= ta))
                score = (ans & (y == 1)).sum() - 2.0 * (ans & (y == 0)).sum()
                base = (answered_base & (y == 1)).sum() - 2.0 * (answered_base & (y == 0)).sum()
                if score - base > best[0]:
                    best = (score - base, tr_, ta)
        self.t_refuse, self.t_accept = best[1], best[2]
        self.model = mk().fit(X, y) if best[0] > 0 else None
        self.cv_gain = best[0]
        return self

    def apply(self, a, feats, domain=None):
        if self.model is None or a.answer is None:
            return a
        if self.domain_rows.get(domain, 0) < MIN_DOMAIN_ROWS:
            return a  # no evidence about this domain yet: leave icl's own decision alone
        p = float(self.model.predict_proba(np.asarray([feats], float))[0, 1])
        if not a.refused and p < self.t_refuse:
            a.refused = True
            a.program = (a.program or "") + " [checker refused p=%.2f]" % p
        elif a.refused and p >= self.t_accept:
            a.refused = False
            a.program = (a.program or "") + " [checker accepted p=%.2f]" % p
        return a


def _is_label_task(examples):
    ys = [y for _, y in examples]
    xs = [x for x, _ in examples]
    if not all(isinstance(x, str) and isinstance(y, str) for x, y in examples):
        return False
    return 2 <= len(set(ys)) < len(ys)


class WeightState:
    """The numeric weights in the icl stream: the category learner's statistics, the checker, and the rows the
    checker is trained on. Versioned under weights/wNNN."""

    def __init__(self, root, ref=None):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.vid = "w000"
        self.cat = None
        self.checker = Checker()
        self.rows = []         # (features, label, domain)
        self.seen = set()      # episode numbers already turned into checker rows / category statistics
        head = os.path.join(root, "HEAD")
        if os.path.exists(head):
            self._load(open(head).read().strip())

    # -- persistence
    def _dir(self, vid):
        return os.path.join(self.root, vid)

    def _load(self, vid):
        import pickle
        with open(os.path.join(self._dir(vid), "state.pkl"), "rb") as f:
            d = pickle.load(f)
        self.__dict__.update(d)
        self.vid = vid

    def commit(self):
        import pickle
        os.makedirs(self._dir(self.vid), exist_ok=False)
        d = {k: v for k, v in self.__dict__.items() if k != "root"}
        with open(os.path.join(self._dir(self.vid), "state.pkl"), "wb") as f:
            pickle.dump(d, f)
        with open(os.path.join(self.root, "HEAD"), "w") as f:
            f.write(self.vid)

    def ref(self):
        return {"wvid": self.vid}

    def summary(self):
        return {"wvid": self.vid, "checker_rows": len(self.rows), "checker_on": self.checker.model is not None,
                "t_refuse": self.checker.t_refuse, "t_accept": self.checker.t_accept,
                "cv_gain": getattr(self.checker, "cv_gain", None),
                "category_episodes": self.cat.episodes if self.cat is not None else 0}

    # -- use
    def fitters(self):
        """Extra icl fitters: few-shot word categories on the Glimmer space with the learned mixture + adapter."""
        cat = self.cat
        if cat is None:
            # before any consolidation: astra's frozen learner (kernel.json mixture, no adapter)
            if not hasattr(WeightState, "_frozen"):
                WeightState._frozen = CategoryLearner(use_adapter=False, use_mix=False)
            cat = WeightState._frozen

        def fit(xs, ys):
            if not all(isinstance(x, str) for x in xs) or not all(isinstance(y, str) for y in ys):
                return None
            if not (2 <= len(set(ys)) < len(ys)):
                return None
            idx = cat.space.ids(xs)
            if any(i is None for i in idx):
                return None

            def predict(q):
                if not isinstance(q, str):
                    return None
                qi = cat.space.ids([q])[0]
                if qi is None:
                    return None
                return cat.classify(idx, list(ys), [qi])[0][0]
            return predict
        return {"glimmer_cat": (fit, 0.05, ("str",))}

    def check(self, a, examples, query, domain=None):
        return self.checker.apply(a, answer_features(a, examples, query, domain), domain)

    # -- sleep
    def consolidate(self, store, dev, system, version):
        import copy as _copy
        from .consolidate import held_back
        new = WeightState.__new__(WeightState)
        new.__dict__.update(self.__dict__)
        new.rows = list(self.rows)
        new.seen = set(self.seen)
        new.cat = self.cat.copy() if self.cat is not None else None
        new.checker = Checker()
        new.vid = "w%03d" % (int(self.vid[1:4]) + 1)
        for r in store:
            if r["n"] in new.seen or held_back(r) or r.get("source") != "stream":
                continue
            new.seen.add(r["n"])
            ex = [tuple(p) for p in r["examples"]]
            # category statistics from the episode's own labelled examples (no query label needed)
            if _is_label_task(ex):
                if new.cat is None:
                    new.cat = CategoryLearner()
                idx = new.cat.space.ids([x for x, _ in ex])
                keep = [(i, y) for i, (x, y) in zip(idx, ex) if i is not None]
                if len({y for _, y in keep}) >= 2:
                    new.cat.update([i for i, _ in keep], [y for _, y in keep])
            # checker rows: the episode as a leave-one-out task with a known answer, answered by the candidate
            if len(ex) >= 3:
                a, _ = system.engine.solve(version if system.mode in ("library", "full") else None, ex[:-1], ex[-1][0],
                                           extra=self.fitters(), extra_key=self.vid)
                from .store import plain
                from .engine import freeze
                ok = a.answer is not None and plain(freeze(a.answer)) == plain(freeze(ex[-1][1]))
                new.rows.append((answer_features(a, ex[:-1], ex[-1][0], r.get("domain")), int(ok), r.get("domain")))
        if new.rows:
            X = [f for f, _, _ in new.rows]
            y = [l for _, l, _ in new.rows]
            new.checker.fit(X, y, domains=[d for _, _, d in new.rows])
        return new
