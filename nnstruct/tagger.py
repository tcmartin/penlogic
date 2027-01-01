"""Averaged-perceptron POS tagger: one class per UPOS|XPOS pair, greedy left to right,
then a second pass that also sees the first pass's tags to the right."""
import json
import os
import re
import zlib

import array

from .perceptron import Table, lib, ptr, zeros, np
from . import wordfeat

K = 32   # static feature slots per token (feature version 1)
KV = {1: 32, 2: 40}


def norm(w):
    w = w.lower()
    if any(ch.isdigit() for ch in w):
        w = re.sub(r"\d", "0", w)
    return w


def shape(w):
    s = re.sub(r"[A-Z]", "X", w)
    s = re.sub(r"[a-z]", "x", s)
    s = re.sub(r"\d", "d", s)
    return re.sub(r"(.)\1{2,}", r"\1\1", s)


def H(tid, s):
    return (tid << 32) | zlib.crc32(s.encode("utf-8", "surrogatepass"))


def sent_feats(forms, amb=None, fv=1):
    """Static features (K per token) for one sentence. amb: word -> ambiguity-class string."""
    n = len(forms)
    low = [norm(w) for w in forms]
    pad = ["<s2>", "<s1>"] + low + ["</s1>", "</s2>"]
    out = [[0] * KV[fv] for _ in range(n)]
    cl = [wordfeat.cluster(w) for w in low]
    for i, w in enumerate(forms):
        lw = low[i]
        p = i + 2
        f = out[i]
        f[0] = H(0, "b")
        f[1] = H(1, lw)
        f[2] = H(2, lw[-3:])
        f[3] = H(3, lw[-1:]); f[4] = H(4, lw[-2:]); f[5] = H(5, lw[-4:])
        f[6] = H(6, lw[:1]); f[7] = H(7, lw[:3])
        f[8] = H(8, shape(w))
        f[9] = H(9, pad[p - 1]); f[10] = H(10, pad[p - 2]); f[11] = H(11, pad[p + 1]); f[12] = H(12, pad[p + 2])
        f[13] = H(13, pad[p - 1][-3:]); f[14] = H(14, pad[p + 1][-3:])
        f[15] = H(15, pad[p - 1] + " " + lw); f[16] = H(16, lw + " " + pad[p + 1])
        f[17] = H(17, ("F" if i == 0 else "M") + shape(w)[:2])
        f[18] = H(18, "%d%d%d" % ("-" in w, any(c.isdigit() for c in w), w.isupper()))
        if cl[i]:
            f[19] = H(19, cl[i][0]); f[20] = H(20, cl[i][1])
        if i + 1 < n and cl[i + 1]:
            f[21] = H(21, cl[i + 1][0])
        if i > 0 and cl[i - 1]:
            f[22] = H(22, cl[i - 1][0])
        f[23] = H(23, w)
        if amb is not None and lw in amb:
            f[24] = H(24, amb[lw])
            f[25] = H(25, amb[lw] + " " + pad[p - 1][-2:])
        f[26] = H(26, pad[p + 1][-2:] + " " + lw[-2:])
        f[27] = H(27, pad[p - 1] + " " + pad[p + 1])
        wp = wnpos(lw)
        tc = "T" if w[:1].isupper() and not w.isupper() else ("U" if w.isupper() else "l")
        f[28] = H(28, wp + tc + ("F" if i == 0 else "M"))
        f[29] = H(29, wp + lw[-3:])
        f[30] = H(30, wp + " " + pad[p - 1][-2:])
        f[31] = H(31, wp + tc + ("K" if amb is not None and lw in amb else "u"))
        if fv >= 2:
            a = amb or {}
            an = a.get(pad[p + 1], "?"); ap = a.get(pad[p - 1], "?")
            f[32] = H(32, an); f[33] = H(33, ap); f[34] = H(34, a.get(pad[p + 2], "?"))
            f[35] = H(35, lw[-5:]); f[36] = H(36, lw[:2] + shape(w)[:3])
            f[37] = H(37, lw + " " + an)
            f[38] = H(38, tc + a.get(lw, "?") + ("F" if i == 0 else "M"))
            f[39] = H(39, lw[-3:] + " " + pad[p + 1][-3:] + " " + ap)
    return out


_WP = {}


def wnpos(lw):
    """Which WordNet parts of speech the word can be (via morphy): e.g. 'nv'."""
    if lw not in _WP:
        from . import wordnet as wn
        _WP[lw] = "".join(p for p in "nvar" if wn.morphy(lw, p)) or "-"
    return _WP[lw]


class Tagger:
    def __init__(self, classes=None, bits=24, fv=1):
        self.fv = fv
        self.K = KV[fv]
        self.classes = classes or []
        self.cidx = {c: i for i, c in enumerate(self.classes)}
        self.bits = bits
        self.amb = {}
        self.w1 = self.w2 = None   # averaged weight arrays (pass 1, pass 2)

    # ------------------------------------------------------------- data prep
    def _prep(self, sents):
        feats = [sent_feats(s.form, self.amb, self.fv) for s in sents]
        S = np.array([row for f in feats for row in f], np.uint64).reshape(-1, self.K)
        starts = np.zeros(len(sents) + 1, np.int32)
        starts[1:] = np.cumsum([len(s) for s in sents])
        return S, starts

    def _gold(self, sents):
        return np.array([self.cidx.get(u + "|" + x, 0) for s in sents for u, x in zip(s.upos, s.xpos)], np.int32)

    def _run(self, w, S, starts, R=None, gold=None):
        n = len(S) if np is not None and not isinstance(S, array.array) else len(S) // self.K
        pred = zeros("i", n)
        use_right = R is not None
        c = array.array("q", [1])
        correct = lib.tagger_pass(ptr(w), None, ptr(c), (1 << self.bits) - 1, len(self.classes), ptr(S), self.K,
                                  ptr(starts), None, len(starts) - 1, ptr(gold), ptr(pred),
                                  ptr(R) if use_right else None, int(use_right), None)
        return pred, correct

    # ------------------------------------------------------------- training
    def train(self, train, dev=None, epochs=8, seed=0, log=print, jack=None):
        from collections import Counter, defaultdict
        cnt = Counter(u + "|" + x for s in train for u, x in zip(s.upos, s.xpos))
        self.classes = [c for c, _ in cnt.most_common()]
        self.cidx = {c: i for i, c in enumerate(self.classes)}
        wt = defaultdict(Counter)
        for s in train:
            for w, u, x in zip(s.form, s.upos, s.xpos):
                wt[norm(w)][x] += 1
        self.amb = {w: "/".join(sorted(t for t, k in c.items() if k / sum(c.values()) > 0.05))
                    for w, c in wt.items() if sum(c.values()) >= 5}
        S, starts = self._prep(train)
        gold = self._gold(train)
        if dev:
            Sd, startsd = self._prep(dev)
            goldd = self._gold(dev)
        rng = np.random.RandomState(seed)
        nc = len(self.classes)
        # pass 1
        t1 = Table(self.bits, nc)
        pred = np.zeros(len(S), np.int32)
        for ep in range(epochs):
            order = rng.permutation(len(starts) - 1).astype(np.int32)
            corr = lib.tagger_pass(ptr(t1.w), ptr(t1.u), ptr(t1.c), t1.mask, nc, ptr(S), self.K, ptr(starts), ptr(order),
                                   len(order), ptr(gold), ptr(pred), None, 0, None)
            msg = "tag pass1 ep %d train %.4f" % (ep, corr / len(S))
            if dev:
                _, cd = self._run(t1.averaged(), Sd, startsd, gold=goldd)
                msg += " dev %.4f" % (cd / len(Sd))
            log(msg)
        self.w1 = t1.averaged()
        del t1
        # right-context tags for pass 2: jackknifed first-pass predictions on train
        R = self._jackknife(train, S, starts, gold, epochs, rng, log) if jack else self._run(self.w1, S, starts)[0]
        t2 = Table(self.bits, nc)
        for ep in range(epochs):
            order = rng.permutation(len(starts) - 1).astype(np.int32)
            corr = lib.tagger_pass(ptr(t2.w), ptr(t2.u), ptr(t2.c), t2.mask, nc, ptr(S), self.K, ptr(starts), ptr(order),
                                   len(order), ptr(gold), ptr(pred), ptr(R), 1, None)
            msg = "tag pass2 ep %d train %.4f" % (ep, corr / len(S))
            if dev:
                Rd, _ = self._run(self.w1, Sd, startsd)
                _, cd = self._run(t2.averaged(), Sd, startsd, R=Rd, gold=goldd)
                msg += " dev %.4f" % (cd / len(Sd))
            log(msg)
        self.w2 = t2.averaged()

    def _jackknife(self, train, S, starts, gold, epochs, rng, log, folds=5):
        nc = len(self.classes)
        ns = len(starts) - 1
        fold = np.arange(ns) % folds
        R = np.zeros(len(S), np.int32)
        for k in range(folds):
            t = Table(self.bits, nc)
            tr = np.flatnonzero(fold != k).astype(np.int32)
            pred = np.zeros(len(S), np.int32)
            for ep in range(max(3, epochs - 2)):
                rng.shuffle(tr)
                lib.tagger_pass(ptr(t.w), ptr(t.u), ptr(t.c), t.mask, nc, ptr(S), self.K, ptr(starts), ptr(tr), len(tr),
                                ptr(gold), ptr(pred), None, 0, None)
            w = t.averaged(); del t
            te = np.flatnonzero(fold == k).astype(np.int32)
            c = np.ones(1, np.int64)
            lib.tagger_pass(ptr(w), None, ptr(c), (1 << self.bits) - 1, nc, ptr(S), self.K, ptr(starts), ptr(te), len(te),
                            None, ptr(R), None, 0, None)
            log("jackknife fold %d done" % k)
        return R

    # ------------------------------------------------------------- inference
    def tag_many(self, sents_forms, top3=False, margin=None):
        """sents_forms: list of token lists. Returns list of (upos list, xpos list); with
        top3=True also a list per sentence of [c1, c2, c3] joint 'UPOS|XPOS' candidates (None = no candidate)."""
        feats = [sent_feats(f, self.amb, self.fv) for f in sents_forms]
        if not feats:
            return []
        S = array.array("Q", [x for f in feats for row in f for x in row])
        starts = array.array("i", [0])
        for f in sents_forms:
            starts.append(starts[-1] + len(f))
        R, _ = self._run(self.w1, S, starts)
        P, _ = self._run(self.w2, S, starts, R=R)
        out = []
        for i in range(len(feats)):
            tags = [self.classes[k].split("|") for k in P[starts[i]:starts[i + 1]]]
            out.append(([t[0] for t in tags], [t[1] for t in tags]))
        if not top3:
            return out
        C3 = self.top3(S, starts, R, margin)
        cands = [[[self.classes[k] if k >= 0 else None for k in C3[3 * t:3 * t + 3]] for t in range(starts[i], starts[i + 1])]
                 for i in range(len(feats))]
        return out, cands

    def top3(self, S, starts, R, margin=None, w=None):
        n = starts[-1]
        out = zeros("i", 3 * n)
        lib.tagger_top3(ptr(self.w2 if w is None else w), (1 << self.bits) - 1, len(self.classes), ptr(S), self.K,
                        ptr(starts), len(starts) - 1, ptr(R), 1, ptr(out), float(margin or getattr(self, "margin", 8.0)))
        return out

    def save(self, path):
        Table.save_weights(path + ".p1.npz", self.w1, self.bits, len(self.classes))
        Table.save_weights(path + ".p2.npz", self.w2, self.bits, len(self.classes))
        json.dump({"classes": self.classes, "amb": self.amb, "bits": self.bits, "fv": self.fv,
                   "margin": getattr(self, "margin", 40.0)}, open(path + ".json", "w"))

    @classmethod
    def load(cls, path):
        m = json.load(open(path + ".json"))
        t = cls(m["classes"], m["bits"], m.get("fv", 1))
        t.amb = m["amb"]
        t.margin = m.get("margin", 40.0)
        t.w1 = Table.load(path + ".p1.npz")[0].w
        t.w2 = Table.load(path + ".p2.npz")[0].w
        return t
