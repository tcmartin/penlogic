"""Arc-hybrid dependency parser with labelled moves, trained with a dynamic oracle and
exploration (Goldberg & Nivre 2013) and scored by an averaged perceptron (core.c)."""
import json
import zlib

import array

from .perceptron import Table, lib, ptr, zeros, np
from .tagger import norm
from . import wordfeat


def projectivize(heads):
    """heads: 1-based list (0 = root). Lift non-projective arcs to the grandparent until
    the tree is projective. Returns (new heads, number of lifts)."""
    h = [0] + list(heads)
    n = len(heads)
    lifts = 0

    def dominated(anc, k):
        seen = 0
        while k and seen <= n:
            if k == anc:
                return True
            k = h[k]; seen += 1
        return anc == 0

    while True:
        worst = None
        for d in range(1, n + 1):
            a = h[d]
            lo, hi = min(a, d), max(a, d)
            for k in range(lo + 1, hi):
                if not dominated(a, k):
                    if worst is None or hi - lo < worst[0]:
                        worst = (hi - lo, d)
                    break
        if worst is None:
            return h[1:], lifts
        d = worst[1]
        h[d] = h[h[d]]
        lifts += 1


_GC = [None]


def _gclusters():
    if _GC[0] is None:
        import os
        _GC[0] = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gclusters.json")))
    return _GC[0]


def _wh(s):
    return zlib.crc32(s.encode("utf-8", "surrogatepass")) | (1 << 40)


class Parser:
    def __init__(self, labels=None, tagset=None, bits=25):
        self.labels = labels or []
        self.lidx = {l: i for i, l in enumerate(self.labels)}
        self.tagset = tagset or []
        self.tidx = {t: i for i, t in enumerate(self.tagset)}
        self.bits = bits
        self.w = None

    @property
    def nmoves(self):
        return 1 + 2 * len(self.labels)

    def _cluster(self, lw):
        if getattr(self, "ctype", "basin") == "glimmer":
            g = _gclusters().get(lw)
            return _wh("g:%d" % g[1]) if g else _wh("s:" + lw[-3:])
        cl = wordfeat.cluster(lw)
        return _wh("c:" + cl[1]) if cl else _wh("s:" + lw[-3:])

    def _arrays(self, sents_forms, sents_tags):
        """Flat arrays with index 0 unused and ROOT at n+1 per sentence."""
        offs = [0]
        W, C, T = [], [], []
        root_t = len(self.tagset)
        for forms, tags in zip(sents_forms, sents_tags):
            W.append(0); C.append(0); T.append(root_t)
            for f, t in zip(forms, tags):
                lw = norm(f)
                W.append(_wh(lw))
                C.append(self._cluster(lw))
                T.append(self.tidx.get(t, root_t + 1))
            W.append(_wh("<root>")); C.append(_wh("<root>")); T.append(root_t)
            offs.append(len(W))
        return (array.array("Q", W), array.array("Q", C), array.array("i", T), array.array("i", offs))

    def _gold(self, sents):
        GH, GL = [], []
        lifts = 0
        for s in sents:
            n = len(s)
            ph, k = projectivize(s.head)
            lifts += k
            GH.append(0); GL.append(0)
            GH += [x if x else n + 1 for x in ph]
            GL += [self.lidx.get(l, 0) for l in s.deprel]
            GH.append(0); GL.append(0)
        return np.array(GH, np.int32), np.array(GL, np.int32), lifts

    def _cands(self, sents_cands, offs):
        """Flat candidate-tag ids, 3 per slot in the W layout (-1 = none)."""
        out = array.array("i", [-1]) * (3 * offs[-1])
        for k, sc in enumerate(sents_cands):
            base = offs[k] + 1
            for i, c3 in enumerate(sc):
                for j, c in enumerate(c3[:3]):
                    if c is not None and c in self.tidx:
                        out[3 * (base + i) + j] = self.tidx[c]
        return out

    def train(self, train, train_tags, dev=None, dev_tags=None, epochs=12, explore=0.9, seed=1, log=print, beam=0,
              train_cands=None, dev_cands=None):
        from collections import Counter
        self.labels = [l for l, _ in Counter(l for s in train for l in s.deprel).most_common()]
        self.lidx = {l: i for i, l in enumerate(self.labels)}
        gold_t = [[u + "|" + x for u, x in zip(s.upos, s.xpos)] for s in train]
        self.tagset = sorted({t for tags in train_tags for t in tags} | {t for tags in gold_t for t in tags} |
                             ({c for sc in train_cands for c3 in sc for c in c3 if c} if train_cands else set()))
        self.tidx = {t: i for i, t in enumerate(self.tagset)}
        self.joint = train_cands is not None
        W, C, T, offs = self._arrays([s.form for s in train], train_tags)
        if self.joint:
            CA = self._cands(train_cands, offs)
            GT = self._arrays([s.form for s in train], gold_t)[2]
        GH, GL, lifts = self._gold(train)
        log("train arrays ready; %d arcs lifted to projectivize" % lifts)
        tab = Table(self.bits, self.nmoves)
        rng = np.random.RandomState(seed)
        lib.set_fset(getattr(self, "fset", 0))
        rl = self.lidx["root"]
        for ep in range(epochs):
            order = rng.permutation(len(offs) - 1).astype(np.int32)
            if self.joint:
                corr = lib.parser_joint_pass(ptr(tab.w), ptr(tab.u), ptr(tab.c), tab.mask, len(self.labels), rl,
                                             ptr(W), ptr(C), ptr(T), ptr(CA), ptr(GT), ptr(offs), ptr(order), len(order),
                                             ptr(GH), ptr(GL), None, None, None, int(beam))
            elif beam:
                corr = lib.parser_beam_pass(ptr(tab.w), ptr(tab.u), ptr(tab.c), tab.mask, len(self.labels), rl,
                                            ptr(W), ptr(C), ptr(T), ptr(offs), ptr(order), len(order), ptr(GH),
                                            ptr(GL), None, None, int(beam))
            else:
                corr = lib.parser_pass(ptr(tab.w), ptr(tab.u), ptr(tab.c), tab.mask, len(self.labels), rl,
                                       ptr(W), ptr(C), ptr(T), ptr(offs), ptr(order), len(order), ptr(GH), ptr(GL),
                                       None, None, float(explore if ep > 0 else 0.0), int(rng.randint(1, 1 << 30)))
            msg = "parse ep %d train-UAS(proj) %.4f" % (ep, corr / (len(W) - 2 * (len(offs) - 1)))
            if dev is not None:
                self.w = tab.averaged()
                r = self.parse_many([s.form for s in dev], dev_tags, beam=beam, cands=dev_cands)
                heads, labs = r[0], r[1]
                if self.joint:
                    tg = r[2]
                    ok = sum(a == u + "|" + x for s, tt in zip(dev, tg) for a, u, x in zip(tt, s.upos, s.xpos))
                    msg_t = " dev tags %.4f" % (ok / sum(len(s) for s in dev))
                else:
                    msg_t = ""
                u, l, n = score(dev, heads, labs)
                msg += " dev UAS %.4f LAS %.4f" % (u / n, l / n) + msg_t
            log(msg)
        self.w = tab.averaged()
        self.beam = beam

    def parse_many(self, sents_forms, sents_tags, beam=None, cands=None):
        """-> (heads, labels) or, for a joint model given candidates, (heads, labels, tags)."""
        beam = getattr(self, "beam", 0) if beam is None else beam
        W, C, T, offs = self._arrays(sents_forms, sents_tags)
        lib.set_fset(getattr(self, "fset", 0))
        H = zeros("i", len(W))
        L = zeros("i", len(W))
        c = array.array("q", [1])
        if getattr(self, "joint", False) and cands is not None:
            CA = self._cands(cands, offs)
            TG = zeros("i", len(W))
            MG = array.array("f", [0.0]) * (len(offs) - 1)
            AH = zeros("i", len(W)); AL = zeros("i", len(W))
            lib.set_margin_out(ptr(MG)); lib.set_alt_out(ptr(AH), ptr(AL))
            lib.parser_joint_pass(ptr(self.w), None, ptr(c), (1 << self.bits) - 1, len(self.labels), self.lidx["root"],
                                  ptr(W), ptr(C), ptr(T), ptr(CA), None, ptr(offs), None, len(offs) - 1, None, None,
                                  ptr(H), ptr(L), ptr(TG), int(beam or 8))
            lib.set_margin_out(None); lib.set_alt_out(None, None)
            self.last_margins = list(MG)
            self.last_alt = [([int(x) for x in AH[offs[i] + 1:offs[i + 1] - 1]],
                              [self.labels[x] for x in AL[offs[i] + 1:offs[i + 1] - 1]]) for i in range(len(offs) - 1)]
            heads, labs, tags = [], [], []
            nt = len(self.tagset)
            for i in range(len(offs) - 1):
                a, b = offs[i] + 1, offs[i + 1] - 1
                heads.append([int(x) for x in H[a:b]])
                labs.append([self.labels[x] for x in L[a:b]])
                tags.append([self.tagset[x] if 0 <= x < nt else sents_tags[i][k] for k, x in enumerate(TG[a:b])])
            return heads, labs, tags
        if beam:
            lib.parser_beam_pass(ptr(self.w), None, ptr(c), (1 << self.bits) - 1, len(self.labels), self.lidx["root"],
                                 ptr(W), ptr(C), ptr(T), ptr(offs), None, len(offs) - 1, None, None, ptr(H), ptr(L),
                                 int(beam))
        else:
            lib.parser_pass(ptr(self.w), None, ptr(c), (1 << self.bits) - 1, len(self.labels), self.lidx["root"],
                            ptr(W), ptr(C), ptr(T), ptr(offs), None, len(offs) - 1, None, None, ptr(H), ptr(L), 0.0, 1)
        heads, labs = [], []
        for i in range(len(offs) - 1):
            a, b = offs[i] + 1, offs[i + 1] - 1
            heads.append([int(x) for x in H[a:b]])
            labs.append([self.labels[x] for x in L[a:b]])
        return heads, labs

    def save(self, path):
        Table.save_weights(path + ".npz", self.w, self.bits, self.nmoves)
        json.dump({"labels": self.labels, "tagset": self.tagset, "bits": self.bits, "beam": getattr(self, "beam", 0),
                   "ctype": getattr(self, "ctype", "basin"), "fset": getattr(self, "fset", 0),
                   "joint": getattr(self, "joint", False)},
                  open(path + ".json", "w"))

    @classmethod
    def load(cls, path):
        m = json.load(open(path + ".json"))
        p = cls(m["labels"], m["tagset"], m["bits"])
        p.w = Table.load(path + ".npz")[0].w
        p.beam = m.get("beam", 0)
        p.ctype = m.get("ctype", "basin")
        p.fset = m.get("fset", 0)
        p.joint = m.get("joint", False)
        if "use_joint_tags" in m:
            p.use_joint_tags = m["use_joint_tags"]
        return p


def score(sents, heads, labs, universal=True):
    u = l = n = 0
    for s, hh, ll in zip(sents, heads, labs):
        for gh, gl, ph, pl in zip(s.head, s.deprel, hh, ll):
            n += 1
            if gh == ph:
                u += 1
                if (gl.split(":")[0] == pl.split(":")[0]) if universal else gl == pl:
                    l += 1
    return u, l, n
