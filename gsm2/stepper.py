"""A learned step solver (round 11).

State: the quantities available so far (the problem's numbers, a few cued constants, and the
results of earlier steps). A step picks (a, b, op) and adds a new quantity; STOP answers with the
last result. A log-linear model scores every possible step of a state (softmax over the steps and
STOP). It is trained on the calculator annotations of GSM8K dev-train (<<48/2=24>>): each
annotation is split into binary steps whose operands are matched to problem numbers, earlier
results or cued constants. Inference is beam search; the answer's probability is the summed
probability of the finished programs that give it.

Features are strings looked up in a vocabulary built in training (unknown ones are ignored):
  operand side (per op and per slot A/B): where the number came from, the words around it, its
  noun, its kind (number, percent, multiplier word), whether it is in the question, how often it
  was used already, the op that made it for results, and frame roles/relations when given;
  pair: same sentence, order in the text, size order, same noun, result integral / below 1 /
  larger than all inputs, step index;
  question: question words and the asked noun, crossed with the op and with STOP.
"""
import math
import re
from fractions import Fraction

import numpy as np

from quant import extract, stem
from gold import to_program

OPS = ("+", "-", "*", "/")
CONST_CUES = [
    (Fraction(100), r"%|percent"),
    (Fraction(1, 100), r"%|percent"),
    (Fraction(60), r"\b(minute|minutes|hour|hours|second|seconds)\b"),
    (Fraction(12), r"\b(dozen|dozens|month|months|year|years|inch|inches|foot|feet)\b"),
    (Fraction(7), r"\b(week|weeks|weekly)\b"),
    (Fraction(2), r"."),
    (Fraction(24), r"\b(day|days)\b.*\b(hour|hours)\b|\b(hour|hours)\b.*\b(day|days)\b"),
    (Fraction(52), r"\b(week|weeks)\b.*\b(year|years)\b|\b(year|years)\b.*\b(week|weeks)\b"),
    (Fraction(365), r"\b(year|years)\b.*\b(day|days)\b|\b(day|days)\b.*\b(year|years)\b"),
    (Fraction(4), r"\b(quarter|quarters|week|weeks|month|months)\b"),
    (Fraction(3), r"\b(third|thirds|triple|tripled|thrice)\b"),
    (Fraction(1000), r"\b(thousand|kilo\w*|liter|liters|litre|milli\w*)\b"),
    (Fraction(10), r"\b(dime|dimes|decade|decades)\b"),
    (Fraction(1, 2), r"\b(half)\b"),
    (Fraction(1), r"\b(each|per|every|one)\b"),
]
STOPWORDS = {"the", "a", "an", "of", "to", "and", "in", "on", "for", "is", "was", "are", "were", "he", "she", "it",
             "they", "his", "her", "their", "that", "this", "with", "at", "by", ",", ".", "?", "'s", "be", "if"}


# --------------------------------------------------------------------------- problems and items

CUE = {"each", "per", "every", "times", "twice", "half", "more", "less", "fewer", "than", "left", "remain",
       "remaining", "total", "together", "all", "altogether", "spent", "spend", "spends", "gave", "give", "gives",
       "lost", "lose", "sold", "sell", "sells", "bought", "buy", "buys", "cost", "costs", "price", "earn", "earns",
       "earned", "pay", "paid", "pays", "share", "split", "equally", "divide", "divided", "among", "between",
       "percent", "%", "of", "rest", "after", "average", "increase", "decrease", "discount", "off", "profit",
       "triple", "double", "quarter", "third", "fraction", "take", "took", "use", "used", "ate", "eat", "an", "a",
       "hour", "day", "week", "month", "year", "minute", "dozen", "as", "many", "much", "another", "extra",
       "if", "then", "instead", "same", "only", "already", "still", "need", "needs", "save", "saved", "per",
       "some", "rate", "faster", "slower", "older", "younger", "long", "longer", "short", "later", "ago",
       "away", "back", "start", "first", "second", "last", "next", "other", "rest", "new", "old", "from", "to"}


def consts_for(text):
    low = text.lower()
    return [v for v, pat in CONST_CUES if re.search(pat, low)]


def _noun(q):
    for w in q["right"][:3]:
        if w.isalpha() and w not in STOPWORDS and w not in ("more", "less", "fewer", "times", "as", "than", "each", "per"):
            return stem(w)
    return "-"


class Item:
    __slots__ = ("val", "src", "qi", "base", "noun", "t", "op", "parents", "sent", "uid")
    _n = [0]

    def __init__(self, val, src, qi=None, base=None, noun="-", t=-1, op=None, parents=(), sent=-1):
        Item._n[0] += 1
        self.uid = Item._n[0]
        self.val, self.src, self.qi, self.base, self.noun = val, src, qi, base, noun
        self.t, self.op, self.parents, self.sent = t, op, parents, sent


def load_passages(which=None):
    """Passage records by id. Reworded sets reuse the ids of the problems they reword, so they
    read only their own file; everything else reads the original-text files."""
    import glob, json
    out = {}
    if which and (which == "reworded" or which.startswith("heldout")):
        paths = ["gsm2/gen_data/pass_%s.jsonl" % which]
    else:
        paths = [p for p in glob.glob("gsm2/gen_data/pass_*.jsonl")
                 if not any(t in p for t in ("reworded", "heldout"))]
    for path in paths:
        for l in open(path):
            r = json.loads(l)
            out[r["id"]] = r
    return out


def map_passage(passage, vmap):
    """The passage record of a number-swapped variant: event values mapped like the text."""
    if not passage or "events" not in passage:
        return passage
    import copy
    p = copy.deepcopy(passage)
    for e in p["events"]:
        if e.get("value") is not None and e["value"] in vmap:
            e["value"] = vmap[e["value"]]
    return p


def passage_tags(passage, q, qi_sent):
    """Features tying a number to the passage's event: event type, verb, whether the doer / receiver /
    thing is the question's owner / thing, and the amount kind."""
    if not passage or "events" not in passage:
        return []
    v = q["val"]
    def val(e):
        try:
            return Fraction(e["value"]) if e.get("value") is not None else None
        except (ValueError, ZeroDivisionError):
            return None
    hits = [e for e in passage["events"] if val(e) == v and e.get("sent") == qi_sent]
    if not hits:
        hits = [e for e in passage["events"] if val(e) == v]
        if len(hits) != 1:
            return ["ev:none"]
    e = hits[0]
    qq = passage.get("q") or {}
    f = ["ev:%s" % e.get("type"), "evp:%s" % e.get("pred"), "ak:%s" % e.get("akind")]
    if qq.get("owner") and e.get("agent") == qq.get("owner"):
        f.append("ev_agent_is_qowner")
    if qq.get("owner") and e.get("recipient") == qq.get("owner"):
        f.append("ev_recip_is_qowner")
    if qq.get("thing") and e.get("thing") == qq.get("thing"):
        f.append("ev_thing_is_qthing")
    f.append("evt:%s|%s" % (e.get("type"), qq.get("asks")))
    return f


def make_problem(question, frames_tags=None, passage=None):
    """Problem record: extracted quantities plus cued constants as the first items."""
    prob = extract(question)
    low = question.lower()
    qs_words = [stem(w) for i, w in enumerate(prob["low"]) if prob["sent"][i] == prob["qs"] and w.isalpha()]
    qwords = sorted(set(w for w in qs_words if w not in STOPWORDS))
    m = re.search(r"how (many|much)\s+(?:more\s+|less\s+|fewer\s+)?([a-z]+)", low)
    qnoun = stem(m.group(2)) if m else "-"
    qtype = m.group(1) if m else ("what" if "what" in low else "other")
    sent_cues = {}
    for i, w in enumerate(prob["low"]):
        if w in CUE:
            sent_cues.setdefault(prob["sent"][i], set()).add(w)
    items = []
    for i, q in enumerate(prob["quants"]):
        base = ["k:" + q["kind"], "n:" + _noun(q), "inq:%d" % q["inq"], "pct:%d" % q["pct"],
                "qd:%d" % min(3, abs(prob["qs"] - q["sent"]))]
        base += ["l1:" + w for w in q["left"][-1:]] + ["l2:" + w for w in q["left"][-3:-1]]
        base += ["r1:" + w for w in q["right"][:1]] + ["r2:" + w for w in q["right"][1:3]]
        if _noun(q) == qnoun:
            base.append("nq")
        base += ["sc:" + w for w in sorted(sent_cues.get(q["sent"], ()))]
        base += passage_tags(passage, q, q["sent"])
        if frames_tags and i < len(frames_tags):
            base += ["fr:" + t for t in frames_tags[i]]
        v = q["val"] / 100 if q["pct"] else q["val"]
        items.append(Item(q["val"], "Q", i, base, _noun(q), sent=q["sent"]))
        if q["pct"]:
            items[-1].val = q["val"]
    for v in consts_for(question):
        items.append(Item(v, "C", None, ["c:%s" % v], "-"))
    qcues = sorted(sent_cues.get(prob["qs"], ()))
    if passage and passage.get("q"):
        pq = passage["q"]
        qcues = qcues + ["pq:%s" % pq.get("asks"), "pqstart:%d" % (pq.get("after") == -1)]
    return {"prob": prob, "items": items, "qwords": qwords, "qnoun": qnoun, "qtype": qtype, "qcues": qcues, "cache": {},
            "nq": len(prob["quants"]), "text": question}


def combine(a, b, op):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if b == 0:
        return None
    return a / b


def item_feats(P, it, slot, op, uses, t=0):
    """Operand-side feature strings for item `it` in slot A/B under op."""
    pre = "%s%s|" % (slot, op)
    out = [pre + "src:" + it.src, pre + "use:%d" % min(2, uses)]
    if it.src == "R":
        out += [pre + "rop:" + it.op, pre + "rage:%d" % min(3, t - it.t), pre + "rn:" + it.noun]
        for k, par in enumerate(it.parents[:2]):
            if par.src == "Q":
                out += [pre + "rp:" + f for f in par.base[:2]]
            else:
                out.append(pre + "rp:" + par.src)
    else:
        out += [pre + f for f in it.base]
    return out


def pair_feats(P, a, b, op, v, t, allvals, maxv=None):
    f = ["op:" + op, "t%d:%s" % (min(t, 5), op), "src:%s%s%s" % (a.src, op, b.src)]
    if a.src == "Q" and b.src == "Q":
        f.append("ss:%d%s" % (a.sent == b.sent, op))
        f.append("ord:%d%s" % (a.qi < b.qi, op))
        if a.sent == b.sent:
            qa, qb = P["prob"]["quants"][a.qi]["pos"][0], P["prob"]["quants"][b.qi]["pos"][0]
            lo, hi = min(qa, qb), max(qa, qb)
            for w in set(P["prob"]["low"][lo + 1:hi]):
                if w in CUE:
                    f.append("bw:%s%s" % (w, op))
    if a.noun != "-" and a.noun == b.noun:
        f.append("sn" + op)
    f.append("gt:%d%s" % (float(a.val) > float(b.val), op))
    if v is not None:
        f.append("int:%d%s" % (v.denominator == 1, op))
        f.append("lt1:%d%s" % (v < 1, op))
        f.append("big:%d%s" % (float(v) > maxv, op))
        if v in allvals:
            f.append("dup" + op)
    return f


def q_feats(P, op, t):
    f = ["q:%s|%s" % (w, op) for w in P["qwords"]] + ["qt:%s|%s" % (P["qtype"], op)]
    f += ["qc:%s|%s|%d" % (w, op, min(t, 3)) for w in P["qcues"]]
    return f


def stop_feats(P, last, t, unused):
    f = ["STOP", "STOPt%d" % min(t, 6), "STOPun%d" % min(unused, 3), "STOPint%d" % (last.val.denominator == 1),
         "STOPneg%d" % (last.val < 0), "STOPop:" + (last.op or "-"), "STOPqt:" + P["qtype"]]
    if last.noun == P["qnoun"]:
        f.append("STOPnq")
    for w in P["qwords"]:
        f.append("STOPq:" + w)
    for w in P["qcues"]:
        f.append("STOPqc:%s|%s" % (w, last.op or "-"))
    return f


# --------------------------------------------------------------------------- state

class State:
    __slots__ = ("items", "uses", "t", "logp", "steps", "done")

    def __init__(self, items, uses, t, logp, steps):
        self.items, self.uses, self.t, self.logp, self.steps = items, uses, t, logp, steps
        self.done = False


def initial(P):
    return State(list(P["items"]), [0] * len(P["items"]), 0, 0.0, ())


def moves(P, S, max_t=8):
    """All legal steps of a state: (key, a_idx, b_idx, op, value). STOP is key None."""
    out = []
    its = S.items
    n = len(its)
    vals = [it.val for it in its]
    if S.t < max_t:
        for i in range(n):
            for j in range(n):
                if i == j and its[i].src != "R":
                    pass
                for op in OPS:
                    if op in "+*" and j < i:
                        continue      # commutative: one order
                    if i == j and op in "-/":
                        continue
                    if its[i].src == "C" and its[j].src == "C":
                        continue
                    v = combine(vals[i], vals[j], op)
                    if v is None or v < 0 or (v == 0):
                        continue
                    if v.denominator > 1000:
                        continue
                    out.append((i, j, op, v))
    return out


def apply(P, S, mv, logp):
    i, j, op, v = mv
    a, b = S.items[i], S.items[j]
    noun = a.noun if op in "+-" else (a.noun if b.src == "C" or b.noun == "-" else (b.noun if a.noun == "-" else a.noun))
    it = Item(v, "R", None, None, noun, t=S.t, op=op, parents=(a, b))
    items = S.items + [it]
    for x in S.items:
        if x.src == "R":
            pass
    uses = list(S.uses) + [0]
    uses[i] += 1
    uses[j] += 1
    # ages of earlier results grow
    S2 = State(items, uses, S.t + 1, logp, S.steps + ((i, j, op),))
    for k, x in enumerate(items[:-1]):
        if x.src == "R":
            pass
    return S2


def unused_q(S):
    return sum(1 for it, u in zip(S.items, S.uses) if it.src == "Q" and u == 0 and not it.base[2].endswith("1"))


# --------------------------------------------------------------------------- model

class Model:
    def __init__(self):
        self.vocab = {}
        self.w = np.zeros(1 << 16)
        self.g2 = np.zeros(1 << 16)
        self.frozen = False

    def ids(self, feats):
        out = []
        V = self.vocab
        for f in feats:
            k = V.get(f)
            if k is None:
                if self.frozen:
                    continue
                k = len(V)
                V[f] = k
                if k >= len(self.w):
                    self.w = np.concatenate([self.w, np.zeros(len(self.w))])
                    self.g2 = np.concatenate([self.g2, np.zeros(len(self.g2))])
            out.append(k)
        return out

    def score_state(self, P, S, mvs):
        """Return feature-id lists per move (+ STOP last) and scores."""
        its = S.items
        allvals = set(it.val for it in its)
        maxv = max(float(x) for x in allvals)
        cache = P["cache"]
        opcache = {}
        for k, it in enumerate(its):
            age = min(3, S.t - it.t) if it.src == "R" else 0
            for op in OPS:
                for slot in "AB":
                    key = (it.uid, slot, op, min(2, S.uses[k]), age)
                    ids = cache.get(key)
                    if ids is None:
                        ids = self.ids(item_feats(P, it, slot, op, S.uses[k], S.t))
                        cache[key] = ids
                    opcache[(k, slot, op)] = ids
        qc = {op: self.ids(q_feats(P, op, S.t)) for op in OPS}
        fl, sc = [], []
        w = self.w
        for (i, j, op, v) in mvs:
            ids = opcache[(i, "A", op)] + opcache[(j, "B", op)] + qc[op] + self.ids(pair_feats(P, its[i], its[j], op, v, S.t, allvals, maxv))
            fl.append(ids)
        if S.t > 0:
            fl.append(self.ids(stop_feats(P, its[-1], S.t, unused_q(S))))
        sc = np.array([w[ids].sum() for ids in fl]) if fl else np.zeros(0)
        return fl, sc

    def update(self, fl, sc, gold_idx, lr=0.1):
        """Softmax gradient step (AdaGrad) toward a uniform target over gold moves."""
        if not gold_idx or len(fl) == 0:
            return 0.0
        m = sc.max()
        p = np.exp(sc - m)
        p /= p.sum()
        t = np.zeros(len(fl))
        t[list(gold_idx)] = 1.0 / len(gold_idx)
        d = t - p
        grad = {}
        for k in np.nonzero(np.abs(d) > 1e-6)[0]:
            for f in fl[k]:
                grad[f] = grad.get(f, 0.0) + d[k]
        if grad:
            ks = np.fromiter(grad.keys(), dtype=np.int64)
            gs = np.fromiter(grad.values(), dtype=np.float64)
            self.g2[ks] += gs * gs
            self.w[ks] += lr * gs / np.sqrt(self.g2[ks] + 1e-8)
        return -math.log(max(1e-12, float(p[list(gold_idx)].sum())))

    def save(self, path):
        import gzip, json
        n = len(self.vocab)
        keep = {f: k for f, k in self.vocab.items() if abs(self.w[k]) > 1e-9}
        json.dump({"w": {f: float(self.w[k]) for f, k in keep.items()}}, gzip.open(path, "wt"))

    @classmethod
    def load(cls, path):
        import gzip, json
        d = json.load(gzip.open(path, "rt"))["w"]
        M = cls()
        M.vocab = {f: k for k, f in enumerate(d)}
        M.w = np.array([d[f] for f in d] + [0.0])
        M.g2 = np.zeros(len(M.w))
        M.frozen = True
        return M


# --------------------------------------------------------------------------- gold step sequences

def binarize(prog):
    """Nested gold program -> list of binary steps over ('Q',i)/('C',v)/('S',k) (k = earlier binary step)."""
    steps = []
    rmap = {}

    def conv(node):
        if node[0] == "Q":
            return node
        if node[0] == "C":
            return node
        if node[0] == "R":
            return rmap[node[1]]
        if node[0] in OPS:
            a, b = conv(node[1]), conv(node[2])
            steps.append((node[0], a, b))
            return ("S", len(steps) - 1)
        raise ValueError(node[0])

    for j, st in enumerate(prog):
        rmap[j] = conv(st)
    return steps


def steps_ok(idx):
    return True


def _fold_fractions(P, node):
    """Annotations write a fraction quantity as 1/2 or 3/4; fold such a division of two leaves back
    into the problem's fraction quantity."""
    if node[0] in OPS:
        l, r = _fold_fractions(P, node[1]), _fold_fractions(P, node[2])
        if node[0] == "/" and l[0] in ("C", "Q") and r[0] in ("C", "Q"):
            def val(x):
                return x[1] if x[0] == "C" else next((it.val for it in P["items"] if it.src == "Q" and it.qi == x[1]), None)
            va, vb = val(l), val(r)
            if va is not None and vb:
                v = va / vb
                hit = [it.qi for it in P["items"] if it.src == "Q" and it.val == v and v.denominator > 1]
                if hit:
                    return ("Q", hit[0])
        return (node[0], l, r)
    return node


def pct_expand(P, node):
    """Write percent quantities as (Q / 100), for annotations that used the fraction 0.2 for 20%."""
    pct = {it.qi for it in P["items"] if it.src == "Q" and P["prob"]["quants"][it.qi]["pct"]}
    def go(n):
        if n[0] == "Q" and n[1] in pct:
            return ("/", n, ("C", Fraction(100)))
        if n[0] in OPS:
            return (n[0], go(n[1]), go(n[2]))
        return n
    return go(node)


def gold_program(P, prog, answer):
    """Gold move sequence whose final value is the answer, trying percent-as-fraction if needed."""
    ans = Fraction(answer)
    for variant in (prog, [pct_expand(P, st) for st in prog]):
        seq = gold_sequence(P, variant, answer)
        if seq is None:
            continue
        r = replay(P, seq)
        if r is not None and r[1].items[-1].val == ans:
            return seq, r
    return None, None


def gold_sequence(P, prog, answer):
    """Map the binary gold steps onto item indices of states, in the annotated order. Returns the
    list of (i, j, op) moves, or None when a leaf can't be matched."""
    try:
        prog = [_fold_fractions(P, st) for st in prog]
        bs = binarize(prog)
    except (ValueError, KeyError):
        return None
    cidx = {it.val: k for k, it in enumerate(P["items"]) if it.src == "C"}
    nbase = len(P["items"])
    seq = []
    for (op, a, b) in bs:
        idx = []
        for leaf in (a, b):
            if leaf[0] == "Q":
                k = next((k for k, it in enumerate(P["items"]) if it.src == "Q" and it.qi == leaf[1]), None)
                if k is None:
                    return None
                # percent quantities: annotations use the fraction or the whole number
                idx.append(k)
            elif leaf[0] == "C":
                if leaf[1] not in cidx:
                    return None
                idx.append(cidx[leaf[1]])
            else:
                idx.append(nbase + leaf[1])
        if not steps_ok(idx):
            return None
        i, j = idx
        if op in "+*" and j < i:
            i, j = j, i
        seq.append((i, j, op))
    return seq


def replay(P, seq):
    """Check the gold sequence is legal under `moves` and return the states and chosen moves."""
    S = initial(P)
    out = []
    for (i, j, op) in seq:
        if i >= len(S.items) or j >= len(S.items):
            return None
        v = combine(S.items[i].val, S.items[j].val, op)
        if v is None or v <= 0 or v.denominator > 1000:
            return None
        out.append((S, (i, j, op, v)))
        S = apply(P, S, (i, j, op, v), 0.0)
    return out, S


# --------------------------------------------------------------------------- search

def beam(M, P, B=16, expand=8, max_t=7):
    S0 = initial(P)
    frontier = [S0]
    finished = []
    for depth in range(max_t + 1):
        nxt = []
        for S in frontier:
            mvs = moves(P, S, max_t)
            fl, sc = M.score_state(P, S, mvs)
            if len(sc) == 0:
                continue
            m = sc.max()
            lp = sc - m - math.log(np.exp(sc - m).sum())
            order = np.argsort(-lp)[:expand]
            for k in order:
                if k == len(mvs):         # STOP
                    F = State(S.items, S.uses, S.t, S.logp + lp[k], S.steps)
                    F.done = True
                    finished.append(F)
                else:
                    nxt.append(apply(P, S, mvs[k], S.logp + lp[k]))
        nxt.sort(key=lambda s: -s.logp)
        frontier = nxt[:B]
        if not frontier:
            break
    return finished


def answer_dist(finished):
    if not finished:
        return [], None
    m = max(F.logp for F in finished)
    tot = {}
    best = {}
    for F in finished:
        v = F.items[-1].val
        p = math.exp(F.logp - m)
        tot[v] = tot.get(v, 0.0) + p
        if v not in best or F.logp > best[v].logp:
            best[v] = F
    Z = sum(tot.values())
    out = sorted(((p / Z, v, best[v]) for v, p in tot.items()), key=lambda x: -x[0])
    return out, math.log(Z) + m
