"""Program reranker over the step model's beam (round 11).

The local step model is trained with teacher forcing, so it never sees wrong partial programs and
favours short programs that stop early. The reranker scores whole finished programs instead:
  numeric: the local log-probability (total and per step);
  strings: number of steps, op sequence, unused problem numbers and the words around each unused
  number (so it learns which numbers are distractors), numbers used twice, constants used,
  integral / fractional / below-one answer, last op crossed with the question type and question
  cue words, whether the answer's noun is the asked noun.
It is trained as a softmax over the finished programs of a problem, toward the programs whose value
is the known answer (cross-fitted: the beam for one half of dev-train comes from a step model
trained on the other half).

usage:
  rerank.py collect LOCAL.json.gz SET START END OUT.jsonl [swaps]   beam candidates (+ swapped variants)
  rerank.py train OUT.json.gz CANDS.jsonl[,more] EPOCHS
  rerank.py apply RR.json.gz CANDS.jsonl[,more] OUT.json           per-id results in stepper_eval format
"""
import sys, json, math, random, re, gzip, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
import numpy as np
import stepper as SP

NUM = re.compile(r"(?<![\w.])(\$?)(\d+)(?![\w.,]\d)")


def swap(text, rnd, vmap=None):
    """Change whole numbers a little; vmap collects old -> new value strings (a number that maps to
    two different values is marked ambiguous with None)."""
    def rep(m):
        v = int(m.group(2))
        if v <= 1 or v == 100 or 1900 <= v <= 2100:
            return m.group(0)
        nv = v + rnd.choice([-1, 1]) * max(1, v // 5) if v > 3 else v + rnd.choice([1, 2])
        nv = max(2, nv)
        if vmap is not None:
            k = str(v)
            vmap[k] = str(nv) if vmap.get(k, str(nv)) == str(nv) else None
        return m.group(1) + str(nv)
    return NUM.sub(rep, text)


def prog_feats(P, F):
    its, uses = F.items, F.uses
    last = its[-1]
    f = ["ns:%d" % min(F.t, 7), "ops:" + "".join(s[2] for s in F.steps)]
    un = 0
    for it, u in zip(its, uses):
        if it.src == "Q":
            if u == 0:
                un += 1
                f += ["uq:" + b for b in it.base if b.startswith(("n:", "l1:", "r1:", "k:", "inq:", "sc:", "ev"))]
            elif u > 1:
                f.append("q2")
        elif it.src == "C" and u > 0:
            f.append("cu:%s" % it.val)
    f.append("un:%d" % min(un, 4))
    v = last.val
    f.append("int:%d" % (v.denominator == 1))
    f.append("lt1:%d" % (v < 1))
    f.append("last:%s|%s" % (last.op, P["qtype"]))
    if last.noun == P["qnoun"] and last.noun != "-":
        f.append("fnq")
    for w in P["qcues"]:
        f.append("qc:%s|%s" % (w, last.op))
        f.append("qcn:%s|%d" % (w, min(F.t, 4)))
    f.append("mag:%d" % min(6, max(-2, int(math.log10(float(v))) if v > 0 else -3)))
    return f


QTEXT = {}


def question_of(pid):
    """Question text by id across the sets (used only to rebuild item values; nothing is printed)."""
    if not QTEXT:
        from data import load
        import os
        for which in ("train", "check", "test"):
            for x in load(which):
                QTEXT[x["id"]] = x["question"]
        for path in ("gsm2/reworded/reworded.jsonl", "gsm2/heldout6/reworded_test.jsonl"):
            if os.path.exists(path):
                for l in open(path):
                    x = json.loads(l)
                    QTEXT.setdefault(("rw", path, x["id"]), x["question"])
    return QTEXT.get(pid)


def replay_items(P, steps):
    S = SP.initial(P)
    for (i, j, op) in steps:
        v = SP.combine(S.items[i].val, S.items[j].val, op)
        if v is None:
            return None
        S = SP.apply(P, S, (i, j, op, v), 0.0)
    return S


def perturb_feats(P, steps, rnd, n=20):
    """Re-run a program on perturbed problem numbers (same size, same integrality) and record how
    often it stays sensible: non-negative, integral when counting, moderate size; plus how many
    add/subtract steps mix different nouns."""
    qs = [k for k, it in enumerate(P["items"]) if it.src == "Q"]
    base = [float(it.val) for it in P["items"]]
    ints = [it.val.denominator == 1 for it in P["items"]]
    nonneg = integ = mag = inter = 0
    for _ in range(n):
        vals = list(base)
        for k in qs:
            v = base[k]
            if ints[k] and v >= 1:
                d = max(1, int(v) // 3)
                vals[k] = float(max(1, int(v) + rnd.randint(-d, d)))
            else:
                vals[k] = v * rnd.uniform(0.7, 1.3)
        res = []
        ok = True
        for (i, j, op) in steps:
            a, b = (vals + res)[i], (vals + res)[j]
            if op == "+": r = a + b
            elif op == "-": r = a - b
            elif op == "*": r = a * b
            else:
                if b == 0:
                    ok = False; break
                r = a / b
            res.append(r)
        if not ok or not res:
            continue
        f = res[-1]
        nonneg += f >= 0
        inter += all(r >= 0 for r in res)
        integ += abs(f - round(f)) < 1e-6
        lo, hi = min(base[k] for k in qs) if qs else 1, max(base[k] for k in qs) if qs else 1
        mag += (lo / 1000 <= abs(f) <= hi * 1000)
    def b(x):
        return "0" if x == 0 else ("lo" if x < n / 2 else ("hi" if x < n else "all"))
    f = ["pm_nonneg:" + b(nonneg), "pm_inter:" + b(inter), "pm_mag:" + b(mag), "pm_int:%s|%s" % (b(integ), P["qtype"])]
    S = replay_items(P, steps)
    if S is not None:
        mism = 0
        for (i, j, op) in steps:
            if op in "+-":
                na, nb = S.items[i].noun, S.items[j].noun
                if na != "-" and nb != "-" and na != nb:
                    mism += 1
        f.append("unit_mix:%d" % min(mism, 2))
        # conjunctions: noun of a x noun of b x op, word before a x op
        for (i, j, op) in steps:
            a, bb = S.items[i], S.items[j]
            f.append("cj:%s|%s|%s" % (a.noun, bb.noun, op))
            if a.src == "Q":
                lw = P["prob"]["quants"][a.qi]["left"][-1:]
                f.append("cjl:%s|%s" % (lw[0] if lw else "-", op))
            if bb.src == "Q":
                lw = P["prob"]["quants"][bb.qi]["left"][-1:]
                f.append("cjlb:%s|%s" % (lw[0] if lw else "-", op))
    return f


def add_perturb(rec):
    """Add perturbation features to every candidate of a collected record (from its own text)."""
    q = question_of(rec["id"]) if not rec.get("text_key") else None
    if q is None:
        q = rec.get("_q")
    if q is None:
        return rec
    try:
        P = SP.make_problem(q)
    except Exception:
        return rec
    rnd = random.Random(11)
    nq = P["nq"]
    for v in rec["variants"]:
        if v["nq"] != nq:
            continue
        for c in v["cands"]:
            if not c.get("pm"):
                c["f"] = c["f"] + perturb_feats(P, [tuple(s) for s in c["steps"]], rnd)
                c["pm"] = 1
    return rec


def collect(local, which, a, b, out, swaps=2):
    from data import load
    if which == "reworded":
        items = [json.loads(l) for l in open("gsm2/reworded/reworded.jsonl")]
    elif which.startswith("heldout"):
        items = [json.loads(l) for l in open("gsm2/%s/reworded_test.jsonl" % which)]
    else:
        items = load(which)
    items = items[a:b]
    M = SP.Model.load(local)
    PASS = SP.load_passages(which)
    rnd = random.Random(7)
    with open(out, "w") as fh:
        for x in items:
            rec = {"id": x["id"], "gold": str(x["answer"]), "variants": []}
            for vi in range(swaps + 1):
                vmap = {}
                q = x["question"] if vi == 0 else swap(x["question"], rnd, vmap)
                if vi > 0 and q == x["question"]:
                    continue
                pas = PASS.get(x["id"]) if vi == 0 else SP.map_passage(PASS.get(x["id"]), {k: v for k, v in vmap.items() if v})
                try:
                    P = SP.make_problem(q, passage=pas)
                    fin = SP.beam(M, P, B=24, expand=10) if vi == 0 else SP.beam(M, P)
                except Exception:
                    fin, P = [], None
                fin.sort(key=lambda F: -F.logp)
                cands = []
                for F in fin[:60]:
                    cands.append({"v": str(F.items[-1].val), "lp": F.logp, "t": F.t, "steps": [list(s) for s in F.steps],
                                  "f": prog_feats(P, F)})
                rec["variants"].append({"nq": P["nq"] if P else 0, "cands": cands})
            fh.write(json.dumps(rec) + "\n")
            fh.flush()


class RR:
    def __init__(self):
        self.vocab = {}
        self.w = np.zeros(1 << 14)
        self.g2 = np.zeros(1 << 14)
        self.frozen = False
        self.wn = np.array([1.0, 0.0])
        self.gn = np.zeros(2)

    def ids(self, fs):
        out = []
        for f in fs:
            k = self.vocab.get(f)
            if k is None:
                if self.frozen:
                    continue
                k = len(self.vocab); self.vocab[f] = k
                if k >= len(self.w) - 2:
                    self.w = np.concatenate([self.w, np.zeros(len(self.w))]); self.g2 = np.concatenate([self.g2, np.zeros(len(self.g2))])
            out.append(k)
        return out

    def scores(self, cands):
        # two numeric features live in the last two slots of w: wn
        rows = [self.ids(c["f"]) for c in cands]
        lp = np.array([c["lp"] for c in cands]); avg = lp / np.maximum(1, np.array([c["t"] for c in cands]))
        base = np.array([self.w[r].sum() for r in rows])
        return rows, base + self.wn[0] * lp + self.wn[1] * avg, lp, avg

    def update(self, cands, good, lr):
        rows, sc, lp, avg = self.scores(cands)
        m = sc.max(); p = np.exp(sc - m); p /= p.sum()
        t = np.zeros(len(cands)); t[good] = 1.0 / len(good)
        d = t - p
        grad = collections.defaultdict(float)
        for k in np.nonzero(np.abs(d) > 1e-7)[0]:
            for f in rows[k]:
                grad[f] += d[k]
        if grad:
            ks = np.fromiter(grad.keys(), dtype=np.int64); gs = np.fromiter(grad.values(), dtype=float)
            self.g2[ks] += gs * gs; self.w[ks] += lr * gs / np.sqrt(self.g2[ks] + 1e-8)
        gnum = np.array([(d * lp).sum(), (d * avg).sum()])
        self.gn += gnum * gnum; self.wn = self.wn + lr * gnum / np.sqrt(self.gn + 1e-8)
        return -math.log(max(1e-12, p[good].sum()))

    def save(self, path):
        json.dump({"w": {f: float(self.w[k]) for f, k in self.vocab.items() if abs(self.w[k]) > 1e-9}, "wn": list(self.wn)},
                  gzip.open(path, "wt"))

    @classmethod
    def load(cls, path):
        d = json.load(gzip.open(path, "rt"))
        R = cls(); R.vocab = {f: k for k, f in enumerate(d["w"])}
        R.w = np.array([d["w"][f] for f in d["w"]] + [0.0, 0.0]); R.wn = np.array(d["wn"]); R.frozen = True
        return R


def read(spec):
    out = []
    for p in spec.split(","):
        src = None
        if "reworded" in p:
            src = "gsm2/reworded/reworded.jsonl"
        elif re.search(r"heldout\d", p):
            src = "gsm2/%s/reworded_test.jsonl" % re.search(r"heldout\d", p).group(0)
        texts = {json.loads(l)["id"]: json.loads(l)["question"] for l in open(src)} if src else {}
        for l in open(p):
            r = json.loads(l)
            if src:
                r["_q"] = texts.get(r["id"]); r["text_key"] = 1
            out.append(add_perturb(r) if "--pm" in sys.argv else r)
    return out


def train(outp, spec, epochs):
    recs = read(spec)
    data = []
    C = collections.Counter()
    for r in recs:
        C["problems"] += 1
        cands = r["variants"][0]["cands"] if r["variants"] else []
        if not cands:
            continue
        g = Fraction(r["gold"])
        good = [k for k, c in enumerate(cands) if Fraction(c["v"]) == g]
        C["beam has gold"] += bool(good)
        C["top local right"] += Fraction(cands[0]["v"]) == g
        if good and len(good) < len(cands):
            data.append((cands, good))
    print("reranker data:", dict(C), flush=True)
    R = RR(); rnd = random.Random(0)
    for ep in range(epochs):
        rnd.shuffle(data); loss = 0
        for cands, good in data:
            loss += R.update(cands, good, 0.1 / (1 + ep))
        print("epoch %d loss %.3f wn %s" % (ep, loss / max(1, len(data)), R.wn), flush=True)
    R.save(outp)


def rank(R, cands):
    if not cands:
        return []
    rows, sc, _, _ = R.scores(cands)
    m = sc.max(); p = np.exp(sc - m); p /= p.sum()
    tot, best = {}, {}
    for k, c in enumerate(cands):
        v = Fraction(c["v"])
        tot[v] = tot.get(v, 0) + p[k]
        if v not in best or sc[k] > best[v][0]:
            best[v] = (sc[k], c)
    return sorted(((pp, v, best[v][1]) for v, pp in tot.items()), key=lambda x: -x[0])


def apply_(rrp, spec, outp):
    R = RR.load(rrp)
    res = {}
    C = collections.Counter()
    for r in read(spec):
        out = {"gold": r["gold"]}
        vs = r["variants"]
        d0 = rank(R, vs[0]["cands"]) if vs else []
        if d0:
            p1, v1, c1 = d0[0]
            out.update({"pred": str(v1), "p1": float(p1), "p2": float(d0[1][0]) if len(d0) > 1 else 0.0, "nans": len(d0),
                        "steps": c1["t"], "prog": c1["steps"], "int": Fraction(v1).denominator == 1,
                        "unused": int(next((f for f in c1["f"] if f.startswith("un:")), "un:0")[3:])})
            ok_sw = 0
            for v in vs[1:]:
                dv = rank(R, v["cands"])
                if dv and dv[0][2]["steps"] == c1["steps"] and v["nq"] == vs[0]["nq"]:
                    ok_sw += 1
            out["swap_ok"], out["swap_tried"] = ok_sw, len(vs) - 1
            out["ok"] = Fraction(v1) == Fraction(r["gold"])
            out["beam_has_gold"] = any(Fraction(c["v"]) == Fraction(r["gold"]) for c in vs[0]["cands"])
            C["answered"] += 1; C["top1_right"] += out["ok"]; C["beam_has_gold"] += out["beam_has_gold"]
        res[r["id"]] = out
    json.dump(res, open(outp, "w"))
    print(spec, "n", len(res), dict(C))
    rows = [x for x in res.values() if "pred" in x]
    for th in (0.3, 0.5, 0.7, 0.8, 0.9):
        k = [x for x in rows if x["p1"] >= th and x["swap_ok"] == x["swap_tried"]]
        rt = sum(x["ok"] for x in k)
        print("  p1>=%.1f & swaps agree: answered %d right %d wrong %d score %d" % (th, len(k), rt, len(k) - rt, rt - 2 * (len(k) - rt)))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "collect":
        collect(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], int(sys.argv[7]) if len(sys.argv) > 7 else 2)
    elif cmd == "train":
        train(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        apply_(sys.argv[2], sys.argv[3], sys.argv[4])
