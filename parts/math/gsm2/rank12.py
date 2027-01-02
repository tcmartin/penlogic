"""Round 12: richer discrimination inside the beam.

Two new scorers over the finished programs that rerank.py collects, combined by a LambdaMART
ranker (LightGBM, lambdarank objective):

1. Solution-text scorer. Each candidate program is written out as GSM8K-style solution lines
   ("sold N / N = N clip"), using the verb before the first problem number and the noun of each
   result, and scored by a word trigram model built from the worked solutions of dev-train
   (numbers replaced by N, annotations removed). Also a table of log P(op | noun of a, noun of b)
   from the gold steps. Tables are cross-fitted: train candidates of one half are scored with
   tables built on the other half; tune, dev-check and the held-out sets use tables from all of
   dev-train 0-5000. (The distilled Qwen GSM8K tables were built on every GSM8K train solution,
   which includes dev-check and tune, so they would leak the gold solutions there.)
2. Dense features: local log-prob (total, per step, rank), the linear reranker's score
   (cross-fitted as well), answer-level vote mass and program count for the candidate's value,
   unused numbers, numbers used twice, constants, perturbation shares, unit mixing, answer shape,
   question type, conjunctions (noun of a x noun of b x op seen in gold steps, question cue x last op
   seen in gold programs).

usage:
  rank12.py tables                      build LM/op tables (full, half A, half B) -> gsm2/weights/t12_*.json.gz
  rank12.py feats CANDS.jsonl[,..] TABLES RR.json.gz OUT.npz
  rank12.py train MODEL.txt FEATS.npz[,..]
  rank12.py apply MODEL.txt FEATS.npz OUT.json
"""
import sys, json, math, re, gzip, random, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
import numpy as np
import stepper as SP
import rerank as RK

ANN = re.compile(r"<<[^<>]*>>")
TOK = re.compile(r"[a-z]+|\d[\d,.]*|[-+*/=%$]")


def norm_tokens(line):
    line = ANN.sub(" ", line.lower())
    out = []
    for t in TOK.findall(line):
        out.append("N" if t[0].isdigit() else (SP.stem(t) if t.isalpha() else t))
    return out


# --------------------------------------------------------------------------- tables

def build_tables(lo, hi):
    from data import load
    from gold import to_program
    tri, bi, uni = collections.Counter(), collections.Counter(), collections.Counter()
    opt = collections.Counter(); opn = collections.Counter()
    cue = collections.Counter(); cuen = collections.Counter()
    for x in load("train")[lo:hi]:
        for line in x["solution"].split("\n"):
            if line.startswith("####"):
                continue
            toks = ["<s>", "<s>"] + norm_tokens(line) + ["</s>"]
            for k in range(2, len(toks)):
                tri[(toks[k - 2], toks[k - 1], toks[k])] += 1
                bi[(toks[k - 1], toks[k])] += 1
                uni[toks[k]] += 1
        try:
            P = SP.make_problem(x["question"])
            _, prog = to_program(x["question"], x["solution"])
            seq, r = SP.gold_program(P, prog, x["answer"]) if prog else (None, None)
        except Exception:
            seq = None
        if seq:
            S = r[1]
            for (i, j, op) in seq:
                na, nb = S.items[i].noun, S.items[j].noun
                opt[(na, nb, op)] += 1; opn[(na, nb)] += 1
            last = seq[-1][2]
            for w in P["qcues"]:
                cue[(w, last)] += 1; cuen[w] += 1
    ser = lambda c: {"\t".join(k) if isinstance(k, tuple) else k: v for k, v in c.items()}
    return {"tri": ser(tri), "bi": ser(bi), "uni": ser(uni), "opt": ser(opt), "opn": ser(opn), "cue": ser(cue), "cuen": ser(cuen)}


class Tables:
    def __init__(self, d):
        self.tri = collections.Counter({tuple(k.split("\t")): v for k, v in d["tri"].items()})
        self.bi = collections.Counter({tuple(k.split("\t")): v for k, v in d["bi"].items()})
        self.uni = collections.Counter(d["uni"])
        self.ctx2 = collections.Counter(); self.ctx1 = collections.Counter()
        for (a, b, c), v in self.tri.items():
            self.ctx2[(a, b)] += v
        for (a, b), v in self.bi.items():
            self.ctx1[a] += v
        self.N = sum(self.uni.values()); self.V = len(self.uni) + 1
        self.opt = collections.Counter({tuple(k.split("\t")): v for k, v in d["opt"].items()})
        self.opn = collections.Counter({tuple(k.split("\t")): v for k, v in d["opn"].items()})
        self.opg = collections.Counter(); self.opgn = 0
        for (na, nb, op), v in self.opt.items():
            self.opg[op] += v; self.opgn += v
        self.cue = collections.Counter({tuple(k.split("\t")): v for k, v in d["cue"].items()})
        self.cuen = collections.Counter(d["cuen"])

    def lp(self, a, b, c):
        p1 = (self.uni[c] + 0.5) / (self.N + 0.5 * self.V)
        n1 = self.ctx1[b]
        p2 = (self.bi[(b, c)] + 2 * p1) / (n1 + 2) if n1 else p1
        n2 = self.ctx2[(a, b)]
        p3 = (self.tri[(a, b, c)] + 2 * p2) / (n2 + 2) if n2 else p2
        return math.log(p3)

    def seq_lp(self, toks):
        t = ["<s>", "<s>"] + toks + ["</s>"]
        return sum(self.lp(t[k - 2], t[k - 1], t[k]) for k in range(2, len(t))), len(t) - 2

    def op_lp(self, na, nb, op):
        pg = (self.opg[op] + 1) / (self.opgn + 4)
        n = self.opn[(na, nb)]
        return math.log((self.opt[(na, nb, op)] + 3 * pg) / (n + 3))

    def cue_lp(self, w, op):
        pg = (self.opg[op] + 1) / (self.opgn + 4)
        n = self.cuen[w]
        return math.log((self.cue[(w, op)] + 3 * pg) / (n + 3))


def load_tables(path):
    return Tables(json.load(gzip.open(path, "rt")))


# --------------------------------------------------------------------------- features

DENSE = ["lp", "lp_avg", "lp_rank", "rr", "rr_rank", "vote", "vote_rank", "nprog_val", "steps", "unused", "q2", "nconst",
         "int", "lt1", "mag", "pm_nonneg", "pm_inter", "pm_mag", "pm_int", "unit_mix", "qmany", "fnq",
         "lm", "lm_avg", "lm_min", "op_lp", "op_min", "cue_lp", "lm_rank", "op_rank"]
PM = {"0": 0.0, "lo": 0.25, "hi": 0.75, "all": 1.0}


def verbalise(P, S, steps):
    """GSM8K-style solution lines for a program: '<verb> N op N = N <noun>'."""
    toks_all = []
    for k, (i, j, op) in enumerate(steps):
        a = S.items[i]
        lead = []
        if a.src == "Q":
            lw = [w for w in P["prob"]["quants"][a.qi]["left"][-2:] if w.isalpha()]
            lead = [SP.stem(w) for w in lw[-1:]]
        res = S.items[len(P["items"]) + k]
        toks = lead + ["N", op, "N", "=", "N"] + ([res.noun] if res.noun != "-" else [])
        toks_all.append(toks)
    return toks_all


def record_feats(rec, T, RR, rnd):
    """Dense feature rows for the candidates of variant 0 (and of the other variants, for the swap
    check). Returns a list per variant of (rows, values, steps)."""
    q = rec.get("_q") or RK.question_of(rec["id"])
    if q is None:
        return None
    P = SP.make_problem(q)
    out = []
    for v in rec["variants"]:
        cands = v["cands"]
        if not cands or v["nq"] != P["nq"]:
            out.append(([], [], []))
            continue
        RK.add_perturb({"id": rec["id"], "_q": q, "text_key": 1, "variants": [v]})
        rows_rr, sc_rr, _, _ = RR.scores(cands)
        lps = np.array([c["lp"] for c in cands])
        m = lps.max(); w = np.exp(lps - m)
        vote = collections.defaultdict(float); cnt = collections.Counter()
        for c, wt in zip(cands, w):
            vote[c["v"]] += wt; cnt[c["v"]] += 1
        Z = sum(vote.values())
        vrank = {val: r for r, val in enumerate(sorted(vote, key=lambda x: -vote[x]))}
        lprank = np.argsort(np.argsort(-lps)); rrrank = np.argsort(np.argsort(-sc_rr))
        rows = []
        lms, ops = [], []
        for k, c in enumerate(cands):
            steps = [tuple(s) for s in c["steps"]]
            S = RK.replay_items(P, steps)
            f = dict.fromkeys(DENSE, 0.0)
            f["lp"] = c["lp"]; f["lp_avg"] = c["lp"] / max(1, c["t"]); f["lp_rank"] = lprank[k]
            f["rr"] = sc_rr[k]; f["rr_rank"] = rrrank[k]
            f["vote"] = vote[c["v"]] / Z; f["vote_rank"] = vrank[c["v"]]; f["nprog_val"] = cnt[c["v"]]
            f["steps"] = c["t"]
            fs = c["f"]
            f["unused"] = float(next((x[3:] for x in fs if x.startswith("un:")), 0))
            f["q2"] = sum(1 for x in fs if x == "q2"); f["nconst"] = sum(1 for x in fs if x.startswith("cu:"))
            val = Fraction(c["v"])
            f["int"] = float(val.denominator == 1); f["lt1"] = float(val < 1)
            f["mag"] = math.log10(float(val)) if val > 0 else -4
            for x in fs:
                if x.startswith("pm_nonneg:"): f["pm_nonneg"] = PM[x.split(":")[1]]
                elif x.startswith("pm_inter:"): f["pm_inter"] = PM[x.split(":")[1]]
                elif x.startswith("pm_mag:"): f["pm_mag"] = PM[x.split(":")[1]]
                elif x.startswith("pm_int:"): f["pm_int"] = PM[x.split(":")[1].split("|")[0]]
                elif x.startswith("unit_mix:"): f["unit_mix"] = float(x.split(":")[1])
            f["qmany"] = float(P["qtype"] == "many"); f["fnq"] = float("fnq" in fs)
            if S is not None and steps:
                lm = [T.seq_lp(t) for t in verbalise(P, S, steps)]
                f["lm"] = sum(a for a, _ in lm); f["lm_avg"] = f["lm"] / max(1, sum(n for _, n in lm))
                f["lm_min"] = min(a / max(1, n) for a, n in lm)
                ol = [T.op_lp(S.items[i].noun, S.items[j].noun, op) for (i, j, op) in steps]
                f["op_lp"] = sum(ol); f["op_min"] = min(ol)
                f["cue_lp"] = sum(T.cue_lp(w, steps[-1][2]) for w in P["qcues"]) if P["qcues"] else 0.0
            lms.append(f["lm_avg"]); ops.append(f["op_lp"])
            rows.append([f[k2] for k2 in DENSE])
        lr = np.argsort(np.argsort(-np.array(lms))); orr = np.argsort(np.argsort(-np.array(ops)))
        for k in range(len(rows)):
            rows[k][DENSE.index("lm_rank")] = lr[k]; rows[k][DENSE.index("op_rank")] = orr[k]
        out.append((rows, [c["v"] for c in cands], [c["steps"] for c in cands]))
    return out


def feats(spec, tables, rrp, outp):
    T = load_tables(tables)
    RR = RK.RR.load(rrp)
    rnd = random.Random(3)
    X, y, grp, meta = [], [], [], []
    for rec in RK.read(spec):
        fr = record_feats(rec, T, RR, rnd)
        if fr is None:
            continue
        g = Fraction(rec["gold"])
        for vi, (rows, vals, steps) in enumerate(fr):
            if not rows:
                continue
            X += rows
            y += [int(Fraction(v) == g) for v in vals] if vi == 0 else [0] * len(rows)
            grp.append(len(rows))
            meta.append({"id": rec["id"], "gold": rec["gold"], "vi": vi, "vals": vals, "steps": steps})
    np.savez_compressed(outp, X=np.array(X, dtype=np.float32), y=np.array(y), grp=np.array(grp))
    json.dump(meta, gzip.open(outp + ".meta.json.gz", "wt"))
    print(spec, "rows", len(X), "groups", len(grp), flush=True)


def load_feats(spec):
    Xs, ys, gs, ms = [], [], [], []
    for p in spec.split(","):
        d = np.load(p)
        meta = json.load(gzip.open(p + ".meta.json.gz", "rt"))
        Xs.append(d["X"]); ys.append(d["y"]); gs.append(d["grp"]); ms += meta
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), ms


def train(modelp, spec):
    import lightgbm as lgb
    X, y, g, meta = load_feats(spec)
    # only original texts (vi == 0) with at least one right and one wrong candidate
    keep, gk = [], []
    pos = 0
    for n, m in zip(g, meta):
        yy = y[pos:pos + n]
        if m["vi"] == 0 and 0 < yy.sum() < n:
            keep.extend(range(pos, pos + n)); gk.append(n)
        pos += n
    keep = np.array(keep)
    ds = lgb.Dataset(X[keep], y[keep], group=gk, feature_name=DENSE)
    params = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [1], "learning_rate": 0.05,
              "num_leaves": 31, "min_data_in_leaf": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8,
              "bagging_freq": 1, "lambdarank_truncation_level": 10, "verbose": -1, "num_threads": 2, "seed": 1}
    bst = lgb.train(params, ds, num_boost_round=400)
    bst.save_model(modelp)
    imp = sorted(zip(bst.feature_importance("gain"), DENSE), reverse=True)[:12]
    print("groups", len(gk), "top features", [(n, int(v)) for v, n in imp], flush=True)


def apply(modelp, spec, outp):
    import lightgbm as lgb
    bst = lgb.Booster(model_file=modelp)
    X, y, g, meta = load_feats(spec)
    sc = bst.predict(X, num_threads=2)
    by = collections.defaultdict(dict)
    pos = 0
    for n, m in zip(g, meta):
        s = sc[pos:pos + n]; pos += n
        e = np.exp(s - s.max()); e /= e.sum()
        tot, best = collections.defaultdict(float), {}
        for k in range(n):
            v = m["vals"][k]; tot[v] += e[k]
            if v not in best or s[k] > best[v][0]:
                best[v] = (s[k], m["steps"][k])
        d = sorted(tot.items(), key=lambda kv: -kv[1])
        by[m["id"]][m["vi"]] = (d, best, m["gold"])
    res = {}
    C = collections.Counter()
    for pid, vs in by.items():
        if 0 not in vs:
            continue
        d, best, gold = vs[0]
        v1, p1 = d[0]
        r = {"gold": gold, "pred": v1, "p1": float(p1), "p2": float(d[1][1]) if len(d) > 1 else 0.0,
             "steps": len(best[v1][1]), "prog": best[v1][1], "int": Fraction(v1).denominator == 1, "unused": 0}
        ok_sw = tried = 0
        for vi, (dv, bv, _) in vs.items():
            if vi == 0:
                continue
            tried += 1
            ok_sw += bv[dv[0][0]][1] == best[v1][1]
        r["swap_ok"], r["swap_tried"] = ok_sw, tried
        r["ok"] = Fraction(v1) == Fraction(gold)
        r["beam_has_gold"] = any(Fraction(v) == Fraction(gold) for v, _ in d)
        C["n"] += 1; C["top1_right"] += r["ok"]; C["beam_has_gold"] += r["beam_has_gold"]
        res[pid] = r
    json.dump(res, open(outp, "w"))
    print(spec, dict(C), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tables":
        for name, lo, hi in (("full", 0, 5000), ("A", 0, 2500), ("B", 2500, 5000)):
            json.dump(build_tables(lo, hi), gzip.open("gsm2/weights/t12_%s.json.gz" % name, "wt"))
            print("tables", name, flush=True)
    elif cmd == "feats":
        feats(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif cmd == "train":
        train(sys.argv[2], sys.argv[3])
    else:
        apply(sys.argv[2], sys.argv[3], sys.argv[4])
