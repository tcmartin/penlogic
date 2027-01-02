"""Train the candidate ranker and confidence calibrator on dev-only data; pick refusal thresholds.

  python eval/train.py collect OUT.pkl FILE.jsonl...   run the factoid pipeline, save candidate features + labels
  python eval/train.py fit OUT.pkl...                  fit models, write nnqa/model.json
"""
import json, pickle, sys, os, math, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from nnqa import api, rank
from nnqa.analyze import classify
from eval.grade import has_answer, norm
from nnqa.factoid import cand_key


def is_gold(text, answers):
    """Strict label: the candidate is the answer, give or take one word (not a longer span containing it)."""
    ck = cand_key(text).split()
    if not ck:
        return False
    for g in answers:
        gk = cand_key(g).split()
        if not gk:
            continue
        if ck == gk:
            return True
        a, b = " ".join(ck), " ".join(gk)
        if (f" {b} " in f" {a} " or f" {a} " in f" {b} ") and abs(len(ck) - len(gk)) <= 1:
            return True
        if len(gk) == 1 and len(ck) <= 2 and gk[0] in ck:
            return True
        if len(gk) == 1 and gk[0].isdigit() and gk[0] in ck and len(ck) <= 3:
            return True
        try:
            if abs(float(ck[0].replace(",", "")) - float(gk[0].replace(",", ""))) < 1e-9:
                return True
        except ValueError:
            pass
    return False

FEATS = ["support", "arts", "rel_support", "prox", "win", "adj", "proxwin", "good_sents", "rank", "bm25", "inq", "lead",
         "subj", "lead_subj", "subj_prox", "title", "ntok", "has_article", "type", "lat_near", "has_lat", "unit_q", "gz_match", "gz_clash", "ctx_person", "first_name", "ctx_place", "demonym", "ev_done", "ev_prox", "ev_adj", "ev_n", "fr_pred", "fr_slot", "fr_agree", "fr_all", "fr_wrong", "fr_done", "fr_q", "lead_title", "lead_cov", "same_name_page", "pp_cov", "sup", "fr_conflict"]
CONF = ["p1", "margin", "z1", "prox1", "type1", "support1", "win1", "ncand", "gz1", "subj1", "q_lower", "style", "lead1", "pp1", "fr1"]


def collect(out, files):
    rows = []
    for fn in files:
        for l in open(fn):
            it = json.loads(l)
            if it["type"] not in ("factoid",) or not it["answers"]:
                continue
            q = classify(api.truecase(it["question"]))
            try:
                cl, why = api.factoid_core(q)
            except Exception as e:
                print("ERR", it["id"], e, file=sys.stderr)
                continue
            cands = []
            for c in (cl or []):
                cands.append(({k: c.feats.get(k, 0.0) for k in FEATS}, int(is_gold(c.text, it["answers"])), c.text))
            rows.append({"id": it["id"], "src": fn, "atype": q.atype, "cands": cands})
            if len(rows) % 25 == 0:
                print(len(rows), "questions", file=sys.stderr, flush=True)
                pickle.dump(rows, open(out, "wb"))  # partial results survive a stop
    pickle.dump(rows, open(out, "wb"))
    rec = sum(1 for r in rows if any(c[1] for c in r["cands"])) / max(1, len(rows))
    print(f"{len(rows)} questions, candidate recall {rec:.3f}")


def lr_fit(X, y, C=1.0, w=None):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C, max_iter=2000, class_weight=w)
    m.fit(X, y)
    return m


def fit(pkls, tune_frac=0.35, seed=0):
    rows = []
    for p in pkls:
        rows += pickle.load(open(p, "rb"))
    rnd = random.Random(seed)
    # tune split: a random share of hand-written dev questions (d*), never synthetic
    hand = [r for r in rows if r["id"].startswith(("d", "b2", "b3"))]
    rnd.shuffle(hand)
    tune_ids = {r["id"] for r in hand[:int(len(hand) * tune_frac)]}
    if os.environ.get("TUNE_PREFIX"):
        # a whole question set held out for tuning thresholds and comparing systems (e.g. blind set 2 = "b2")
        tune_ids = {r["id"] for r in rows if r["id"].startswith(tuple(os.environ["TUNE_PREFIX"].split(",")))}
    train = [r for r in rows if r["id"] not in tune_ids]
    tune = [r for r in rows if r["id"] in tune_ids]
    # relabel strictly from stored candidate text (collect may have used a looser rule)
    gold, qtext = {}, {}
    for fn in ("dev/dev.jsonl", "dev/synth.jsonl", "dev/set2.jsonl", "dev/set3.jsonl", "dev/set5.jsonl", "runs/data/tqa_train.jsonl", "runs/data/nq_train.jsonl"):
        for l in open(fn):
            it = json.loads(l)
            gold[it["id"]] = it["answers"]
            qtext[it["id"]] = it["question"]
    for r in rows:
        r["cands"] = [(f, int(is_gold(t, gold.get(r["id"], []))), t) for f, _, t in r["cands"]]
    # pairwise (RankSVM-style) logistic: positive minus negatives within a question
    X, y = [], []
    for r in train:
        pos = [c for c in r["cands"] if c[1]]
        neg = [c for c in r["cands"] if not c[1]]
        if not pos or not neg:
            continue
        rnd.shuffle(neg)
        for p_ in pos[:2]:
            for n_ in neg[:40]:
                d = [p_[0].get(k, 0.0) - n_[0].get(k, 0.0) for k in FEATS]
                X.append(d); y.append(1)
                X.append([-v for v in d]); y.append(0)
    from sklearn.linear_model import LogisticRegression
    cm = LogisticRegression(C=0.5, max_iter=3000, fit_intercept=False).fit(np.array(X), np.array(y))
    wc = {"bias": 0.0, "w": {k: float(v) for k, v in zip(FEATS, cm.coef_[0])}}
    F1 = [k for k in FEATS if not k.startswith(("ev_", "fr_"))]
    X1 = [[row[FEATS.index(k)] for k in F1] for row in X]
    cm1 = LogisticRegression(C=0.5, max_iter=3000, fit_intercept=False).fit(np.array(X1), np.array(y))
    wc1 = {"bias": 0.0, "w": {k: float(v) for k, v in zip(F1, cm1.coef_[0])}}

    def tops(rs):
        out = []
        for r in rs:
            if not r["cands"]:
                out.append((None, 0))
                continue
            class C:
                pass
            cl = []
            for c in r["cands"]:
                o = C()
                o.feats = dict(c[0])
                o.feats["z"] = wc["bias"] + sum(wc["w"][k] * c[0].get(k, 0.0) for k in FEATS)
                o.lab = c[1]
                cl.append(o)
            rank.softmax_scores(cl)
            t = qtext.get(r["id"], "")
            from nnqa import style as ST
            out.append((rank.conf_feats(cl, 0.0 if __import__("re").search(r"[A-Z]", t.strip()[1:]) else 1.0, ST.prob(t, json.load(open(rank.MODEL)))), cl[0].lab))
        return out
    # calibrate on real (hand-written) questions only: synthetic ones are easier and would inflate confidence
    tt = tops([r for r in train if r["id"].startswith(("d", "b2", "b3", "tq", "nq"))] if os.environ.get("CAL_HAND", "1") == "1" else train)
    Xc = [[f[k] for k in CONF] for f, lab in tt if f]
    yc = [lab for f, lab in tt if f]
    km = lr_fit(np.array(Xc), np.array(yc), C=1.0)
    wk = {"bias": float(km.intercept_[0]), "w": {k: float(v) for k, v in zip(CONF, km.coef_[0])}}

    def conf(f):
        return 1 / (1 + math.exp(-(wk["bias"] + sum(wk["w"][k] * f[k] for k in CONF))))
    for name, rs in (("train", train), ("tune", tune)):
        t = tops(rs)
        top1 = sum(lab for f, lab in t) / max(1, len(t))
        print(f"{name}: {len(rs)} q, top-1 {top1:.3f}, recall {sum(1 for r in rs if any(c[1] for c in r['cands'])) / max(1, len(rs)):.3f}")
        for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            ans = [(conf(f), lab) for f, lab in t if f and conf(f) >= th]
            right = sum(l for _, l in ans)
            print(f"   th {th:.1f}: answered {len(ans):4d} right {right:4d} prec {right / max(1, len(ans)):.3f}")
    # threshold: smallest th whose tune precision >= 0.85 (fallback 0.8)
    t = tops(tune if os.environ.get("TUNE_PREFIX") else tune + [r for r in train if r["id"].startswith(("d", "b2"))])
    best = 0.8
    for th in [x / 100 for x in range(20, 96)]:
        ans = [lab for f, lab in t if f and conf(f) >= th]
        if len(ans) >= 5 and sum(ans) / len(ans) >= 0.85:
            best = th
            break
    model = json.load(open(rank.MODEL)) if os.path.exists(rank.MODEL) else {}
    model["cand"] = wc
    model["cand1"] = wc1
    model["conf"] = wk
    model.setdefault("thresholds", {})["factoid"] = best
    json.dump(model, open(rank.MODEL, "w"), indent=1)
    print("factoid threshold", best)
    print("cand weights", {k: round(v, 2) for k, v in wc["w"].items()})
    print("conf weights", {k: round(v, 2) for k, v in wk["w"].items()})


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(sys.argv[2], sys.argv[3:])
    else:
        fit(sys.argv[2:])
