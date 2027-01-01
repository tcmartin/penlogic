"""Learned merging/ranking: logistic candidate scorer + question-level confidence calibrator.

Both models are plain logistic regressions stored as JSON weights (trained on dev only by eval/train.py).
Until trained, hand-set weights are used.
"""
import json, math, os

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")

HAND = {
    "cand": {"bias": -4.0, "w": {"prox": 2.5, "win": 1.5, "adj": 1.5, "support": 0.8, "arts": 0.4, "type": 2.0,
                                  "lat_near": 0.5, "rank": 0.5, "bm25": 0.5, "inq": -2.0, "lead": 0.3, "subj": 0.5,
                                  "title": 0.3, "good_sents": 0.5, "rel_support": 0.8, "has_article": 0.2}},
    "conf": {"bias": -3.0, "w": {"p1": 4.0, "margin": 2.0, "prox1": 1.5}},
}

_M = None


def model():
    global _M
    if _M is None:
        _M = HAND
        if os.path.exists(MODEL):
            try:
                m = json.load(open(MODEL))
                _M = {**HAND, **m}
            except Exception:
                pass
    return _M


def _lr(part, feats):
    m = model().get(part) or HAND.get(part)
    z = m["bias"] + sum(m["w"].get(k, 0.0) * v for k, v in feats.items())
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def score_cands(cl, qclass="factoid", atype="THING"):
    part = "cand_" + atype if ("cand_" + atype) in model() else "cand"
    for c in cl:
        c.feats["score"] = _lr(part, {k: v for k, v in c.feats.items() if k != "score"})
    cl.sort(key=lambda c: -c.feats["score"])
    return cl


def conf_feats(cl):
    if not cl:
        return None
    p1 = cl[0].feats["score"]
    p2 = cl[1].feats["score"] if len(cl) > 1 else 0.0
    tot = sum(c.feats["score"] for c in cl[:10]) or 1.0
    f = cl[0].feats
    return {"p1": p1, "margin": p1 - p2, "share": p1 / tot, "prox1": f.get("prox", 0), "type1": f.get("type", 0),
            "support1": f.get("support", 0), "win1": f.get("win", 0), "ncand": math.log1p(len(cl))}


def confidence(cl, part="conf"):
    f = conf_feats(cl)
    if f is None:
        return 0.0
    return _lr(part if part in model() else "conf", f)


def threshold(name, default):
    return model().get("thresholds", {}).get(name, default)
