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


def zscore(feats, part="cand"):
    m = model().get(part) or HAND.get(part)
    return m["bias"] + sum(m["w"].get(k, 0.0) * v for k, v in feats.items() if k not in ("score", "z"))


def softmax_scores(cl):
    """Candidate scores: linear z, then softmax within the question (the pairwise ranker has no scale of its own)."""
    if not cl:
        return cl
    mx = max(c.feats["z"] for c in cl)
    es = [math.exp(c.feats["z"] - mx) for c in cl]
    tot = sum(es)
    for c, e in zip(cl, es):
        c.feats["score"] = e / tot
    cl.sort(key=lambda c: -c.feats["z"])
    return cl


def score_cands(cl, qclass="factoid", atype="THING"):
    for c in cl:
        c.feats["z"] = zscore(c.feats)
    return softmax_scores(cl)


def conf_feats(cl, lower=0.0, style=0.0):
    if not cl:
        return None
    f = cl[0].feats
    lower = f.get("q_lower", lower)
    style = f.get("q_style", style)
    z2 = cl[1].feats["z"] if len(cl) > 1 else f["z"] - 5
    return {"p1": f["score"], "margin": min(5.0, f["z"] - z2), "z1": f["z"], "prox1": f.get("prox", 0), "type1": f.get("type", 0),
            "support1": f.get("support", 0), "win1": f.get("win", 0), "ncand": math.log1p(len(cl)),
            "gz1": f.get("gz_match", 0), "subj1": f.get("subj_prox", 0), "q_lower": lower, "style": style,
            "lead1": f.get("lead_title", 0), "pp1": f.get("pp_cov", 0), "fr1": f.get("fr_all", 0)}


def confidence(cl, part="conf"):
    f = conf_feats(cl)
    if f is None:
        return 0.0
    return _lr(part if part in model() else "conf", f)


def threshold(name, default):
    return model().get("thresholds", {}).get(name, default)
