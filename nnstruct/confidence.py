"""Per-frame confidence: the estimated probability that every role the event has is found with the
right filler (an extra role the gold frame leaves out doesn't count against it).

A logistic model over signals of trouble: the parser's beam margin for the sentence, how many
words had several candidate tags, unknown words, sentence length, the kind of frame (verb,
light verb, event noun, copula ...), whether VerbNet knew the verb, voice, pronoun fillers,
how close the kept optional roles were to the attach threshold, and how the main frame was found.
Trained on the used blind role sets (scripts/train_confidence.py); calibration is checked on the
current blind dev half. Weights: models/confidence.json. Without weights confidence is None.
"""
import json
import math
import os

from .config import SHARED

_W = [None]


def weights():
    if _W[0] is None:
        p = os.path.join(SHARED, "confidence.json")
        _W[0] = json.load(open(p)) if os.path.exists(p) else {}
    return _W[0]


def _b(x, cuts):
    for k, c in enumerate(cuts):
        if x <= c:
            return str(k)
    return str(len(cuts))


def features(fr, T, amb=None):
    f = {"bias": 1.0}
    ws = T.w
    m = ws[0].margin if ws and getattr(ws[0], "margin", None) is not None else None
    if m is not None:
        f["margin_b" + _b(m, (2, 5, 10, 20, 40, 80))] = 1.0
        f["log_margin"] = math.log1p(max(0.0, m)) / 5.0
    else:
        f["margin_none"] = 1.0
    nc = [w.ncand for w in ws if getattr(w, "ncand", None)]
    amb_words = sum(1 for x in nc if x > 1)
    f["ambig_b" + _b(amb_words, (0, 1, 2, 4))] = 1.0
    n = len(ws)
    f["len_b" + _b(n, (6, 10, 15, 22, 30))] = 1.0
    if amb is not None:
        unk = sum(1 for w in ws if w.upos not in ("PUNCT", "PROPN", "NUM") and w.form.lower() not in amb)
        f["unk_b" + _b(unk, (0, 1, 2))] = 1.0
    kind = fr.get("kind") or ("light" if fr.get("light") else "nominal" if fr.get("nominal") else "use" if fr.get("via") else "verb")
    f["kind=" + kind] = 1.0
    f["event=" + str(fr.get("event"))] = 1.0
    f["vn=%d" % bool(fr.get("vn"))] = 1.0
    f["voice=" + str(fr.get("voice"))] = 1.0
    roles = fr.get("roles", {})
    f["nroles_b" + _b(len(roles), (1, 2, 3, 4))] = 1.0
    f["pron_filler"] = float(any(r.get("pron") for r in roles.values()))
    f["wh"] = float(any(r.get("wh") for r in roles.values()))
    for r in ("agent", "theme", "recipient", "location", "goal", "source", "time", "instrument", "amount"):
        if r in roles:
            f["has_" + r] = 1.0
    c = fr.get("_calib") or {}
    if c.get("min_kept") is not None:
        f["calib_min_b" + _b(c["min_kept"], (1, 3, 6, 12))] = 1.0
    f["calib_dropped_b" + _b(c.get("n_dropped") or 0, (0, 1, 2))] = 1.0
    f["main_rank"] = float(fr.get("_main_rank", 0))
    f["stable=%s" % fr.get("_stable", "na")] = 1.0
    f["nsent_b" + _b(fr.get("sent", 0), (0, 1))] = 1.0
    return f


def score(fr, T, amb=None):
    W = weights()
    if not W:
        return None
    z = sum(W.get(k, 0.0) * v for k, v in features(fr, T, amb).items())
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
