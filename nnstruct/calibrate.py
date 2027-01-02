"""Calibrated attach-or-drop decision for optional roles.

Rules in roles.py propose roles; this module decides, for every phrase in the predicate's clause
that could be an optional role (prepositional phrases attached to the verb or to one of its
arguments, time and place adverbs, bare time nouns), which role it fills, or none.

Features: the rule-based proposal, the preposition, where the phrase hangs (verb or which argument),
the noun's WordNet categories, the event class and VerbNet licensing of the preposition, and
treebank statistics of how often the verb takes that preposition as an oblique versus how often
the host noun takes it as a modifier (models_dir()/attach_stats.json, counted on the treebank
training files of the model set).

The classifier is an averaged multiclass perceptron trained on the used blind role sets
(sets 1 and 2; scripts/train_calibrate.py). Weights: models/calibrate.json. Without weights the
rule-based roles are returned unchanged.
"""
import json
import math
import os

from .config import models_dir, SHARED

ROLES = ("none", "location", "goal", "source", "time", "instrument", "beneficiary", "recipient", "theme")
# amounts and durations (numbers with units) stay with the rules: the classifier never moves or drops them
OPTIONAL = ("location", "goal", "source", "time", "instrument", "beneficiary", "recipient")
_W = [None]
_A = [None]
THRESH = [float(os.environ.get("NNSTRUCT_ATTACH_T", "3"))]


def attach_weights():
    if _A[0] is None:
        # trained on the model set's own treebank dev data (EWT-only sets carry no GUM-derived weights)
        p = os.path.join(models_dir(), "attach.json")
        if not os.path.exists(p):
            p = os.path.join(SHARED, "attach.json")
        _A[0] = json.load(open(p)) if os.path.exists(p) and not os.environ.get("NNSTRUCT_NOCALIB") else {}
    return _A[0]
_S = [None]
RECORD = []          # training mode: candidates are appended here when RECORDING[0] is True
RECORDING = [False]


def weights():
    if _W[0] is None:
        p = os.path.join(SHARED, "calibrate.json")
        _W[0] = json.load(open(p)) if os.path.exists(p) and not os.environ.get("NNSTRUCT_NOCALIB") else {}
    return _W[0]


def stats():
    if _S[0] is None:
        p = os.path.join(models_dir(), "attach_stats.json")
        if not os.path.exists(p):
            p = os.path.join(SHARED, "attach_stats.json")
        _S[0] = json.load(open(p)) if os.path.exists(p) else {"v": {}, "n": {}, "vp": {}, "np": {}}
    return _S[0]


def learn_stats(sents, path):
    """Treebank counts: verb+prep as oblique, noun+prep as nominal modifier."""
    from collections import Counter
    v, n, vp, np_ = Counter(), Counter(), Counter(), Counter()
    for s in sents:
        for i, (h, rel) in enumerate(zip(s.head, s.deprel)):
            if not h:
                continue
            case = [s.form[j].lower() for j in range(len(s)) if s.head[j] == i + 1 and s.deprel[j] == "case"]
            if not case:
                continue
            p = case[0]
            hl = s.lemma[h - 1].lower()
            if rel.startswith("obl") and s.upos[h - 1] in ("VERB", "AUX", "ADJ"):
                v[hl + "|" + p] += 1; vp[p] += 1
            elif rel.startswith("nmod") and s.upos[h - 1] in ("NOUN", "PROPN", "PRON", "NUM"):
                n[hl + "|" + p] += 1; np_[p] += 1
    json.dump({"v": dict(v), "n": dict(n), "vp": dict(vp), "np": dict(np_)}, open(path, "w"))


def _bucket(x):
    return "%d" % max(-3, min(3, int(round(x))))


def features(T, v, x, prop, info):
    """Feature strings for candidate token x of predicate v."""
    from .roles import noun_cats, _timey, is_animate, is_money, prep_of, vn_preps, coarse_event
    from . import wordnet as wn
    w = T[x]
    p = prep_of(T, w) or ("<none>" if w.upos != "ADV" else "<adv>")
    host = "verb" if w.head == v.i else ("arg:" + T[w.head].deprel.split(":")[0] if w.head else "root")
    if w.head and w.head != v.i and T[w.head].head != v.i:
        host = "deep"
    cats = sorted(noun_cats(w)) if w.upos in ("NOUN", "PROPN") else []
    lex = wn.lexname(w.lemma.lower(), "n") if w.upos == "NOUN" else w.upos
    ev = coarse_event(info["ev"])
    fine = info["ev"]
    S = stats()
    vl = info["base"]
    hv = S["v"].get(vl + "|" + p, 0)
    hn = S["n"].get((T[w.head].lemma.lower() if w.head else "") + "|" + p, 0) if host != "verb" else 0
    tot_vp = S["vp"].get(p, 0) + 1
    tot_np = S["np"].get(p, 0) + 1
    prior = math.log((tot_vp) / (tot_np))
    f = ["b", "prop=" + str(prop), "prep=" + p, "host=" + host, "prep+prop=%s|%s" % (p, prop), "host+prop=%s|%s" % (host, prop),
         "prep+host=%s|%s" % (p, host), "lex=" + str(lex), "ev=" + ev, "fine=" + fine, "prep+ev=%s|%s" % (p, ev),
         "prop+ev=%s|%s" % (prop, ev), "vprior=" + _bucket(prior), "vcount=" + _bucket(math.log(hv + 1)),
         "ncount=" + _bucket(math.log(hn + 1)), "v-n=" + _bucket(math.log(hv + 1) - math.log(hn + 1)),
         "lic=%d" % (p in vn_preps(vl)), "prep+lic=%s|%d" % (p, p in vn_preps(vl)),
         "timey=%d" % _timey(w), "anim=%d" % is_animate(T, x), "money=%d" % is_money(T, x),
         "propn=%d" % (w.upos == "PROPN"), "place=%d" % bool(set(cats) & {"location", "structure"}),
         "prep+place=%s|%d" % (p, bool(set(cats) & {"location", "structure"})), "prep+timey=%s|%d" % (p, _timey(w)),
         "placement=%d" % info["placement"], "prep+placement=%s|%d" % (p, info["placement"]),
         "side=%s" % ("before" if x < v.i else "after"), "passive=%d" % info["passive"]]
    for c in cats:
        f.append("cat=" + c)
        f.append("prep+cat=%s|%s" % (p, c))
    if host != "verb" and w.head:
        hw = T[w.head]
        f.append("hostplace=%d" % bool(noun_cats(hw) & {"location", "structure"}) if hw.upos in ("NOUN", "PROPN") else "hostplace=x")
        f.append("hostanim=%d" % is_animate(T, hw.i))
    return f


TRANSFER_TO = {"give", "hand", "pass", "send", "lend", "sell", "pay", "offer", "mail", "return", "toss", "throw", "show",
               "bring", "deliver", "donate", "award", "loan", "trade", "feed", "serve", "teach", "leave", "owe"}


def candidates(T, v, fill, core_idx):
    """Token indices in v's clause that could fill an optional role."""
    from .roles import _clause_tokens, _timey
    out = []
    for k in sorted(_clause_tokens(T, v.i)):
        if k == v.i or k in core_idx:
            continue
        w = T[k]
        if w.upos in ("NOUN", "PROPN", "NUM", "PRON"):
            has_case = any(c.deprel == "case" for c in T.children(k))
            if has_case or (w.deprel.startswith(("obl", "nmod:tmod", "nmod:unmarked", "nmod:npmod")) and w.head == v.i) or (
                    _timey(w) and w.deprel.startswith(("obl", "nmod"))):
                if w.deprel in ("nmod:poss", "compound", "flat", "appos", "conj"):
                    continue
                out.append(k)
        elif w.upos == "ADV" and w.head == v.i and w.form.lower() in (
                "yesterday", "today", "tomorrow", "tonight", "here", "there", "home", "abroad", "downtown", "upstairs",
                "downstairs", "outside", "inside", "away", "back", "earlier", "later", "recently"):
            out.append(k)
    # fillers of optional roles that came from elsewhere (reattachment) are candidates too
    for r, f in fill.items():
        if r in OPTIONAL and f and f.get("sent") == T.w[0].sent and f.get("i") and f["i"] not in out and f["i"] not in core_idx \
                and f["i"] != v.i and not f.get("wh") and f["i"] in _clause_tokens(T, v.i):
            out.append(f["i"])
    return out


def _unit_kind(T, k):
    from .quantity import unit_of, unit_kind
    return unit_kind(unit_of(T, k))


def apply(T, v, fill, sl, info, antecedents):
    """Return fill with optional roles decided by the classifier (or recorded for training)."""
    from .roles import mention
    W = weights()
    if not W and not attach_weights() and not RECORDING[0]:
        return fill
    core_idx = set()
    for r in ("amount", "duration"):
        f = fill.get(r)
        if f and f.get("sent") == T.w[0].sent and f.get("i"):
            core_idx.add(f["i"])
    from .quantity import num_tokens
    for k in ("subj", "obj", "iobj"):
        if k in sl:
            core_idx.add(sl[k])
            try:
                h = mention(T, sl[k]).get("i")       # "3 of her neighbours": the filler is the group noun
                if h:
                    core_idx.add(h)
            except Exception:
                pass
    for r in ("agent", "theme"):
        f = fill.get(r)
        if f and f.get("sent") == T.w[0].sent and f.get("i"):
            core_idx.add(f["i"])
    prop_of = {}
    for r, f in fill.items():
        if r in OPTIONAL and f and f.get("sent") == T.w[0].sent and f.get("i"):
            prop_of[f["i"]] = r
    from .roles import _timey
    # numbers with units and time phrases stay with the rules (time was already 98% precise)
    cands = [k for k in candidates(T, v, fill, core_idx) if not (num_tokens(T, k) and _unit_kind(T, k) in ("money", "measure", "duration"))
             and not (prop_of.get(k) == "time" or _timey(T[k]))
             # "gave the letter to Ben": a person after "to" with a transfer verb is its recipient
             and not (prop_of.get(k) == "recipient" and (T[k].upos == "PROPN" or T[k].upos == "PRON") and
                      v.lemma.lower() in TRANSFER_TO)]
    if RECORDING[0]:
        for k in cands:
            RECORD.append({"feats": features(T, v, k, prop_of.get(k, "none"), info), "prop": prop_of.get(k, "none"),
                           "mention": mention(T, k, antecedents), "sent": T.w[0].sent, "i": k, "v": v.i})
        return fill
    scored = []
    A = attach_weights()
    for k in cands:
        fs = features(T, v, k, prop_of.get(k, "none"), info)
        sc = {r: sum(W.get(r, {}).get(f, 0.0) for f in fs) for r in ROLES}
        if A:
            # attach-or-drop from the treebank model; the role among roles from the blind-set model
            sa = sum(A.get(f, 0.0) for f in fs)
            if sa < THRESH[0]:
                continue
            roles_only = {r: x for r, x in sc.items() if r != "none"}
            best = max(roles_only, key=roles_only.get) if W else prop_of.get(k, "none")
            if os.environ.get("NNSTRUCT_CALIB_MODE", "model") == "rules" and prop_of.get(k):
                best = prop_of[k]           # the rules name the role; the models decide attach
            if best == "none" or (not W and best not in OPTIONAL):
                continue
            scored.append((sa, best, k))
            continue
        best = max(sc, key=sc.get)
        scored.append((sc[best] - sc.get("none", 0.0), best, k))
    new = {r: f for r, f in fill.items() if not (r in OPTIONAL and f and f.get("sent") == T.w[0].sent and f.get("i") in prop_of
                                                   and f.get("i") in cands)}
    for margin, r, k in sorted(scored, reverse=True):
        if r == "none" or r in new:
            continue
        if r == "theme" and "theme" in new:
            continue
        m = fill.get(prop_of.get(k)) if prop_of.get(k) else None
        new[r] = m if (m is not None and m.get("i") == k) else mention(T, k, antecedents)
    kept = [m for m, r, k in scored if r != "none"]
    dropped = [k for k in cands if k not in {k2 for _, _, k2 in scored}]
    new["_calib"] = {"min_kept": min(kept) - THRESH[0] if kept else None, "n_dropped": len(dropped), "n_cands": len(cands)}
    return new
