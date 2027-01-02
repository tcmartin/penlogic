"""Frame matching between the question and candidate sentences (structure layer, nonneural-structure).

A question parses into a frame with the wh-phrase in the role it asks about ("Who wrote X?" ->
agent = who, theme = X). A candidate is well supported when some sentence has a frame with a matching
predicate in which the candidate fills that same role and the other roles agree with the question.
This checks that the sentence answers the asked relation rather than just sharing words with it.
"""
import os, re, sys
from functools import lru_cache

STRUCT = os.environ.get("NNQA_STRUCT", "/media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/nonneural-qa/structure-freeze-3")
_ok = None


def available():
    global _ok, _frames, _parse
    if _ok is None:
        try:
            if STRUCT not in sys.path:
                sys.path.insert(0, STRUCT)
            from nnstruct import frames as f_, parse as p_
            _frames, _parse = f_, p_
            _ok = True
        except Exception:
            _ok = False
    return _ok


@lru_cache(maxsize=20000)
def frames_of(text):
    if not available() or len(text) > 600:
        return ()
    try:
        return tuple(_frames(text))
    except Exception:
        return ()


@lru_cache(maxsize=20000)
def parse_of(text):
    if not available() or len(text) > 600:
        return ()
    try:
        return tuple(tuple(s) for s in _parse(text))
    except Exception:
        return ()


WH_BY_TYPE = {"DATE": ("time",), "PLACE": ("location", "goal", "source"), "PERSON": ("agent", "recipient", "beneficiary"),
              "NUMBER": ("amount",), "ORG": ("agent", "location"), "WORK": ("theme",), "THING": ("theme", "instrument")}


def question_frame(q):
    """(frame, wh roles) for the question's main event, or (None, ())."""
    fs = frames_of(q.stem.strip())
    if not fs:
        # "When did the Berlin Wall fall?" -> "The Berlin Wall did fall." (the wh role comes from the answer type)
        m = re.match(r"^(?:when|where|why|how|in what year|in which year|what year|in which \w+|in what \w+)\s+(did|does|do|was|were|is|are|has|have|had)\s+(.+?)\s*\??$", q.stem.strip(), re.I)
        if m:
            words = m.group(2).split()
            if len(words) >= 2:
                decl = " ".join(words[:-1]) + f" {m.group(1).lower()} " + words[-1] + "."
                fs = frames_of(decl[:1].upper() + decl[1:])
    if not fs:
        return None, ()
    f = None
    for x in fs:
        if any(r.get("wh") for r in x["roles"].values()):
            f = x
            break
    if f is None:
        f = fs[-1]
    wh = tuple(k for k, r in f["roles"].items() if r.get("wh"))
    if not wh:
        wh = WH_BY_TYPE.get(q.atype, ())
    return f, wh


def _norm(s):
    return " " + re.sub(r"[^a-z0-9]+", " ", s.lower()).strip() + " "


def _pred_sim(a, b, soft):
    if a["pred"] == b["pred"]:
        return 1.0
    if a.get("vn") and b.get("vn") and a["vn"].split("-")[0] == b["vn"].split("-")[0]:
        return 0.8
    pa, pb = a["pred"].split()[0], b["pred"].split()[0]
    s = soft(pa, pb)
    if s >= 0.5:
        return 0.7 * s
    if a.get("event") and a.get("event") == b.get("event") and a["event"] not in ("other", "be", "do"):
        return 0.3
    return 0.0


def cand_feats(qf, wh, cand_text, sentences, soft):
    """Best frame evidence for one candidate over its support sentences."""
    out = {"fr_pred": 0.0, "fr_slot": 0.0, "fr_agree": 0.0, "fr_all": 0.0, "fr_wrong": 0.0, "fr_conflict": 0.0}
    if qf is None:
        return out
    cn = _norm(cand_text)
    ctoks = [t for t in cn.split() if len(t) > 1]
    if not ctoks:
        return out
    others = {k: r for k, r in qf["roles"].items() if not r.get("wh") and k not in wh}
    for sent in sentences:
        for f in frames_of(sent):
            ps = _pred_sim(qf, f, soft)
            if ps == 0:
                continue
            slot, wrong = 0.0, 0.0
            for r, fil in f["roles"].items():
                ft = _norm(fil.get("text") or "")
                if any((" " + t + " ") in ft for t in ctoks) or _norm(str(fil.get("head", ""))).strip() in cn.split():
                    if r in wh:
                        slot = 1.0
                    elif r in others:
                        wrong = 1.0
            agree = 0.0
            if others:
                hit = 0
                for r, fil in others.items():
                    h = _norm(str(fil.get("head", ""))).strip()
                    if not h:
                        continue
                    same = f["roles"].get(r)
                    if same and (" " + h + " ") in _norm(same.get("text") or "") + _norm(str(same.get("head", ""))):
                        hit += 1
                    elif any((" " + h + " ") in _norm(x.get("text") or "") for x in f["roles"].values()):
                        hit += 0.5
                agree = hit / len(others)
            allf = ps * slot * (0.5 + 0.5 * agree)
            if allf > out["fr_all"] or (allf == out["fr_all"] and ps > out["fr_pred"]):
                out.update({"fr_pred": ps, "fr_slot": slot, "fr_agree": agree, "fr_all": allf})
                if allf > 0:
                    out["_sent"] = sent
            if wrong and ps >= 0.7 and not slot:
                out["fr_wrong"] = 1.0
            # the asked role is filled by something else in a frame that matches the question (the other spouse,
            # the character rather than the actor)
            if ps >= 0.7 and agree >= 0.5 and not slot:
                for r in wh:
                    fil = f["roles"].get(r)
                    if fil and (fil.get("text") or "").strip() and not any((" " + t + " ") in _norm(fil.get("text") or "") for t in ctoks):
                        out["fr_conflict"] = 1.0
    return out


CAUSAL = {"because", "since", "so", "by", "due", "through", "thanks", "owing", "when", "if", "to"}


def causal_clauses(sent):
    """Reason, purpose and means clauses attached to predicates: [(head lemma, marker, clause text)]."""
    out = []
    for s in parse_of(sent):
        words = list(s)
        by_i = {w.i: w for w in words}
        kids = {}
        for w in words:
            kids.setdefault(w.head, []).append(w)
        for w in words:
            if w.deprel not in ("advcl", "obl", "xcomp", "ccomp"):
                continue
            marks = [k for k in kids.get(w.i, []) if k.deprel in ("mark", "case") and k.lemma.lower() in CAUSAL]
            if not marks:
                continue
            m = marks[0].lemma.lower()
            if m == "as" and w.upos != "VERB":
                continue
            if m == "to" and w.upos != "VERB":
                continue
            if m == "by" and not (w.xpos == "VBG" or w.upos == "VERB"):
                continue
            if m == "when" or m == "if":
                kind = "condition"
            elif m in ("to", "so"):
                kind = "purpose"
            elif m == "by" or m == "through":
                kind = "means"
            else:
                kind = "reason"
            # clause span = the subtree of w
            span = set([w.i])
            frontier = [w.i]
            while frontier:
                x = frontier.pop()
                for k in kids.get(x, []):
                    if k.i not in span:
                        span.add(k.i)
                        frontier.append(k.i)
            lo, hi = min(span), max(span)
            text = sent[by_i[lo].start:by_i[hi].end] if by_i[lo].start is not None else ""
            head = by_i.get(w.head)
            out.append((head.lemma if head else "", kind, m, text))
    return out
