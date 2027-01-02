"""Knowledge questions about the pictured thing, answered by choosing between the options the question
itself offers ("Is the instrument in this photo a string, a brass or a percussion instrument?").

The photo's label comes from the classifier; each option is scored by how often its distinguishing words
occur near the label in the local Wikipedia text (ws/wiki.py: suffix-array windows). The answer is the
option that clearly leads (at least 2 windows and 1.5 times the runner-up); otherwise the op refuses.
This is a retrieval prior, not a fact base: the QA agent's retrieve-and-cite module will replace it.
"""
import re
from flow import Fail
from ws.core import op

IMGREF = r"\b(?:photo|picture|image|pic|photograph|this thing|this object|this animal|this creature|this instrument|this vehicle|this tool|this machine|this building)\b"


def options(text):
    """'a fish, a bird or a dog' -> ['fish', 'bird', 'dog']; 'in water or on land' -> ['water', 'land']."""
    m = re.search(r"((?:(?:an? |the |in |on |for |something you )?[\w-]+(?: [\w-]+){0,2},\s*)*(?:an? |the |in |on |for |something you )?[\w-]+(?: [\w-]+){0,2},?\s+or\s+"
                  r"(?:an? |the |in |on |for |something you )?[\w-]+(?: [\w-]+){0,2})\s*\??\s*$", text, re.I)
    if not m:
        return None, None
    parts = [p.strip() for p in re.split(r",\s*(?:or\s+)?|\s+or\s+", m.group(1)) if p.strip()]
    clean = [re.sub(r"^(?:an?|the|in|on|for|something you)\s+", "", p, flags=re.I) for p in parts]
    return (clean, parts) if 2 <= len(clean) <= 5 else (None, None)


def label(ws):
    from ws.mods import vision
    lab, conf = vision._classify(vision.image(ws).raw)      # Fail: this reader declines
    ws.trace.append(("vision", "classify", f"{lab} ({'confident' if conf else 'uncertain'})"))
    return lab


@op("knowledge.choose", ins=("image",), out="word", cues="is are does or which what kind type used live")
def choose_op(ws, phrase):
    from ws.settings import off
    if off("knowledge") or not re.search(IMGREF, phrase, re.I):
        return None
    opts, raw = options(phrase)
    if not opts:
        return None
    r = qa(ws, "choice", question=_ground_question(ws, phrase), options=[[chr(97 + k), o] for k, o in enumerate(opts)])
    if r:
        a = r["answer"]
        for o in opts:
            if o.lower() in a.lower():
                return o
    from ws import wiki
    i, scores = wiki.choose(label(ws), opts)
    ws.trace.append(("knowledge", "choose", f"{opts} {scores}"))
    srt = sorted(scores, reverse=True)
    ws.stats["knowledge_weak"] = ws.stats.get("knowledge_weak", 0) + (1 if srt[0] < 3 * max(srt[1] if len(srt) > 1 else 0, 1) else 0)
    ws.stats["knowledge"] = ws.stats.get("knowledge", 0) + 1
    if i is None:
        raise Fail("no option clearly fits")
    return opts[i]


def condition(ws, clause):
    """'If the animal in the photo is a dog' -> True/False by comparing every such condition in the request;
    None if the clause is not such a condition or cannot be decided."""
    m = re.fullmatch(r"(?:if|when|in case) (?:the [\w\s]+? (?:in|from|shown in) (?:the|this) (?:photo|picture|image|pic)|it|this|it's|that)"
                     r"(?: is|'s)? (?:an? |the )?(.+?)", clause.strip().rstrip("?.!,").strip(), re.I)
    if not m or "image" not in ws.inputs:
        return None
    me = m.group(1).lower()
    alts = [a.lower().strip() for a in re.findall(r"\bif (?:the [\w\s]+? (?:in|from) (?:the|this) (?:photo|picture|image|pic)|it|this)(?: is|'s)? (?:an? |the )?([\w\s-]+?)(?=[,.;?]|$| then)",
                                                   ws.flow.text or "", re.I)]
    alts = list(dict.fromkeys(alts + [me]))
    from ws import wiki
    lab = label(ws)
    if len(alts) < 2:
        alts.append("something else")
    i, scores = wiki.choose(lab, alts)
    ws.trace.append(("knowledge", "condition", f"{alts} {scores}"))
    if i is None:
        return None
    return alts[i] == me


# ---------------------------------------------------------------------------- the QA pipeline (nonneural-qa)
def _ground_question(ws, q):
    """'the tool in this picture' -> 'a chain saw': the QA pipeline reads text, so the photo's label goes in."""
    if "image" not in ws.inputs:
        return q
    lab = label(ws)
    art = "an" if lab[:1].lower() in "aeiou" else "a"
    return re.sub(r"\b(?:the|this|that)\s+(?:[\w-]+\s+){0,2}?(?:in|from|shown in|pictured in|of) (?:this|the|my|that) (?:photo|picture|image|pic|photograph)\b"
                  r"|\bthis (?:thing|object|animal|creature|instrument|vehicle|tool|machine|building|device|item)\b",
                  f"{art} {lab}", q, flags=re.I)


def qa(ws, method, **kw):
    from ws.settings import off
    if off("qa"):
        return None
    from ws import workers
    r = workers.get("qa").call(method, timeout=120, **kw)
    ws.trace.append(("qa", method, {k: r.get(k) for k in ("answer", "refused", "confidence", "citations", "why", "route", "qclass", "atype")}))
    ws.stats["qa"] = ws.stats.get("qa", 0) + 1
    for key in ("route", "qclass", "atype"):                 # counts by route and question type, for calibration
        if r.get(key):
            k2 = f"qa_{key}_{r[key]}".lower()
            ws.stats[k2] = ws.stats.get(k2, 0) + 1
    if r.get("refused"):
        ws.stats["qa_refused"] = ws.stats.get("qa_refused", 0) + 1
    why = str(r.get("why") or "")
    if why:
        k3 = "qa_why_" + re.sub(r"[^a-z]+", "_", why.lower())[:24]
        ws.stats[k3] = ws.stats.get(k3, 0) + 1
    if r.get("error") or r.get("refused") or not r.get("answer"):
        return None
    ws.citations = getattr(ws, "citations", []) + list(r.get("citations") or [])[:2]
    ws.stats["qa_answered"] = ws.stats.get("qa_answered", 0) + 1
    return r


@op("qa.answer", ins=("text",), out="word", cues="")
def qa_answer(ws, phrase):
    """A knowledge question nothing else reads ("What do people normally cut with the tool in this picture?"),
    answered by the QA pipeline with a citation; refuses when the pipeline refuses."""
    if getattr(ws, "cur_level", None) != "clause":
        return None
    if not re.match(r"(?:what|which|who|where|when)\b", phrase.strip(), re.I):
        return None                                  # factoid questions only (the pipeline answers one fact)
    if getattr(ws.flow, "tool", None) or re.search(r"\b(?:sum|total|minus|plus|difference|product|average|times|divided|"
                                                   r"add|subtract|multiply|more than|less than)\b", phrase, re.I):
        return None                                  # a sum over a tool result or the conversation is not a fact to look up
    q = _ground_question(ws, phrase.strip().rstrip("?") + "?")
    if not self_contained(ws, q):
        ws.stats["qa_not_factoid"] = ws.stats.get("qa_not_factoid", 0) + 1
        return None
    r = qa(ws, "answer", question=q)
    if not r:
        return None
    return r.get("short") or re.sub(r"\s*\[[^\]]*\]\s*$", "", r["answer"])   # the source is shown once, at the end


CONTEXT_REF = re.compile(r"\b(?:it|its|it's|that|this|these|those|them|they|the (?:result|answer|output|input|grid|list|number|"
                         r"word|total|sum|function|rule|code|program|recording|clip|audio|digit|shape|shapes|square|squares|"
                         r"circle|circles|triangle|triangles|cell|cells|row|column|picture|image|photo)|my|your|our|me|i)\b", re.I)


def self_contained(ws, q):
    """A question QA can answer is a lookup that stands on its own: no digits to compute with and nothing
    that points back into the request (an earlier value, the grid, the list, the recording, the shapes);
    a reference to the photo counts only after the photo's label was put into the question."""
    if re.search(r"\d", q):
        return False
    return not CONTEXT_REF.search(q)
