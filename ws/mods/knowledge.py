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
    lab, conf = vision._classify(vision.image(ws).raw)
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
    from ws import wiki
    i, scores = wiki.choose(label(ws), opts)
    ws.trace.append(("knowledge", "choose", f"{opts} {scores}"))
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
