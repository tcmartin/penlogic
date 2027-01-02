"""Words the user defines in chat ("to flenk a number, you add 7 and then double it") become operations.

A definition is kept in the conversation itself (chat is stateless; the messages carry it). Using the word
("flenk 4", "what do you get when you flenk 4?") runs the definition's instructions on the value through the chat
grammar, the same way "what is 4" followed by "add 7 and then double it" would be answered. Only the final value is
given, and only when the grammar read every instruction.
"""
import re

from . import decide

DEF = re.compile(r"^\s*to\s+([a-z][a-z'-]{1,20})\s+(?:a|an|the|any)?\s*(number|word|name|list|string|thing|value)?\s*,?\s*"
                 r"(?:you\s+(?:just\s+)?|we\s+|just\s+)?(.{3,160}?)\s*[.!]?\s*$", re.I)
COMMON = set("be do go get make take give see say know think find use work call try ask need feel become leave put "
             "mean keep let begin seem help show hear play run move live believe bring happen write sit stand lose pay "
             "meet include continue set learn change lead understand watch follow stop create speak read spend grow "
             "open walk win teach offer remember consider appear buy serve die send build stay fall cut reach kill raise "
             "pass sell decide return explain hope develop carry break receive agree support hit produce eat cover catch "
             "draw choose add double halve square reverse count multiply divide subtract sum sort the a an my your our "
             "this that it its their his her".split())


def _text(m):
    c = m.get("content")
    return c if isinstance(c, str) else ""


def definitions(messages):
    out = {}
    for m in messages[:-1]:
        if m.get("role") != "user":
            continue
        for sent in _clauses(_text(m)):
            d = DEF.search(sent)
            if d and d.group(1).lower() not in COMMON:
                out[d.group(1).lower()] = ((d.group(2) or "thing").lower(), d.group(3))
    return out


def _clauses(text):
    """Sentences, and what follows a colon ("Remember this: to blorp a word, ...")."""
    return [c for c in re.split(r"(?<=[.!?])\s+|:\s+", text or "") if c.strip()]


def definition(text):
    for c in _clauses(text):
        d = DEF.search(c)
        if d and d.group(1).lower() not in COMMON:
            return d
    return None


def is_definition(text):
    return bool(definition(text)) and bool(re.search(r"\b(?:rule|remember|means?|define|made up|here'?s)\b|^\s*to\b", text or "", re.I))


VAL = r"(-?\d+(?:\.\d+)?|'[^']{1,30}'|\"[^\"]{1,30}\"|[A-Za-z]+)"


def use(messages, respond):
    """(reply, info) when the last turn applies a defined word, else None. `respond(messages)` is chat's own turn."""
    defs = definitions(messages)
    if not defs:
        return None
    q = _text(messages[-1])
    for verb, (kind, body) in defs.items():
        m = re.search(rf"\b{re.escape(verb)}(?:s|ed|ing)?\b\s+(?:the\s+(?:word|number|name|list)\s+|it\s+on\s+)?{VAL}", q, re.I)
        if not m:
            continue
        x = m.group(1)
        lit = x.strip("'\"")
        if kind == "number" and not re.fullmatch(r"-?\d+(?:\.\d+)?", lit):
            continue
        first = f"what is {lit}" if re.fullmatch(r"-?\d+(?:\.\d+)?", lit) else f"the word '{lit}'"
        msgs = [{"role": "user", "content": first}]
        out = respond(msgs)
        msgs += [{"role": "assistant", "content": out}, {"role": "user", "content": body}]
        out = respond(msgs)
        info = {"route": "core:define", "evidence": {"verb": verb, "body": body, "reply": out[:120]}}
        if not out or out.startswith("I can't") or "can't" in out[:40]:
            return None, info
        final = out.rstrip(". ").split(";")[-1].strip()
        if not final or not decide.answer("define:flow", 0.85):
            return None, info
        info["evidence"]["pattern"] = "define:flow"
        return final, info
    return None
