"""Request picking: find the request inside a rambling message.

When chat refuses a whole message, the request may sit behind chatter ("ok so this is kind of random but what is
30 multiplied by 3", "... so basically: what's the average of 23, 8, 5 and 24?"). Candidate starts are sentence
starts and the places where a question or an instruction begins; a start is allowed only if everything before it is
chatter: no digits, quotes, brackets or code, nothing that could carry part of the task. Earlier starts (which
keep more of the message) are tried first.
"""
import re

STRONG = (r"what|what's|whats|how|which|who|whom|whose|when|where|why|can you|could you|would you|will you|please|"
          r"calculate|compute|solve|work out|figure out|tell me|convert|write me|write a|give me")
WEAK = r"is|are|does|do|did|find|list|count|name|add|multiply|divide|subtract|here'?s|i have|i need|i want|a|an|the"
START = re.compile(r"(?:(?<=[.!?;:]\s)|(?<=\s[-–—]\s))(?=\w)|(?<=,\s)(?=(?:" + STRONG + "|" + WEAK + r")\b)|"
                   r"(?<=\s)(?=(?:" + STRONG + r")\b)", re.I)
CONTENT = re.compile(r"\d|(?:^|\s)['\"`][^'\"`]{1,60}['\"`]|[\[\]{}()=]|\b(?:def|print|return)\b")
TAIL = re.compile(r"(?<=[?])\s+[^?]*$")


def starts(text, limit=4):
    out = []
    for m in START.finditer(text):
        i = m.start()
        if i == 0 or CONTENT.search(text[:i]):
            continue
        rest = text[i:].strip()
        tail = TAIL.search(rest)
        if tail and not CONTENT.search(tail.group(0)):
            rest = rest[:tail.start()].strip()       # chatter after the question ("thanks so much!")
        if len(rest) < 8 or rest in out:
            continue
        if "?" not in rest and not CONTENT.search(rest) and not re.search(r"\b(?:" + STRONG + r")\b", rest, re.I):
            continue                                  # no question and no request in it: more chatter
        out.append(rest[0].upper() + rest[1:])
        if len(out) >= limit:
            break
    return out


def strip(text):
    """Chatter removed from an earlier turn: the first allowed start whose remainder carries content."""
    if not isinstance(text, str):
        return text
    for s in starts(text, limit=6):
        if CONTENT.search(s):
            return s
    return text
