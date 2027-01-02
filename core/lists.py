"""Named lists kept in the conversation (a shopping list, a to-do list): a list value in working memory.

Statements add or remove items ("start a shopping list, put cheese on it", "also add milk and bananas", "oh and
onions too", "take the milk off"); questions read it back ("what's on my list?", "how many things are on it?").
The conversation carries the state, so nothing is stored between chats.
"""
import re

NAME = r"(?:(shopping|grocery|groceries|to-?do|todo|packing|reading|guest|wish|bucket|chore)\s+)?list"
ITEM_SPLIT = re.compile(r"\s*(?:,\s*(?:and\s+)?|\band\b|&)\s*")
STOPI = re.compile(r"^(?:some|a|an|the|more|few|couple of|bit of|bunch of|bag of|two|three|four|five)\s+", re.I)


def _text(m):
    c = m.get("content")
    return c if isinstance(c, str) else ""


def _items(s):
    s = re.sub(r"\b(?:to|on|onto|in)\s+(?:it|that|the list|my\s+\w*\s*list|the\s+\w+\s+list|my list)\b.*$", "", s, flags=re.I)
    s = re.sub(r"\b(?:too|as well|also|please|thanks|thank you)\b", "", s, flags=re.I)
    out = []
    for p in ITEM_SPLIT.split(s.strip(" .!?")):
        p = STOPI.sub("", p.strip(" .!?'\"")).strip()
        if p and len(p.split()) <= 3 and not re.search(r"\b(?:list|it|them|that|this)\b", p, re.I):
            out.append(p.lower())
    return out


def state(messages):
    """The list built up by the user turns before the last one: (name, items) or None."""
    name, items, active = None, [], False
    for m in messages[:-1]:
        if m.get("role") != "user":
            continue
        t = _text(m)
        for sent in re.split(r"(?<=[.!?])\s+", t):
            st = re.search(r"\b(?:start|make|create|begin|open|keep)\b[^.?!]{0,20}?\b(?:a|an|my|the|new)\s+" + NAME, sent, re.I)
            if st:
                name, items, active = (st.group(1) or "").lower() or "list", [], True
                continue
            if not active:
                continue
            add = re.search(r"\b(?:put|add|include|throw in|stick|write(?: down)?|jot down)\b\s+(.+)", sent, re.I)
            too = re.match(r"\s*(?:oh,?\s+)?(?:and|also|plus)\s+(.+?)\s+(?:too|as well)\s*[.!]?\s*$", sent, re.I)
            rem = re.search(r"\b(?:remove|delete|take|cross|strike|drop)\b\s+(?:off\s+)?(.+?)(?:\s+off)?(?:\s+(?:from|off)\b.*)?[.!]?\s*$", sent, re.I)
            if add:
                items += [i for i in _items(add.group(1)) if i not in items]
            elif too:
                items += [i for i in _items(too.group(1)) if i not in items]
            elif rem:
                for i in _items(rem.group(1)):
                    items = [x for x in items if x != i and x.rstrip("s") != i.rstrip("s")]
    return (name, items) if name else None


def answer(messages):
    q = _text(messages[-1])
    ask = re.search(r"\b(?:what(?:'s| is| are| do i have)?|read (?:me|back)|show me|tell me)\b[^?]{0,40}\b(?:on|in)\s+(?:my|the|our)\s+(?:\w+\s+)?list", q, re.I)
    count = re.search(r"\bhow many\b[^?]{0,40}\b(?:on|in)\s+(?:my|the|our)\s+(?:\w+\s+)?list", q, re.I)
    if not (ask or count):
        before, after = state(messages), state(messages + [{"role": "user", "content": ""}])
        if after and after != before:       # this turn changed a list: say what it holds now
            name, items = after
            what = f"your {name} list" if name != "list" else "the list"
            return (f"OK, {what} has " + (", ".join(items) if items else "nothing") + " on it.",
                    {"route": "core:list", "evidence": {"n": len(items)}})
        return None
    st = state(messages)
    if not st or not st[1]:
        return None
    items = st[1]
    info = {"route": "core:list", "evidence": {"pattern": "list:memory", "n": len(items)}}
    if count:
        return f"{len(items)}: " + ", ".join(items) + ".", info
    return ", ".join(items[:-1]) + (" and " if len(items) > 1 else "") + items[-1] + ".", info
