"""Filler matching shared by the blind-set scorer and the calibration trainer."""


def norm(x):
    x = str(x).strip().lower()
    try:
        v = float(x.replace(",", "").lstrip("$"))
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return x


STOP = {"the", "a", "an", "on", "in", "at", "by", "for", "during", "of", "to", "from", "his", "her", "their", "its", "my", "our", "your"}


def _words(x):
    return [t for t in str(x or "").lower().replace(",", " ").split() if t not in STOP]


def match(gold, f):
    """Gold filler vs our filler: same head, or (multiword gold, e.g. a time expression or a full name)
    our head is its last word or our text without prepositions/articles equals it."""
    g = norm(gold)
    if f is None:
        return False
    h = norm(f.get("head"))
    if h == g:
        return True
    gw = _words(g)
    if len(gw) > 1:
        last = gw[-1]
        if h in gw[-1:] or (h in gw and f.get("upos") == "PROPN") or (last.endswith("s") and h == last[:-1]) or (
                last.endswith("ies") and h == last[:-3] + "y"):
            return True
        tw = _words(f.get("text"))
        if tw == gw or " ".join(tw) == " ".join(gw):
            return True
    return False


