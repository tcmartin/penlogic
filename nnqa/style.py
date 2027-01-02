"""Question style: our blind-set style vs public trivia (TriviaQA/NQ) style, from surface features only.
A logistic model over these features is fitted by eval/style_fit.py and stored in model.json['style']."""
import math, re

POP = set("song songs album film movie movies tv show season episode sang sings sung played plays character actor actress "
          "singer band series game lyrics voice cast starring star stars wrestler football premier league nba nfl "
          "cartoon anime comic marvel disney netflix".split())


def feats(q):
    t = q.strip()
    words = re.findall(r"[A-Za-z']+", t)
    wl = [w.lower() for w in words]
    caps = sum(1 for w in words[1:] if w[:1].isupper())
    return {
        "lower": 0.0 if re.search(r"[A-Z]", t[1:]) else 1.0,
        "noq": 0.0 if t.endswith("?") else 1.0,
        "len": min(len(words), 40) / 40,
        "digits": 1.0 if re.search(r"\d", t) else 0.0,
        "which": 1.0 if wl[:1] == ["which"] or " which " in " " + " ".join(wl[:3]) + " " else 0.0,
        "wh": 1.0 if wl[:1] and wl[0] in ("who", "what", "when", "where", "which", "how", "why") else 0.0,
        "quote": 1.0 if re.search(r"['\"‘“].+['\"’”]", t) else 0.0,
        "pop": min(1.0, sum(1 for w in wl if w in POP) / 2),
        "capratio": caps / max(1, len(words) - 1),
    }


def prob(q, model):
    m = model.get("style")
    if not m:
        return 0.0
    f = feats(q)
    z = m["bias"] + sum(m["w"].get(k, 0.0) * v for k, v in f.items())
    return 1 / (1 + math.exp(-max(-30, min(30, z))))
