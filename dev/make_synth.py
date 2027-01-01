"""Synthetic training questions from Wikipedia lead sentences (dev/training only).

Templates turn a lead sentence into a question whose answer is a span of it. Only articles with many
passages are used, as a crude popularity filter, since real questions ask about well-known things.
"""
import json, random, re, sys
sys.path.insert(0, __file__.rsplit("/", 2)[0])
from nnqa import search
from nnqa.text import sentences

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
D = r"(?:\d{1,2} (?:%s) \d{4}|(?:%s) \d{1,2}, \d{4}|\d{4})" % (MONTHS, MONTHS)
COUNTRIES = set(l.strip() for l in """Afghanistan Albania Algeria Argentina Armenia Australia Austria Azerbaijan Bangladesh Belarus Belgium Bolivia Brazil Bulgaria Cambodia Cameroon Canada Chile China Colombia Croatia Cuba Cyprus Denmark Ecuador Egypt England Estonia Ethiopia Finland France Georgia Germany Ghana Greece Hungary Iceland India Indonesia Iran Iraq Ireland Israel Italy Japan Jordan Kazakhstan Kenya Latvia Lebanon Lithuania Malaysia Mexico Mongolia Morocco Nepal Netherlands Nigeria Norway Pakistan Peru Philippines Poland Portugal Romania Russia Scotland Serbia Slovakia Slovenia Spain Sweden Switzerland Syria Taiwan Tanzania Thailand Tunisia Turkey Uganda Ukraine Uruguay Venezuela Vietnam Wales Zimbabwe""".split())


def year(s):
    m = re.search(r"\d{4}", s)
    return m.group(0) if m else None


def clean_title(t):
    return re.sub(r"\s*\(.*?\)\s*$", "", t).strip()


def gen(h):
    t = clean_title(h["t"])
    x = h["x"]
    lines = x.split("\n")
    if len(lines) > 1 and len(lines[0]) < 90 and not lines[0].rstrip().endswith("."):
        x = "\n".join(lines[1:])
    ss = sentences(x)
    if not ss:
        return []
    s0 = ss[0]
    out = []
    m = re.search(r"\((?:[^()]*?;\s*)?(?:born )?(" + D + r")\s*[–-]\s*(" + D + r")\)", s0[:300])
    if m and not re.match(r"^(USS|HMS|SS|RMS|HMAS|The) ", h["t"]) and re.search(r"\b(was|is) an? ", s0) and not re.search(r"\b(ship|vessel|building|house|dynasty|company|band|family)\b", s0[:250]):
        out.append(("factoid", f"When was {t} born?", [year(m.group(1))]))
        out.append(("factoid", f"In what year did {t} die?", [year(m.group(2))]))
        out.append(("compute", f"How old was {t} when he died?" if " he " in x or " his " in x else f"How old was {t} when she died?", None, (m.group(1), m.group(2))))
    m = re.search(r"\(born (" + D + r")\)", s0[:300])
    if m:
        out.append(("factoid", f"In which year was {t} born?", [year(m.group(1))]))
    m = re.match(r"^(?:The )?(.+?) is the capital(?: and (?:the )?largest city)? of (?:the )?([A-Z][\w ]+?)[,.]", s0)
    if m and m.group(1).lower().startswith(t.lower()[:4]):
        out.append(("factoid", f"What is the capital of {m.group(2)}?", [t]))
    m = re.search(r"\b(?:is|was) an? (?:\d{4} )?(?:[\w-]+ ){0,4}?(novel|film|play|opera|album|song|painting|poem|symphony|book)\b[^.]{0,60}?\b(?:written |directed |composed |painted |recorded |created )?by (?:the )?(?:[a-z]+ ){0,3}?([A-Z][\w.'-]+(?: [A-Z][\w.'-]+){0,3})", s0)
    if m:
        verb = {"novel": "wrote", "play": "wrote", "book": "wrote", "poem": "wrote", "film": "directed", "opera": "composed",
                "symphony": "composed", "album": "recorded", "song": "recorded", "painting": "painted"}[m.group(1)]
        if verb in ("wrote", "directed", "composed", "painted"):
            out.append(("factoid", f"Who {verb} the {m.group(1)} {t}?", [m.group(2), m.group(2).split()[-1]]))
    for s in ss[:3]:
        m = re.search(r"\b(?:was|were) (?:officially )?(founded|established|formed|built|opened|completed) in (\d{4})\b", s)
        if m and t.split()[0] in s:
            q = {"founded": "founded", "established": "established", "formed": "formed", "built": "built", "opened": "opened", "completed": "completed"}[m.group(1)]
            out.append(("factoid", f"In what year was {t} {q}?", [m.group(2)]))
            break
    m = re.search(r"\bis an? (?:[\w-]+ ){0,3}?(city|town|village|municipality|river|lake|mountain|island|region|province)\b[^.]{0,80}?\bin (?:the )?(?:[\w ,-]+?, )?(" + "|".join(COUNTRIES) + r")\b", s0)
    if m:
        out.append(("factoid", f"In which country is the {m.group(1)} of {t}?" if m.group(1) in ("city", "town") else f"In which country is {t}?", [m.group(2)]))
    for s in ss[:6]:
        m = re.search(r"\b(?:At|As of|In) the (\d{4}) census,? (?:the (?:town|city|village|municipality|population)[\w ]*?)?(?:had )?(?:a )?population (?:was |of )?(\d[\d,]*)", s)
        if m:
            out.append(("factoid", f"What was the population of {t} at the {m.group(1)} census?", [m.group(2).replace(",", "")]))
            break
    m = re.match(r"^(?:An? |The )?([\w -]+?) (?:\([^)]*\) )?(?:is|are) (?:an?|the) ((?:[\w-]+ ){0,3}?[\w-]+) (?:that|which|of|in|used|for|with|who|where|by)\b", s0)
    if m and re.match(r"^(An? )?" + re.escape(t.lower()) + r"\b", s0[:len(t) + 4].lower()) and (s0.startswith(("A ", "An ")) or (len(t.split()) == 1 and (" " + t.lower() + " ") in x[len(t):])) and len(t.split()) <= 3 and not any(c.isdigit() for c in t) and not re.search(r"\(born|\d{4}\s*[–-]", s0[:200]):
        head = m.group(2).split()[-1]
        out.append(("definition", f"What is {'an' if t[0].lower() in 'aeiou' else 'a'} {t.lower()}?", None, [head]))
    return out


def main(n_target, out_path, seed=7):
    W = search.wiki()
    rnd = random.Random(seed)
    res = []
    seen = set()
    tries = 0
    tcount = {}
    while len(res) < n_target and tries < n_target * 60:
        tries += 1
        aid = rnd.randrange(W.na)
        h = W.article(aid, 1)
        if not h:
            continue
        arts = W.title(h[0]["t"])
        size = max((a["end"] - a["first"] for a in arts), default=0)
        if size < 12:
            continue
        for g in gen(h[0]):
            tk = g[1].split()[0] + " " + g[1].split()[1] + ("born" if "born" in g[1] else "")
            if tcount.get(tk, 0) > n_target // 6:
                continue
            tcount[tk] = tcount.get(tk, 0) + 1
            if g[1] in seen:
                continue
            seen.add(g[1])
            r = {"id": f"s{len(res):04d}", "type": g[0], "question": g[1], "answers": [], "key_points": [], "min_key_points": 0,
                 "src_title": h[0]["t"]}
            if g[0] == "factoid":
                r["answers"] = [a for a in g[2] if a]
            elif g[0] == "compute":
                continue  # ages need exact date arithmetic; generated separately if needed
            elif g[0] == "definition":
                r["key_points"] = g[3]
                r["min_key_points"] = 1
            if g[0] == "factoid" and not r["answers"]:
                continue
            res.append(r)
    with open(out_path, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print(len(res), "questions from", tries, "articles tried")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
