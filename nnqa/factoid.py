"""Factoid route: primary search → typed candidates → evidence features → merge.

DeepQA shape in miniature. Each candidate keeps its best supporting sentence so the answer can cite it.
"""
import math, re
from collections import defaultdict
from . import search
from .text import content, words, sentences, stem, soft, STOP, IDF
from .analyze import PERSON_LATS, PLACE_LATS, ORG_LATS, WORK_LATS

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
RE_DATE = re.compile(r"\b(?:(\d{1,2}) (?:" + MONTHS + r"),? (\d{3,4})|(?:" + MONTHS + r") (\d{1,2}),? (\d{3,4})|(?:" + MONTHS + r") (\d{3,4}))\b")
RE_YEAR = re.compile(r"\b(\d{1,4})\s?(BC|BCE|AD|CE)\b|\b(1\d{3}|20[0-2]\d)\b(?!\s*(?:km|m|kg|people|inhabitants|%))")
RE_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:\s?(million|billion|trillion|thousand|hundred))?(?:\s?(%|percent|per cent|[a-zA-Z]+))?")
NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
        "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100}
RE_NUMW = re.compile(r"\b(" + "|".join(NUMW) + r")\b", re.I)
CAP = re.compile(r"(?:[A-Z][\w'’.\-]*[\w])(?:\s+(?:(?:of|the|de|la|le|von|van|der|del|da|du|al|bin|ibn|y|and|&)\s+)*(?:[A-Z][\w'’.\-]*[\w]|[IVX]+\b))*")
BAD_CAP = set("""The A An In On At By For From With This That These Those It Its He She They His Her Their After Before During
While When Where Which Who What Why How However Although Though Also But And Or If As Since Because Some Many Most Other
Such There Here Both Each Every All According Later Early Several During Between Under Over Despite Following Then Today
Although Thus Hence Meanwhile Furthermore Moreover January February March April May June July August September October
November December Monday Tuesday Wednesday Thursday Friday Saturday Sunday I II III""".split())
PLACE_WORDS = set("city country town capital village state province region river lake mountain island located municipality county nation kingdom republic sea ocean continent desert commune district".split())
PERSON_WORDS = set(w for w in PERSON_LATS) | {"born", "died", "was", "statesman", "scholar", "businessman", "saint", "lawyer", "soldier", "journalist", "historian", "theologian"}


def lead_type(lead_text):
    """Classify an article by its lead sentence (DeepQA-style taxonomic evidence from Wikipedia)."""
    s = lead_text[:400]
    first = s.split(". ")[0].lower()
    if re.search(r"\(\s*(born|b\.|c\.\s*)?[^)]*\b\d{3,4}\s*[–-]\s*[^)]*\d{2,4}\s*\)|\(born\b|\(died\b", s[:300], re.I):
        return "PERSON"
    toks = set(words(first))
    if toks & {"city", "country", "town", "capital", "village", "river", "lake", "mountain", "island", "municipality", "county", "province", "state", "region", "sea", "ocean", "continent", "desert", "commune", "district", "peninsula", "archipelago", "volcano"}:
        return "PLACE"
    if toks & {"company", "band", "corporation", "organization", "organisation", "university", "team", "club", "party", "agency", "airline", "newspaper", "school", "college"}:
        return "ORG"
    if toks & {"novel", "film", "song", "album", "play", "opera", "poem", "painting", "book", "series", "symphony", "sculpture"}:
        return "WORK"
    if toks & set(PERSON_LATS):
        return "PERSON"
    return "THING"


class Cand:
    __slots__ = ("key", "text", "occ", "feats", "best", "src", "gz")

    def __init__(self, key, text):
        self.key, self.text = key, text
        self.occ = []          # (hit_index, sentence, prox, win, adj)
        self.feats = {}
        self.best = None       # (score, hit, sentence)
        self.gz = ""


def cand_key(s):
    t = [w for w in words(s) if w not in ("the", "a", "an")]
    return " ".join(t)


def extract(sent, atype):
    """Yield (surface, start, end) candidate spans of the wanted type from one sentence."""
    out = []
    if atype == "DATE":
        for m in RE_DATE.finditer(sent):
            y = m.group(2) or m.group(4) or m.group(5)
            out.append((y, m.start(), m.end(), m.group(0)))
        for m in RE_YEAR.finditer(sent):
            if m.group(3):
                out.append((m.group(3), m.start(), m.end(), m.group(0)))
            else:
                out.append((m.group(1) + " " + m.group(2).replace("BCE", "BC").replace("CE", "AD"), m.start(), m.end(), m.group(0)))
    elif atype == "NUMBER":
        for m in RE_NUM.finditer(sent):
            unit = (m.group(3) or "")
            mult = m.group(2) or ""
            surf = m.group(1) + ((" " + mult) if mult else "")
            out.append((surf, m.start(), m.end(), m.group(0) if unit.lower() not in STOP else surf))
        for m in RE_NUMW.finditer(sent):
            out.append((str(NUMW[m.group(1).lower()]), m.start(), m.end(), m.group(0)))
    else:
        for m in CAP.finditer(sent):
            s = m.group(0)
            base = m.start()
            # split coordinated names: "Montreal and Toronto" -> two spans
            for piece in re.finditer(r"(?:(?! (?:and|&) ).)+", s):
                ptxt = piece.group(0)
                parts = ptxt.split()
                off = base + piece.start()
                while parts and (parts[0] in BAD_CAP or parts[0] in ("and", "&")):
                    off += len(parts[0]) + 1
                    parts = parts[1:]
                while parts and parts[-1].lower() in ("of", "the", "and", "de", "&", "von", "van"):
                    parts = parts[:-1]
                if not parts or len(parts) > 7:
                    continue
                s2 = " ".join(parts)
                m_pos = re.match(r"^(.+?)['’]s\b", s2)
                if m_pos and not re.search(r"\b(Women|Men|Children|People|Boys|Girls|Ladies|Gentlemen|Veterans|Workers)$", m_pos.group(1)):
                    owner = m_pos.group(1)
                    out.append((owner, off, off + len(owner), owner))
                    if s2.endswith(("'s", "’s")):
                        continue
                elif m_pos and s2.endswith(("'s", "’s")):
                    continue
                out.append((s2, off, off + len(s2), s2))
                # suffixes drop titles and demonyms: "Senator Barack Obama" -> "Barack Obama", "Obama"
                if len(parts) >= 2:
                    o2 = off
                    for i in range(1, len(parts)):
                        o2 += len(parts[i - 1]) + 1
                        if parts[i][:1].isupper() and parts[i - 1].lower() not in ("of", "the", "de", "von", "van", "la", "le", "du", "da", "del", "der"):
                            sub = " ".join(parts[i:])
                            out.append((sub, o2, o2 + len(sub), sub))
        if atype == "THING":
            # lowercase noun-ish words and bigrams (filtered later by title existence)
            for m in re.finditer(r"\b([a-z][a-z\-]{2,}(?: [a-z][a-z\-]{2,})?)\b", sent):
                w = m.group(1)
                ws = w.split()
                if ws[0] in STOP or ws[-1] in STOP:
                    continue
                out.append((w, m.start(), m.end(), w))
                if len(ws) == 2:
                    out.append((ws[0], m.start(), m.start() + len(ws[0]), ws[0]))
                    out.append((ws[1], m.end() - len(ws[1]), m.end(), ws[1]))
    return out


def qweights(q, idf):
    terms = [t for t in q.terms if t not in ("name", "call", "called", "known", "year", "first")]
    w = idf(terms) if terms else {}
    return w


def match_frac(qw, toks):
    """idf-weighted fraction of question terms matched (soft) in a token bag."""
    if not qw:
        return 0.0
    tot = sum(qw.values())
    got = 0.0
    ts = set(toks)
    for t, w in qw.items():
        if t in ts:
            got += w
        else:
            best = 0.0
            for x in ts:
                s = soft(t, x)
                if s > best:
                    best = s
            got += w * best * 0.8
    return got / tot


def gather(q, k=40):
    W = search.wiki()
    ents = sorted(q.entities, key=len, reverse=True)
    qs = " ".join(q.terms)
    boost = " ".join(f"{w}^2" for e in ents for w in content(e))
    hits = W.search(qs + " " + boost, k=k)
    subj = []
    for e in ents[:3]:
        arts = W.title(e)
        if arts:
            a = max(arts, key=lambda x: x["end"] - x["first"])
            sub = W.search(qs, k=6, lo=a["first"], hi=a["end"])
            lead = W.article(a["aid"], 1)
            subj.append(a["aid"])
            seen = {h["pid"] for h in hits}
            for h in lead + sub:
                if h["pid"] not in seen:
                    hits.append(h)
                    seen.add(h["pid"])
    # DeepQA's title-oriented source: search opening paragraphs only; the article title is a candidate
    seen = {h["pid"] for h in hits}
    for h in W.search(qs + " " + boost, k=25, leads=True):
        h = dict(h, lead_hit=True)
        if h["pid"] not in seen:
            hits.append(h)
            seen.add(h["pid"])
        else:
            for x in hits:
                if x["pid"] == h["pid"]:
                    x["lead_hit"] = True
    return hits, subj


def title_key(t):
    return cand_key(re.sub(r"\s*\(.*?\)\s*$", "", t))


def candidates(q, hits, subj, idf):
    qw = qweights(q, idf)
    qset = set(q.terms)
    qwords_raw = set(words(q.stem))
    top = max((h["s"] for h in hits), default=1.0) or 1.0
    cands = {}
    atype = q.atype
    for hi, h in enumerate(hits):
        if h["t"].endswith("(disambiguation)") or "may refer to" in h["x"][:300]:
            continue  # a list of same-name things supports nothing
        text = h["x"]
        lines = text.split("\n")
        if len(lines) > 1 and len(lines[0].strip()) < 90 and not lines[0].strip().endswith((".", ":", "?", "!")):
            text = "\n".join(lines[1:])  # drop a section header line ("Characters", "Early life")
        for sent in sentences(text):
            stoks = content(sent)
            if not stoks:
                continue
            prox = match_frac(qw, stoks)
            if prox < 0.15:
                continue
            spans = extract(sent, atype)
            if h.get("lead_hit") and atype not in ("DATE", "NUMBER") and h.get("i") == 0:
                tt = re.sub(r"\s*\(.*?\)\s*$", "", h["t"])
                if tt and tt.lower() in sent.lower() and not any(x[0] == tt for x in spans):
                    i0 = sent.lower().find(tt.lower())
                    spans = spans + [(sent[i0:i0 + len(tt)], i0, i0 + len(tt), sent[i0:i0 + len(tt)])]
            for surf, a, b, disp in spans:
                key = cand_key(surf)
                if not key:
                    continue
                ktoks = content(surf)
                if atype not in ("DATE", "NUMBER"):
                    if not ktoks:
                        continue
                    inq = sum(1 for t in ktoks if t in qset or any(len(t) > 4 and x[:5] == t[:5] for x in qset)) / len(ktoks)
                    if inq >= 1.0:
                        continue
                else:
                    if surf in q.stem:
                        continue
                    inq = 0.0
                left = content(sent[max(0, a - 80):a])[-6:]
                right = content(sent[b:b + 80])[:6]
                win = match_frac(qw, left + right)
                adj = match_frac(qw, left[-3:] + right[:3])
                c = cands.get(key)
                if c is None:
                    c = cands[key] = Cand(key, disp if atype in ("DATE", "NUMBER") else surf)
                c.occ.append((hi, sent, prox, win, adj, inq, h))
                sc = prox + 0.5 * win + 0.02 * h["s"] / top + (0.3 if h["aid"] in subj else 0.0)
                if c.best is None or sc > c.best[0]:
                    c.best = (sc, h, sent)
                if atype == "NUMBER" and len(disp) > len(c.text):
                    c.text = disp
    # merge: short name into a longer name containing it (Curie -> Marie Curie)
    if atype in ("PERSON", "ORG", "PLACE", "WORK", "THING"):
        keys = sorted(cands, key=lambda k: -len(k))
        for k in keys:
            if k not in cands:
                continue
            for k2 in list(cands):
                if k2 != k and len(k2) < len(k) and (" " + k2 + " ") in (" " + k + " ") and len(cands[k2].occ) <= 3 * len(cands[k].occ) + 3:
                    if atype == "PERSON" and not k.endswith(k2):
                        continue
                    cands[k].occ += cands[k2].occ
                    if cands[k2].best and (cands[k].best is None or cands[k2].best[0] > cands[k].best[0]):
                        cands[k].best = cands[k2].best
                    del cands[k2]
    return list(cands.values()), qw


def featurize(q, cl, hits, subj, leads):
    top = max((h["s"] for h in hits), default=1.0) or 1.0
    titles = {cand_key(h["t"]) for h in hits}
    lat = stem(q.lat) if q.lat else ""
    maxocc = max((len(c.occ) for c in cl), default=1)
    for c in cl:
        pids = {o[6]["pid"] for o in c.occ}
        arts = {o[6]["aid"] for o in c.occ}
        f = {}
        f["support"] = math.log1p(len(pids))
        f["arts"] = math.log1p(len(arts))
        f["rel_support"] = len(c.occ) / maxocc
        f["prox"] = max(o[2] for o in c.occ)
        f["win"] = max(o[3] for o in c.occ)
        f["adj"] = max(o[4] for o in c.occ)
        f["proxwin"] = max(o[2] + o[3] for o in c.occ) / 2
        f["good_sents"] = math.log1p(sum(1 for o in c.occ if o[2] >= 0.6))
        f["rank"] = max(1.0 / (1 + o[0]) for o in c.occ)
        f["bm25"] = max(o[6]["s"] for o in c.occ) / top
        f["inq"] = min(o[5] for o in c.occ)
        f["lead"] = 1.0 if any(o[6].get("i", 1) == 0 for o in c.occ) else 0.0
        f["subj"] = 1.0 if any(o[6]["aid"] in subj for o in c.occ) else 0.0
        f["lead_subj"] = 1.0 if any(o[6]["aid"] in subj and o[6].get("i", 1) == 0 for o in c.occ) else 0.0
        f["subj_prox"] = max((o[2] for o in c.occ if o[6]["aid"] in subj), default=0.0)
        f["title"] = 1.0 if c.key in titles else 0.0
        lead_titles = {title_key(o[6]["t"]) for o in c.occ if o[6].get("lead_hit")}
        f["lead_title"] = 1.0 if c.key in lead_titles else 0.0
        f["lead_cov"] = max((o[2] for o in c.occ if o[6].get("lead_hit") and title_key(o[6]["t"]) == c.key), default=0.0)
        lead_occ = [o for o in c.occ if o[6].get("lead_hit") and title_key(o[6]["t"]) == c.key]
        if lead_occ:
            from . import para
            lt = " ".join(sentences(lead_occ[0][6]["x"])[:2])
            f["pp_cov"] = para.coverage([t for t in q.terms if t not in c.key.split()], getattr(q, "_idfw", {}), lt)
            f["sup"] = para.superlative_match(q.stem, lt)
        else:
            f["pp_cov"], f["sup"] = 0.0, 0.0
        f["same_name_page"] = 1.0 if any(re.search(r"\((?:disambiguation|band|album|song|film|TV series|novel|surname|given name)\)", o[6]["t"]) and title_key(o[6]["t"]) == c.key for o in c.occ) else 0.0
        f["ntok"] = min(len(c.key.split()), 5) / 5
        ld = leads.get(c.key)
        f["has_article"] = 1.0 if ld else 0.0
        tmatch = 0.0
        if q.atype in ("DATE", "NUMBER"):
            tmatch = 1.0
            if q.atype == "NUMBER" and re.fullmatch(r"1\d{3}|20[0-2]\d", c.key):
                tmatch = 0.3
        elif ld:
            lt = lead_type(ld["x"])
            if lt == q.atype:
                tmatch = 1.0
            elif q.atype == "THING":
                tmatch = 0.5
            if lat and lat in content(ld["x"][:250]):
                tmatch = max(tmatch, 1.0)
        elif lat:
            # LAT word right next to the candidate ("the river Tigris", "Mali, a country")
            for o in c.occ:
                sl = o[1].lower()
                i = sl.find(c.key.split()[0])
                if i >= 0 and lat[:5] in sl[max(0, i - 30):i + len(c.key) + 30]:
                    tmatch = 0.7
                    break
        gz = c.gz if hasattr(c, "gz") else ""
        generic_lat = (not lat) or lat in ("person", "place", "thing", "name", "one", "people", "man", "woman")
        if gz and q.atype in ("PERSON", "PLACE", "ORG", "WORK"):
            if generic_lat:
                tmatch = max(tmatch, 1.0 if gz == q.atype else 0.0)
            elif gz == q.atype:
                tmatch = max(tmatch, 0.5)
        f["gz_match"] = 1.0 if gz and gz == q.atype else 0.0
        f["gz_clash"] = 1.0 if gz and gz not in (q.atype, "THING", "AMBIG") and q.atype in ("PERSON", "PLACE", "ORG", "WORK") else 0.0
        pc, plc = context_type(c)
        toks = c.text.split()
        f["ctx_person"] = min(1.0, pc / 2) if q.atype == "PERSON" else 0.0
        f["first_name"] = 1.0 if q.atype == "PERSON" and len(toks) >= 2 and toks[0] in first_names() else 0.0
        f["ctx_place"] = min(1.0, plc / 2) if q.atype == "PLACE" else 0.0
        f["demonym"] = 1.0 if (len(toks) == 1 and toks[0] in DEMONYMS) or (toks and toks[0] in DEMONYMS and q.atype == "PERSON" and len(toks) <= 2) else 0.0
        f["type"] = tmatch
        f["has_lat"] = 1.0 if lat and any(t[:5] == lat[:5] for t in c.key.split()) else 0.0
        f["unit_q"] = 0.0
        if q.atype == "NUMBER":
            qs = set(q.terms)
            for o in c.occ:
                sl = o[1]
                i = sl.find(c.text.split()[0]) if c.text.split() else -1
                after = content(sl[i:i + len(c.text) + 30])[1:3] if i >= 0 else []
                if any(a in qs or (lat and a[:5] == lat[:5]) for a in after):
                    f["unit_q"] = 1.0
                    break
        f["lat_near"] = 0.0
        if lat:
            for o in c.occ:
                sl = o[1].lower()
                i = sl.find(c.key.split()[0])
                if i >= 0 and lat[:5] in sl[max(0, i - 40):i + len(c.key) + 40]:
                    f["lat_near"] = 1.0
                    break
        c.feats = f
    return cl


TYPE_CODE = {"1": "PERSON", "2": "PLACE", "3": "ORG", "4": "WORK", "5": "THING", "6": "AMBIG"}
_FIRST = None


def first_names():
    global _FIRST
    if _FIRST is None:
        _FIRST = set()
        try:
            for l in open(search.WIKI_DIR + "/first_names.txt", encoding="utf8"):
                n, c = l.rstrip("\n").split("\t")
                if int(c) >= 8 and n[:1].isupper():
                    _FIRST.add(n)
        except FileNotFoundError:
            pass
    return _FIRST


def lookup_types(surfaces):
    """Gazetteer type of each surface (Wikipedia article lead class), '' if unknown."""
    W = search.wiki()
    out = []
    for i in range(0, len(surfaces), 300):
        chunk = surfaces[i:i + 300]
        r = W._ask("Y\t" + "|".join(s.replace("|", " ").replace("\t", " ") for s in chunk))
        t = r.get("types", "")
        out += [TYPE_CODE.get(c, "") for c in t]
    return out


PERSON_CTX = re.compile(r"^\s*\((?:born|née|c\.|\d{1,2} \w+ )?\s*\d{3,4}|^\s*\((?:born|née)\b")
TITLE_BEFORE = re.compile(r"\b(Mr|Mrs|Ms|Dr|Sir|Dame|King|Queen|Emperor|Empress|President|Prince|Princess|Saint|St|Pope|General|Admiral|Lord|Lady|Professor|Senator|Governor|Chancellor|Tsar|Sultan|Pharaoh)\.?\s*$")


def context_type(c):
    """Type evidence from the text around the candidate's occurrences."""
    person = place = 0
    for o in c.occ:
        sent = o[1]
        i = sent.find(c.text)
        if i < 0:
            continue
        after = sent[i + len(c.text):i + len(c.text) + 40]
        before = sent[max(0, i - 25):i]
        if PERSON_CTX.search(after) or TITLE_BEFORE.search(before) or re.match(r"^\s*(?:was|is) (?:an? )?(?:[A-Z]\w+ )?(?:" + "|".join(PERSON_LATS) + r")\b", after):
            person += 1
        if re.search(r"\b(?:in|at|near|to|from|capital of|city of|town of)\s*$", before) or re.match(r"^,\s*(?:the capital|a (?:city|town|country|village))", after):
            place += 1
    return person, place


def lookup_leads(keys_surface):
    """Batch lead lookup for candidate surfaces; returns key -> lead dict."""
    W = search.wiki()
    out = {}
    items = list(keys_surface.items())
    for i in range(0, len(items), 200):
        chunk = items[i:i + 200]
        r = W._ask("L\t" + "|".join(s.replace("|", " ").replace("\t", " ") for _, s in chunk))
        for (k, surf), ld in zip(chunk, r["leads"]):
            # the title key ignores punctuation and case ("Paris" would match ".paris", the domain):
            # only accept a lead whose title is the candidate itself
            if ld and re.sub(r"\s*\(.*\)$", "", ld["t"]).lower().strip() == surf.lower().strip():
                out[k] = ld
    return out


DEMONYMS = set("""American British English French German Italian Spanish Portuguese Russian Chinese Japanese Korean Indian
Greek Roman Latin Arab Arabic Persian Turkish Egyptian Dutch Swedish Norwegian Danish Finnish Polish Czech Hungarian
Austrian Swiss Belgian Irish Scottish Welsh Canadian Mexican Brazilian Argentine Australian African European Asian
Jewish Christian Muslim Catholic Protestant Islamic Hindu Buddhist Soviet Byzantine Ottoman Mongol Viking Norse Celtic
Germanic Slavic Ancient Medieval Modern Western Eastern Northern Southern Central Old New Great Royal Imperial National
International Early Late List Lists Characters Articles Compositions Cultural Province District County Cities Empire
Military Physics Chemistry Medicine History Music Art Science Works Books Films Career Biography Legacy""".split())


def evidence(q, cl, qw, n=6):
    """Supporting-evidence search (DeepQA): re-query with each top candidate as a required term and
    measure how well the best sentence containing it aligns with the question."""
    W = search.wiki()
    qs = " ".join(q.terms) + " " + " ".join(f"{w}^2" for e in q.entities for w in content(e))
    for c in cl[:n]:
        ct = content(c.key if q.atype in ("DATE", "NUMBER") else c.text)
        f = c.feats
        f["ev_done"] = 1.0
        f["ev_prox"] = f["ev_adj"] = f["ev_n"] = 0.0
        if not ct:
            continue
        hits = W.search(qs, k=8, must=" ".join(ct[:3]))
        good = 0
        for h in hits:
            for sent in sentences(h["x"]):
                stoks = content(sent)
                if not all(t in stoks for t in ct[:3]):
                    continue
                p = match_frac(qw, stoks)
                if p > f["ev_prox"]:
                    f["ev_prox"] = p
                    i = sent.find(c.text.split()[0]) if c.text.split() else -1
                    if i >= 0:
                        left = content(sent[max(0, i - 80):i])[-5:]
                        right = content(sent[i + len(c.text):i + len(c.text) + 80])[:5]
                        f["ev_adj"] = max(f["ev_adj"], match_frac(qw, left + right))
                if p >= 0.8:
                    good += 1
        f["ev_n"] = math.log1p(good)
    for c in cl[n:]:
        c.feats.update({"ev_done": 0.0, "ev_prox": 0.0, "ev_adj": 0.0, "ev_n": 0.0})
