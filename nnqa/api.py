"""answer(question) -> {answer, citations, confidence, refused, route, support}

Every answer is grounded: it quotes a retrieved passage (cited by source, title and passage id) or shows a
computation whose inputs are cited facts. Otherwise it refuses.
"""
import ast, math, operator, re, sys, json
from . import search, rank
from .analyze import classify, Question
from .text import content, words, sentences, stem, soft, IDF, STOP
from . import factoid as F

_idf = {}


def idf(src="wiki"):
    if src not in _idf:
        _idf[src] = IDF(search.wiki() if src == "wiki" else search.docs())
    return _idf[src]


def cite(h):
    src = "Wikipedia" if h.get("src", "wiki") == "wiki" else "local docs"
    return f"{src}: {h['t']} (passage {h['pid']})"


def refuse(route, why, conf=0.0, extra=None):
    r = {"answer": "", "refused": True, "confidence": conf, "citations": [], "route": route, "why": why}
    if extra:
        r.update(extra)
    return r


def ok(route, text, conf, hits, quote=None):
    cits = []
    for h in hits:
        c = cite(h)
        if c not in cits:
            cits.append(c)
    ans = text
    if quote:
        ans += f' — Source: "{quote.strip()}" ({cits[0]})'
    return {"answer": ans, "refused": False, "confidence": round(conf, 4), "citations": cits, "route": route}


def clean_passage(x):
    # drop a leading section-header line
    lines = x.split("\n")
    if len(lines) > 1 and len(lines[0].strip()) < 90 and not lines[0].strip().endswith((".", ":", "?", "!")):
        lines = lines[1:]
    return "\n".join(lines).strip()


# ------------------------------------------------------------------ factoid
def factoid_core(q):
    """Candidates with features (unscored), or (None, reason)."""
    hits, subj = F.gather(q)
    if not hits:
        return None, "no passages"
    cl, qw = F.candidates(q, hits, subj, idf())
    if not cl:
        return None, "no candidates of the wanted type"
    cl.sort(key=lambda c: -(max(o[2] + o[3] for o in c.occ) + 0.1 * len(c.occ)))
    cl = cl[:80]
    leads = {}
    if q.atype not in ("DATE", "NUMBER"):
        leads = F.lookup_leads({c.key: c.text for c in cl})
        if q.atype == "THING":
            cl = [c for c in cl if c.key in leads or c.text[:1].isupper()]
    if not cl:
        return None, "no typed candidates"
    if q.atype in ("PERSON", "PLACE", "ORG", "WORK", "THING"):
        for c, t in zip(cl, F.lookup_types([c.text for c in cl])):
            c.gz = t
    F.featurize(q, cl, hits, subj, leads)
    return cl, ""


def factoid(q, want_cands=False):
    cl, why = factoid_core(q)
    if cl is None:
        return refuse("factoid", why)
    rank.score_cands(cl, "factoid", q.atype)
    conf = rank.confidence(cl)
    top = cl[0]
    h, sent = top.best[1], top.best[2]
    res = ok("factoid", top.text, conf, [h], quote=sent)
    if want_cands:
        res["_cands"] = cl
        res["_conf"] = conf
    if conf < rank.threshold("factoid", 0.5):
        r = refuse("factoid", "low confidence", conf, {"best_guess": top.text})
        if want_cands:
            r["_cands"] = cl
            r["_conf"] = conf
            r["_res"] = res
        return r
    return res


# ------------------------------------------------------------------ definition
def find_article(name):
    W = search.wiki()
    name = name.strip(" ?.\"'")
    variants = [name]
    if name.lower().endswith("s") and len(name) > 4:
        variants.append(name[:-1])
    if name.lower().endswith("ies"):
        variants.append(name[:-3] + "y")
    if name.lower().startswith("the "):
        variants.append(name[4:])
    for v in variants:
        arts = W.title(v)
        if arts:
            return max(arts, key=lambda a: a["end"] - a["first"])
    return None


def lead_sentences(aid, n=2):
    W = search.wiki()
    lead = W.article(aid, 1)
    if not lead:
        return None, []
    txt = clean_passage(lead[0]["x"])
    ss = sentences(txt)
    return lead[0], ss[:n]


def definition(q):
    subj = q.subject
    if not subj:
        return refuse("definition", "no subject")
    art = find_article(subj)
    W = search.wiki()
    h, ss = (None, [])
    if art:
        h, ss = lead_sentences(art["aid"], 2)
    if not ss:
        # fall back: a lead passage whose first sentence starts with the subject
        key = F.cand_key(subj)
        for hh in W.search(" ".join(f"{w}^2" for w in content(subj)), k=15):
            if hh.get("i") == 0 and (F.cand_key(hh["t"]).startswith(key) or F.cand_key(clean_passage(hh["x"])[:len(subj) + 20]).startswith(key)):
                h, ss = hh, sentences(clean_passage(hh["x"]))[:2]
                break
    if not ss:
        return refuse("definition", "no article for subject")
    first = ss[0]
    if re.search(r"\bmay (also )?refer to\b|\bcan refer to\b|\bmay mean\b", first):
        return refuse("definition", "ambiguous subject (disambiguation page)")
    st = set(content(subj))
    ft = set(content(first)) | set(content(h["t"]))
    cover = len(st & ft) / max(1, len(st))
    copula = bool(re.search(r"\b(is|are|was|were|refers to|means|describes|denotes)\b", first))
    conf = 0.5 + 0.3 * cover + 0.15 * copula
    if art and F.cand_key(art["t"]) == F.cand_key(subj):
        conf += 0.05
    if conf < rank.threshold("definition", 0.75):
        return refuse("definition", "weak match", conf)
    text = " ".join(ss)
    return ok("definition", text, min(conf, 0.99), [h], quote=None) | {"answer": text + f" [{cite(h)}]"}


# ------------------------------------------------------------------ explanation
WHY_CUES = re.compile(r"\b(because|due to|caused by|causes|cause|result(s|ed)? (in|from)|as a result|reason|since|therefore|thus|leads? to|led to|so that|responsible for|owing to|explain)", re.I)
HOW_CUES = re.compile(r"\b(by|through|works|work by|process|uses?|using|allows?|enables?|when|which|then|converts?|produces?|mechanism)\b", re.I)


def explanation(q, src="wiki"):
    S = search.wiki() if src == "wiki" else search.docs()
    if S is None:
        return refuse("explanation", "no docs index")
    terms = [t for t in q.terms if t not in ("work", "explain", "describe", "happen", "reason")]
    if not terms:
        return refuse("explanation", "no content terms")
    ents = sorted(q.entities, key=len, reverse=True)
    boost = " ".join(f"{w}^2" for e in ents for w in content(e))
    hits = S.search(" ".join(terms) + " " + boost, k=30)
    # subject article: the noun phrase the question is about
    subj_aid = None
    if src == "wiki":
        cand_subj = ents[:1] or [" ".join(terms[:2]), terms[0]]
        for s in cand_subj:
            art = find_article(s)
            if art:
                subj_aid = art["aid"]
                seen = {h["pid"] for h in hits}
                for h in S.search(" ".join(terms), k=8, lo=art["first"], hi=art["end"]):
                    if h["pid"] not in seen:
                        hits.append(h)
                break
    if not hits:
        return refuse("explanation", "no passages")
    qw = idf(src)(terms)
    why = q.wh == "why" or q.text.lower().startswith(("what causes", "what caused", "what is the reason", "what are the reasons", "what are the causes"))
    top = max(h["s"] for h in hits) or 1.0
    scored = []
    for hi, h in enumerate(hits):
        for si, s in enumerate(sentences(clean_passage(h["x"]))):
            toks = content(s)
            if len(toks) < 4:
                continue
            m = F.match_frac(qw, toks)
            cue = 1.0 if (WHY_CUES.search(s) if why else HOW_CUES.search(s)) else 0.0
            sc = m + 0.15 * cue + 0.1 * h["s"] / top + (0.1 if h["aid"] == subj_aid else 0.0) - 0.002 * max(0, len(toks) - 40)
            scored.append((sc, m, cue, hi, si, s, h))
    if not scored:
        return refuse("explanation", "no sentences")
    scored.sort(key=lambda x: -x[0])
    best = scored[0]
    chosen = [best]
    for cand in scored[1:40]:
        if len(chosen) >= 3:
            break
        if cand[1] < 0.35 or cand[0] < best[0] - 0.35:
            continue
        a = set(content(cand[5]))
        if any(len(a & set(content(c[5]))) / max(1, len(a)) > 0.5 for c in chosen):
            continue
        chosen.append(cand)
    # keep document order within the same passage
    chosen.sort(key=lambda c: (c[3], c[4]))
    conf = 0.25 + 0.6 * best[1] + 0.1 * best[2] + 0.05 * (len(chosen) - 1)
    ent_ok = all(any(soft(t, x) >= 0.6 for c in chosen for x in content(c[5])) for e in ents[:1] for t in content(e)) if ents else True
    if not ent_ok:
        conf -= 0.3
    conf = max(0.0, min(conf, 0.95))
    if conf < rank.threshold("explanation", 0.6):
        return refuse("explanation", "weak support", conf)
    text = " ".join(c[5] for c in chosen)
    hs = [c[6] for c in chosen]
    r = ok("explanation", text, conf, hs)
    r["answer"] = text + " [" + "; ".join(r["citations"]) + "]"
    return r


# ------------------------------------------------------------------ how-to (local docs first)
def howto(q):
    D = search.docs()
    ql = q.stem.lower()
    cmd = None
    if D is not None:
        ws = re.findall(r"[a-z][a-z0-9_.+-]*", ql)
        found = []
        for i, w in enumerate(ws):
            if w in STOP or w in ("how", "do", "can", "list", "make", "file", "files", "using", "use", "command", "with", "i", "to", "all", "ones", "lines", "line", "search", "show", "find", "copy", "print", "change"):
                continue
            for sec in ("1", "8"):
                arts = D.title(f"{w}({sec})")
                if arts:
                    prev = ws[i - 1] if i else ""
                    found.append((2 if prev in ("with", "using", "use", "the", "in", "command") else 1, i, arts[0]))
                    break
        if found:
            cmd = max(found, key=lambda x: (x[0], x[1]))[2]
    if D is not None:
        terms = [t for t in q.terms if t not in ("command", "option", "flag", "way", "best", "linux", "shell", "terminal", "use", "using")]
        if cmd:
            terms = [t for t in terms if t != stem(cmd["t"].split("(")[0].lower())]
        qw = idf("docs")(terms) if terms else {}
        hits = D.search(" ".join(terms), k=12, lo=cmd["first"], hi=cmd["end"]) if cmd else D.search(" ".join(terms), k=12)
        best = None
        for h in hits:
            lines = [l for l in h["x"].split("\n")]
            for i, l in enumerate(lines):
                s = l.strip()
                if not s:
                    continue
                if s.startswith("-"):
                    desc = s
                    j = i + 1
                    while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith("-") and j < i + 4:
                        desc += " " + lines[j].strip()
                        j += 1
                    m = F.match_frac(qw, content(desc))
                    sc = m + 0.2
                else:
                    desc = s
                    m = F.match_frac(qw, content(desc))
                    sc = m
                if best is None or sc > best[0]:
                    best = (sc, m, desc, h)
        if best and best[1] >= 0.5 and (cmd or best[1] >= 0.7):
            name = best[3]["t"]
            conf = min(0.95, 0.35 + 0.55 * best[1] + 0.1) if cmd else min(0.7, 0.2 + 0.5 * best[1])
            if conf >= rank.threshold("howto", 0.6):
                flat = re.sub(r"\s+", " ", best[2])
                text = f"{name.split('(')[0]}: {flat}"
                r = ok("howto", text, conf, [best[3]])
                r["answer"] = text + f" [{r['citations'][0]}]"
                return r
    r = explanation(q)
    r["route"] = "howto-wiki"
    return r


# ------------------------------------------------------------------ yes / no
def _same(a, b):
    ka, kb = F.cand_key(a), F.cand_key(b)
    if not ka or not kb:
        return False
    return ka == kb or (" " + kb + " ") in (" " + ka + " ") or (" " + ka + " ") in (" " + kb + " ")


def yesno(q):
    s = q.stem.strip().rstrip("?")
    sl = s.lower()
    # 1) "Is X the Y of Z" / "Was X the first ..." -> slot question
    m = re.match(r"^(is|was|are|were)\s+(.+?)\s+(the\s+.+)$", s, re.I)
    m2 = re.match(r"^(did|does|do)\s+(.+?)\s+(write|paint|compose|discover|invent|direct|found|create|design|build|develop|sing|record|publish|win|lead|command|establish|rule)\s+(.+)$", s, re.I)
    m3 = re.match(r"^(is|was|are|were)\s+(.+?)\s+(born|located|founded|built|situated|based|headquartered|buried)\s+in\s+(.+)$", s, re.I)
    m4 = re.match(r"^(is|are|was|were)\s+(?:the\s+)?(.+?)\s+in\s+(.+)$", s, re.I)
    m5 = re.match(r"^(is|are|was|were)\s+(?:an?\s+|the\s+)?(.+?)\s+(?:an?|one of the)\s+(.+)$", s, re.I)
    if m2:
        x, verb, y = m2.group(2), m2.group(3), m2.group(4)
        past = {"write": "wrote", "paint": "painted", "compose": "composed", "discover": "discovered", "invent": "invented",
                "direct": "directed", "found": "founded", "create": "created", "design": "designed", "build": "built",
                "develop": "developed", "sing": "sang", "record": "recorded", "publish": "published", "win": "won",
                "lead": "led", "command": "commanded", "establish": "established", "rule": "ruled"}[verb.lower()]
        sub = classify(f"Who {past} {y}?")
        r = factoid(sub, want_cands=True)
        return _yn_compare(r, x, "yesno-slot")
    if m3:
        x, rel, y = m3.group(2), m3.group(3), m3.group(4)
        sub = classify(f"Where {m3.group(1).lower()} {x} {rel}?")
        r = factoid(sub, want_cands=True)
        res = _yn_compare(r, y, "yesno-slot", place=True)
        return res
    if m:
        x, rest = m.group(2), m.group(3)
        if not re.match(r"the (same|only)\b", rest, re.I):
            sub = classify(f"What {m.group(1).lower()} {rest}?")
            if sub.atype == "THING" and (x[:1].isupper()):
                pass
            r = factoid(sub, want_cands=True)
            res = _yn_compare(r, x, "yesno-slot")
            if not res["refused"]:
                return res
    if m4 and not m5:
        x, y = m4.group(2), m4.group(3)
        art = find_article(x)
        if art:
            h, ss = lead_sentences(art["aid"], 3)
            lead = " ".join(ss)
            if y and any(_same(y, c) for c in [y]) and F.cand_key(y) in F.cand_key(lead):
                return ok("yesno", f"Yes. {ss[0]}", 0.85, [h]) | {"answer": f"Yes. {' '.join(ss[:2])} [{cite(h)}]"}
    if m5:
        x, y = m5.group(2), m5.group(3)
        art = find_article(x)
        if art:
            h, ss = lead_sentences(art["aid"], 2)
            if ss:
                yt = content(y)
                first = content(ss[0])
                if yt and all(any(soft(t, f) >= 0.8 for f in first) for t in yt):
                    return {"answer": f"Yes. {ss[0]} [{cite(h)}]", "refused": False, "confidence": 0.85,
                            "citations": [cite(h)], "route": "yesno-class"}
    # statement support: a sentence that contains every content word of the statement
    terms = q.terms
    qw = idf()(terms)
    hits = search.wiki().search(" ".join(terms) + " " + " ".join(f"{w}^2" for e in q.entities for w in content(e)), k=20)
    best = None
    for h in hits:
        for snt in sentences(clean_passage(h["x"])):
            mf = F.match_frac(qw, content(snt))
            if re.search(r"\b(not|never|no longer|neither|nor)\b", snt):
                mf -= 0.3
            if best is None or mf > best[0]:
                best = (mf, snt, h)
    if best and best[0] >= 0.95:
        return {"answer": f'Yes. Source: "{best[1]}" [{cite(best[2])}]', "refused": False, "confidence": 0.7 + 0.2 * (best[0] - 0.95) / 0.05,
                "citations": [cite(best[2])], "route": "yesno-support"}
    return refuse("yesno", "no decisive evidence", best[0] if best else 0.0)


def _yn_compare(r, x, route, place=False):
    cl = r.get("_cands")
    conf = r.get("_conf", 0.0)
    if not cl:
        return refuse(route, "slot question unanswered")
    top = cl[0]
    h, sent = top.best[1], top.best[2]
    if _same(top.text, x) or (place and F.cand_key(x) in F.cand_key(sent) and top.feats.get("prox", 0) > 0.5):
        c = max(conf, 0.6) if top.feats["score"] > 0.3 else conf
        if c < rank.threshold("yesno", 0.55):
            return refuse(route, "weak yes", c)
        return {"answer": f'Yes. Source: "{sent}" [{cite(h)}]', "refused": False, "confidence": c, "citations": [cite(h)], "route": route}
    # does x appear among the strong candidates at all?
    xs = [c for c in cl[:5] if _same(c.text, x)]
    if place:
        # place containment: the answer place's lead mentions x ("Ulm ... in Germany")
        art = find_article(top.text)
        if art:
            hh, ss = lead_sentences(art["aid"], 2)
            if ss and F.cand_key(x) in F.cand_key(" ".join(ss)):
                c = conf * 0.9
                if c >= rank.threshold("yesno", 0.55):
                    return {"answer": f'Yes. {top.text}: "{sent}" [{cite(h)}]; "{ss[0]}" [{cite(hh)}]', "refused": False,
                            "confidence": c, "citations": [cite(h), cite(hh)], "route": route}
        if F.cand_key(x) in F.cand_key(sent):
            return refuse(route, "ambiguous place", conf)
    if not xs and conf >= rank.threshold("yesno_no", 0.75):
        return {"answer": f'No. The evidence points to {top.text}: "{sent}" [{cite(h)}]', "refused": False,
                "confidence": conf * 0.9, "citations": [cite(h)], "route": route}
    return refuse(route, "slot answer not decisive", conf)


# ------------------------------------------------------------------ compute
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.FloorDiv: operator.floordiv}


def safe_eval(expr):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 1000:
                raise ValueError("too big")
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sqrt" and len(n.args) == 1:
            return math.sqrt(ev(n.args[0]))
        raise ValueError("unsupported")
    return ev(ast.parse(expr, mode="eval"))


def arithmetic(text):
    t = text.lower().strip().rstrip("?").strip()
    t = re.sub(r"^(what is|what's|how much is|calculate|compute|evaluate|what are|what was)\s+", "", t)
    t = t.replace(",", "")
    rep = [(r"\bsquare root of\s+([\d.]+)", r"sqrt(\1)"), (r"\bto the power of\b", "**"), (r"\bsquared\b", "**2"), (r"\bcubed\b", "**3"),
           (r"\bmultiplied by\b", "*"), (r"\btimes\b", "*"), (r"\bdivided by\b", "/"), (r"\bplus\b", "+"), (r"\bminus\b", "-"),
           (r"\bover\b", "/"), (r"(?<=\d)\s*[x×]\s*(?=\d)", "*"), (r"÷", "/"), (r"\^", "**"), (r"\bmod(ulo)?\b", "%"),
           (r"(\d+(?:\.\d+)?)\s*(?:%|percent) of\s+(\d+(?:\.\d+)?)", r"(\1/100*\2)")]
    for a, b in rep:
        t = re.sub(a, b, t)
    if not re.fullmatch(r"[\d\s+\-*/().%sqrt]+", t) or not re.search(r"\d", t):
        return None
    try:
        v = safe_eval(t)
    except Exception:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, float):
        v = round(v, 10)
    return v, t


MONTHN = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}
DATE_FULL = r"(?:(\d{1,2}) (%s),? (\d{3,4})|(%s) (\d{1,2}),? (\d{3,4})|(?:(%s) )?(\d{3,4}))" % (("|".join(m.capitalize() for m in MONTHN),) * 3)


def _pdate(m, base):
    g = m.groups()[base:base + 8]
    if g[0]:
        return (int(g[2]), MONTHN[g[1].lower()], int(g[0]))
    if g[3]:
        return (int(g[5]), MONTHN[g[3].lower()], int(g[4]))
    if g[7]:
        return (int(g[7]), MONTHN[g[6].lower()] if g[6] else None, None)
    return None


def life_dates(name):
    """(birth, death, hit, sentence) from the subject article's lead: '(12 March 1879 – 18 April 1955)'."""
    art = find_article(name)
    if not art:
        return None
    h, ss = lead_sentences(art["aid"], 1)
    if not ss:
        return None
    first = ss[0][:500]
    m = re.search(r"\(([^()]*?)\)", first)
    seg = m.group(1) if m else ""
    # tolerate nested info like "(born Ulm; 14 March 1879 – 18 April 1955)"
    born = died = None
    rb = re.search(r"\bborn\b[^;)]*?" + DATE_FULL, seg)
    rng = re.search(DATE_FULL + r"\s*[–-]\s*" + DATE_FULL, seg)
    if rng:
        born, died = _pdate(rng, 0), _pdate(rng, 8)
    elif rb:
        born = _pdate(rb, 0)
    if not born:
        return None
    if born and seg and re.search(r"\b(BC|BCE)\b", seg):
        return None
    return born, died, h, ss[0]


EVENT_WORDS = {"born": "born", "birth": "born", "died": "died", "death": "died", "founded": "founded", "established": "founded",
               "built": "built", "constructed": "built", "completed": "built", "opened": "opened", "released": "released",
               "published": "published", "began": "began", "start": "began", "started": "began", "ended": "ended", "end": "ended",
               "signed": "signed", "signing": "signed", "founding": "founded", "written": "written", "discovered": "discovered", "invented": "invented", "formed": "founded"}


def event_year(name, ev):
    """Year of an event for an entity, with the citing sentence."""
    if ev in ("born", "died"):
        ld = life_dates(name)
        if ld:
            d = ld[0] if ev == "born" else ld[1]
            if d:
                return d, 0.9, ld[2], ld[3]
    art = find_article(name)
    W = search.wiki()
    pats = {"founded": r"found|establish|charter|incorporat|form|creat", "built": r"built|construct|complet|erect",
            "opened": r"open|inaugurat", "released": r"releas", "published": r"publish", "began": r"began|start|broke out|outbreak|commenc|began",
            "ended": r"end|conclu", "signed": r"sign|adopt|ratif", "written": r"writ|wrote|compos", "discovered": r"discover",
            "invented": r"invent", "born": r"born", "died": r"died|death"}[ev]
    hits = []
    if art:
        hits = W.article(art["aid"], 2) + W.search(f"{ev} year", k=5, lo=art["first"], hi=art["end"])
    else:
        hits = W.search(name + " " + ev, k=10)
    nk = F.cand_key(name)
    for h in hits:
        for s in sentences(clean_passage(h["x"])):
            if not re.search(r"\b(" + pats + r")\w*", s, re.I):
                continue
            if not art and nk not in F.cand_key(s):
                continue
            m = re.search(r"\b(?:" + pats + r")\w*\b[^.;]{0,60}?\b(?:in|on|of)?\s*" + DATE_FULL, s, re.I)
            if m:
                d = _pdate(m, 0)
                if d and 500 <= d[0] <= 2030:
                    return d, (0.8 if art else 0.6), h, s
    return None


def _years_between(a, b):
    """Whole years from date a to date b (tuples year, month, day)."""
    y = b[0] - a[0]
    if a[1] and b[1]:
        if (b[1], b[2] or 0) < (a[1], a[2] or 0):
            y -= 1
    return y


def compute(q):
    t = q.stem
    r = arithmetic(t)
    if r:
        v, expr = r
        return {"answer": f"{v} (computed: {expr.strip()} = {v})", "refused": False, "confidence": 0.99,
                "citations": ["computation"], "route": "arithmetic"}
    tl = t.lower()
    ents = [e for e in q.entities if e.lower() not in ("who", "which", "was", "did")]
    # pick the event
    ev = None
    for w in re.findall(r"[a-z]+", tl):
        if w in EVENT_WORDS:
            ev = EVENT_WORDS[w]
            break
    if re.search(r"\b(older|younger)\b", tl) and not ev:
        ev = "born"
    if re.search(r"\bhow old was\b", tl):
        if ents:
            ld = life_dates(ents[0])
            if ld and ld[1] and re.search(r"\b(die|died|death)\b", tl):
                age = _years_between(ld[0], ld[1])
                exact = bool(ld[0][1] and ld[1][1])
                conf = 0.85 if exact else 0.6
                return {"answer": f"{age} (born {_fmt(ld[0])}, died {_fmt(ld[1])}; {ld[1][0]} − {ld[0][0]}{'' if exact else ', ±1'}). Source: \"{ld[3]}\" [{cite(ld[2])}]",
                        "refused": False, "confidence": conf, "citations": [cite(ld[2])], "route": "compute-age"}
        return refuse("compute", "age question not parsed")
    # split two entities: "X or Y", "X and Y", "between X and Y", "Was X ... before Y"
    pair = None
    m = re.search(r"(?:,|:)\s*(.+?)\s+or\s+(.+?)\??$", t)
    if m:
        pair = (m.group(1), m.group(2))
    if not pair:
        m = re.search(r"\bbetween (?:the )?(.+?) and (?:the )?(.+?)(?:\?|$| born| founded| died)", t, re.I)
        if m:
            pair = (m.group(1), m.group(2))
    if not pair:
        m = re.search(r"\bwere (.+?) and (.+?) (born|founded|built|established|released|published|died)", t, re.I)
        if m:
            pair = (m.group(1), m.group(2))
            ev = EVENT_WORDS[m.group(3).lower()]
    if not pair:
        m = re.match(r"^(?:was|were|did)\s+(?:the\s+)?(.+?)\s+(born|founded|built|established|released|published|die|died|start|begin|end|signed|written|formed)\s+(before|after|earlier than|later than)\s+(?:the\s+)?(.+?)\??$", t, re.I)
        if m:
            pair = (m.group(1), m.group(4))
            ev = EVENT_WORDS.get(m.group(2).lower().replace("die", "died").replace("begin", "began"), "founded")
    if not pair and len(ents) >= 2:
        pair = (ents[0], ents[1])
    if not pair:
        return refuse("compute", "could not find two things to compare")
    a, b = [re.sub(r"^(?:the start of|the beginning of|the end of|the )\s*", "", p.strip(" ?.,"), flags=re.I) for p in pair]
    a_ev = b_ev = ev
    m_st = re.findall(r"\b(start|beginning|end)\b of", tl)
    if not ev and m_st:
        a_ev = b_ev = "began" if m_st[0] in ("start", "beginning") else "ended"
    if not a_ev:
        a_ev = b_ev = "born" if (life_dates(a) and life_dates(b)) else "founded"
    ya = event_year(a, a_ev)
    yb = event_year(b, b_ev)
    if not ya or not yb:
        return refuse("compute", "missing a fact", 0.0)
    conf = min(ya[1], yb[1])
    da, db = ya[0], yb[0]
    facts = f'{a}: {a_ev} {_fmt(da)} ("{ya[3][:200]}" [{cite(ya[2])}]); {b}: {b_ev} {_fmt(db)} ("{yb[3][:200]}" [{cite(yb[2])}])'
    cits = [cite(ya[2]), cite(yb[2])]
    if re.search(r"how many (years|decades)|how much (older|younger)|difference", tl):
        if re.search(r"how much (older|younger)", tl):
            diff = abs(_years_between(min(da, db), max(da, db)))
        else:
            diff = abs(db[0] - da[0])
        return {"answer": f"{diff} years. {facts}", "refused": False, "confidence": conf, "citations": cits, "route": "compute-diff"}
    first = a if da < db else b
    if da == db:
        return {"answer": f"Same date. {facts}", "refused": False, "confidence": conf * 0.8, "citations": cits, "route": "compute-order"}
    if re.match(r"^(was|were|did)\b", tl):
        before = bool(re.search(r"\b(before|earlier)\b", tl))
        yes = (da < db) if before else (da > db)
        return {"answer": f"{'Yes' if yes else 'No'}. {facts}", "refused": False, "confidence": conf, "citations": cits, "route": "compute-order"}
    later = bool(re.search(r"\b(later|last|second|younger|most recent)\b", tl))
    pick = (b if da < db else a) if later else first
    return {"answer": f"{pick}. {facts}", "refused": False, "confidence": conf, "citations": cits, "route": "compute-order"}


def _fmt(d):
    y, m, dd = d
    mn = [k for k, v in MONTHN.items() if v == m]
    return f"{dd + ' ' if False else ''}{(str(dd) + ' ') if dd else ''}{(mn[0].capitalize() + ' ') if mn else ''}{y}"


# ------------------------------------------------------------------ multiple choice
CHOICE_FEATS = ["ab", "b", "bm1", "bm3", "verb", "orare", "inq", "a"]


def choice_feats(q, opts):
    """Evidence features for each option (DeepQA-style: search with the option added, score the passages)."""
    W = search.wiki()
    qterms = q.terms
    qw = idf()(qterms) if qterms else {}
    rows = []
    for lab, otext in opts:
        ot = content(otext)
        f = {k: 0.0 for k in CHOICE_FEATS}
        best = (0.0, None, "")
        if ot:
            ow = idf()(ot)
            hits = W.search(" ".join(qterms) + " " + " ".join(f"{w}^1.5" for w in ot), k=10)
            f["bm1"] = hits[0]["s"] if hits else 0.0
            f["bm3"] = sum(h["s"] for h in hits[:3]) / 3 if hits else 0.0
            f["orare"] = sum(ow.values()) / len(ow)
            qs = set(qterms)
            f["inq"] = sum(1 for t in ot if t in qs) / len(ot)
            ol = otext.lower().strip(" .")
            for h in hits:
                for snt in sentences(clean_passage(h["x"])):
                    st = content(snt)
                    a_ = F.match_frac(qw, st) if qw else 0.5
                    b_ = F.match_frac(ow, st)
                    if a_ * b_ > best[0]:
                        best = (a_ * b_, h, snt)
                    if b_ > f["b"] and a_ >= 0.3:
                        f["b"] = b_
                    if a_ > f["a"] and b_ >= 0.5:
                        f["a"] = a_
                    if len(ol) > 3 and ol in snt.lower() and a_ >= 0.3:
                        f["verb"] = 1.0
            f["ab"] = best[0]
        rows.append((lab, otext, f, best))
    # relative features: difference from the best other option
    for i, (lab, otext, f, best) in enumerate(rows):
        for k in CHOICE_FEATS:
            others = [r[2][k] for j, r in enumerate(rows) if j != i]
            f["d_" + k] = f[k] - (max(others) if others else 0.0)
    return rows


def choice(q, options=None, always=False):
    opts = options or q.options
    if not opts:
        return refuse("choice", "no options")
    rows = choice_feats(q, opts)
    m = rank.model().get("choice")
    def z(f):
        if m:
            return m["bias"] + sum(m["w"].get(k, 0.0) * v for k, v in f.items())
        return 3 * f["ab"] + 2 * f["d_ab"]
    zs = [z(r[2]) for r in rows]
    mx = max(zs)
    ps = [math.exp(v - mx) for v in zs]
    tot = sum(ps)
    ps = [p / tot for p in ps]
    i = max(range(len(rows)), key=lambda j: zs[j])
    lab, otext, f, best = rows[i]
    conf = ps[i]
    res = {"answer": f"{lab}) {otext}", "refused": False, "confidence": round(conf, 4), "route": "choice",
           "citations": [cite(best[1])] if best[1] else [], "scores": {r[0]: round(p, 4) for r, p in zip(rows, ps)},
           "_feats": [(r[0], r[2]) for r in rows]}
    if best[1]:
        res["answer"] += f' — Source: "{best[2]}" [{cite(best[1])}]'
    if not always and (conf < rank.threshold("choice", 0.6) or best[1] is None):
        r = refuse("choice", "options not separated by evidence", conf)
        r["best_guess"] = res["answer"]
        r["scores"] = res["scores"]
        return r
    return res


# ------------------------------------------------------------------ entry
def answer(question, options=None):
    q = classify(question)
    if options:
        q.options = list(options)
        q.qclass = "choice"
    if q.qclass != "choice" and arithmetic(q.stem):
        q.qclass = "compute"
    try:
        if q.qclass == "compute":
            r = compute(q)
            if r["refused"]:
                r2 = factoid(q)
                if not r2["refused"]:
                    r = r2
        elif q.qclass == "definition":
            r = definition(q)
            if r["refused"]:
                r2 = explanation(q)
                if not r2["refused"] and r2["confidence"] >= 0.75:
                    r = r2
        elif q.qclass == "explanation":
            r = explanation(q)
        elif q.qclass == "howto":
            r = howto(q)
        elif q.qclass == "yesno":
            r = yesno(q)
        elif q.qclass == "choice":
            r = choice(q)
        else:
            r = factoid(q)
    except Exception as e:  # never crash the caller; a crash is a refusal
        r = refuse(q.qclass, f"error: {type(e).__name__}: {e}")
    for k in [k for k in r if k.startswith("_")]:
        del r[k]
    r["qclass"] = q.qclass
    r["atype"] = q.atype
    return r


def main():
    """JSONL in ({id, question}) -> JSONL out ({id, answer, refused, confidence, citations})."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        it = json.loads(line)
        r = answer(it["question"])
        out = {"id": it["id"], "answer": r["answer"], "refused": r["refused"], "confidence": r["confidence"],
               "citations": r["citations"], "route": r.get("route"), "qclass": r.get("qclass")}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
