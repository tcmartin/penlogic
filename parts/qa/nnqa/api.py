"""answer(question) -> {answer, citations, confidence, refused, route, support}

Every answer is grounded: it quotes a retrieved passage (cited by source, title and passage id) or shows a
computation whose inputs are cited facts. Otherwise it refuses.
"""
import ast, math, operator, os, re, sys, json
from . import search, rank
from .analyze import classify, Question
from .text import content, words, sentences, stem, soft, IDF, STOP
from . import factoid as F
from . import qframes as QF
from . import compute2 as C2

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
    out = {"answer": ans, "refused": False, "confidence": round(conf, 4), "citations": cits, "route": route, "short": text}
    if quote:
        # the short answer names its source; the supporting sentence travels alongside it
        out["answer"] = f"{text} [{cits[0]}]"
        out["support"] = quote.strip()
    return out


def clean_passage(x):
    # drop a leading section-header line
    lines = x.split("\n")
    if len(lines) > 1 and len(lines[0].strip()) < 90 and not lines[0].strip().endswith((".", ":", "?", "!")):
        lines = lines[1:]
    return "\n".join(lines).strip()


# ------------------------------------------------------------------ factoid
GENERIC_LAT = {"", "person", "people", "one", "thing", "name", "man", "woman", "place", "year", "date", "number"}
PLACE_KINDS = {"country", "city", "town", "state", "province", "river", "mountain", "lake", "island", "sea", "ocean",
               "continent", "capital", "region", "desert", "volcano", "county", "village", "planet", "moon", "star", "galaxy"}


def type_filter(q, cl, leads):
    """Hard answer-type check against each candidate's own opening paragraph (DeepQA's soft filter, made hard).

    Drop a candidate whose own article says it is a different kind of thing: a country when a river was
    asked for, a place or a company when a person was asked for. Candidates without an article are kept
    for the ranker, which already discounts them.
    """
    if q.atype not in ("PERSON", "PLACE", "ORG", "WORK", "THING"):
        return cl
    lat = stem(q.lat) if q.lat and q.lat not in GENERIC_LAT else ""
    relational = lat in {"capital", "president", "author", "founder", "symbol", "formula", "currency", "language", "inventor",
                         "king", "queen", "emperor", "leader", "composer", "painter", "writer", "director", "element"}
    out = []
    for c in cl:
        if relational and any(stem(w) == lat for w in c.key.split()):
            continue  # "Australian Capital Territory" is not the capital; "chemical element" is not the symbol
        gz = getattr(c, "gz", "")
        ld = leads.get(c.key)
        if q.atype == "PERSON" and gz in ("PLACE", "ORG", "WORK"):
            continue
        if q.atype in ("PLACE", "ORG", "WORK") and gz == "PERSON":
            continue
        if lat and ld and gz not in ("AMBIG",):
            head = ld["x"][:350]
            toks = content(head)
            if not any(t == lat or soft(t, lat) >= 0.75 for t in toks):
                # a specific type word ("river", "state") must be confirmed by the candidate's own lead
                if q.atype == "PLACE" and lat in {stem(w) for w in PLACE_KINDS}:
                    continue
                if q.atype in ("ORG", "WORK"):
                    continue
        out.append(c)
    return out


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
    if q.atype in ("PERSON", "PLACE", "ORG", "WORK"):
        cl = [c for c in cl if not (len(c.text.split()) == 1 and c.text in F.DEMONYMS)]
        if not cl:
            return None, "no typed candidates"
    if q.atype in ("PERSON", "PLACE", "ORG", "WORK", "THING"):
        for c, t in zip(cl, F.lookup_types([c.text for c in cl])):
            c.gz = t
    q._idfw = idf()(q.terms) if q.terms else {}
    cl = type_filter(q, cl, leads)
    if not cl:
        return None, "no candidate of the asked type"
    F.featurize(q, cl, hits, subj, leads)
    for c in cl:
        c.feats["q_lower"] = getattr(q, "_lower", 0.0)
        c.feats["q_style"] = getattr(q, "_style", 0.0)
    # first pass ranks, then supporting-evidence search for the leaders, then the final rank
    for c in cl:
        c.feats["z"] = rank.zscore({k: v for k, v in c.feats.items() if not k.startswith(("ev_", "fr_"))}, "cand1" if "cand1" in rank.model() else "cand")
    cl.sort(key=lambda c: -c.feats["z"])
    F.evidence(q, cl, F.qweights(q, idf()))
    # frame matching (structure layer): does a support sentence fill the asked role with this candidate?
    qf, wh = QF.question_frame(q)
    for i, c in enumerate(cl):
        if i < 15 and qf is not None:
            sents = [o[1] for o in sorted(c.occ, key=lambda o: -o[2])]
            seen, uniq = set(), []
            for x in sents:
                if x not in seen:
                    seen.add(x)
                    uniq.append(x)
            ff = QF.cand_feats(qf, wh, c.text, uniq[:3], soft)
            fs_ = ff.pop("_sent", None)
            c.feats.update(ff)
            if fs_:
                # cite the sentence whose frame answers the question
                for o in c.occ:
                    if o[1] == fs_:
                        c.best = (c.best[0] if c.best else 0.0, o[6], fs_)
                        break
            c.feats["fr_done"] = 1.0
        else:
            c.feats.update({"fr_pred": 0.0, "fr_slot": 0.0, "fr_agree": 0.0, "fr_all": 0.0, "fr_wrong": 0.0, "fr_conflict": 0.0, "fr_done": 0.0})
        c.feats["fr_q"] = 1.0 if qf is not None else 0.0
    for c in cl:
        c.feats.pop("z", None)
    return cl, ""


START_V = {"begin", "start", "found", "establish", "open", "create", "form", "launch", "break out", "outbreak", "declare", "sign"}
END_V = {"end", "fall", "collapse", "dissolve", "close", "finish", "conclude", "die", "demolish"}


def date_event(q):
    """'In which year did X V?' answered from X's own article: a date in the same sentence as the verb V,
    else the start or end of the period the lead gives. Cited; None if nothing clear."""
    if q.atype != "DATE" or not q.entities:
        return None
    m = re.search(r"\b(did|does|do|was|were|is|are|has|had|have)\s+(?:the\s+)?(.+?)\s+(?:first\s+)?([a-z]+)(?:\s+(?:in|on|at|to|for|from|with|out|down|up|off|apart)\b.*)?\s*\??$", q.stem.strip())
    if not m:
        return None
    verb = m.group(3).lower()
    if m.group(1).lower() not in ("did", "does", "do"):
        lem = [w.lemma.lower() for sw in QF.parse_of(f"It was {verb}.") for w in sw if w.form.lower() == verb]
        verb = lem[0] if lem else verb
    subj = max(q.entities, key=len)
    art = find_article(subj) or resolve_entity(subj)
    if not art:
        return None
    W = search.wiki()
    hits = W.article(art["aid"], 3)
    for h in hits:
        for snt in sentences(C2.fix_ranges(clean_passage(h["x"]))):
            ws = [w for sw in QF.parse_of(snt) for w in sw]
            syn = {"start": {"start", "begin", "commence", "break"}, "begin": {"start", "begin", "commence", "break"},
                   "end": {"end", "conclude", "finish"}, "finish": {"end", "conclude", "finish"}}
            same = syn.get(verb, {verb})
            head_words = {t.lower() for t in content(subj)} | {"it", "war", "they"}
            vpos = []
            for w in ws:
                if w.lemma.lower() in same and w.upos == "VERB":
                    subjs = [k for k in ws if k.head == w.i and k.deprel.startswith("nsubj")]
                    # the event's subject must be the thing asked about ("the war began", "Titanic sank")
                    opener = any(stem(k.lemma.lower()) in head_words for k in ws[:6])
                    if any(stem(k.lemma.lower()) in head_words or k.lemma.lower() in head_words for k in subjs) or \
                       (opener and any(k.lemma.lower() in ("that", "which", "who") for k in subjs)) or \
                       (not subjs and any(stem(k.lemma.lower()) in head_words for k in ws[:max(1, ws.index(w))])):
                        vpos.append(w.start)
            if not vpos:
                continue
            ds = C2.dates_in(snt)
            if not ds:
                continue
            # nearest date after the verb, else nearest before
            after = [d for d in ds if d[1] >= vpos[0]]
            d = (after or sorted(ds, key=lambda x: abs(x[1] - vpos[0])))[0]
            if d[1] - vpos[0] > 120:
                continue
            return {"answer": f"{d[0][0]} [{cite(h)}]", "refused": False, "confidence": 0.85, "citations": [cite(h)],
                    "route": "date-event", "support": snt}
    if verb in START_V or verb in END_V:
        P = C2.period(sys.modules[__name__], subj)
        if P and P[1] and P[0] < P[1]:
            d = P[1] if verb in END_V else P[0]
            return {"answer": f"{d[0]} [{cite(P[2])}]", "refused": False, "confidence": 0.8, "citations": [cite(P[2])],
                    "route": "date-period", "support": P[3]}
    return None


def factoid(q, want_cands=False):
    if not want_cands:
        try:
            de = date_event(q)
        except Exception:
            de = None
        if de:
            return de
    cl, why = factoid_core(q)
    if cl is None:
        return refuse("factoid", why)
    rank.score_cands(cl, "factoid", q.atype)
    conf = rank.confidence(cl)
    top = cl[0]
    h, sent = top.best[1], top.best[2]
    # constraint check: ordinals, years and numbers in the question must appear in the support passage
    ql = q.stem.lower()
    cons = re.findall(r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d+(?:st|nd|rd|th)|\d{3,4})\b", ql)
    ptxt = h["x"].lower()
    missing = [c for c in cons if not re.search(r"\b" + re.escape(c) + r"\b", ptxt)]
    if missing:
        conf = min(conf, 0.3)
    # the support sentence (or its article) must be about something the question names
    ent_toks = set(t for e in q.entities for t in content(e))
    if ent_toks:
        st = set(content(sent)) | set(content(h["t"]))
        if not (ent_toks & st):
            conf = min(conf, 0.4)
    res = ok("factoid", top.text, conf, [h], quote=sent)
    if want_cands:
        res["_cands"] = cl
        res["_conf"] = conf
    key = ("factoid_pub_" if getattr(q, "_style", 0.0) > 0.5 else "factoid_") + q.atype
    if conf < rank.threshold(key, rank.threshold("factoid_" + q.atype, rank.threshold("factoid", 0.5))):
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


FICTION = re.compile(r"\b(song|album|single|band|film|movie|novel|episode|character|video game|game|wargame|board game|opera|series|TV|television|play|musical|comic|manga|anime|record label|EP|soundtrack|restaurant|brand|racehorse|horse)\b", re.I)


def _plural_forms(subj):
    s = subj.strip()
    forms = {s}
    if s.endswith("y") and len(s) > 3:
        forms.add(s[:-1] + "ies")
    elif s.endswith(("s", "x", "ch", "sh")):
        forms.add(s + "es")
    else:
        forms.add(s + "s")
    if s.endswith("ies"):
        forms.add(s[:-3] + "y")
    elif s.endswith("s") and len(s) > 4:
        forms.add(s[:-1])
    return forms


def definition(q):
    subj = q.subject.strip(" ?.\"'")
    if not subj:
        return refuse("definition", "no subject")
    common = subj[:1].islower()
    W = search.wiki()
    # 1) the subject's own article
    art = find_article(subj)
    if art:
        h, ss = lead_sentences(art["aid"], 2)
        if ss:
            first = ss[0]
            ambiguous = re.search(r"\bmay (also )?refer to\b|\bcan refer to\b|\bmay mean\b", first)
            wrong_kind = (common and FICTION.search(first[:200]) and not FICTION.search(subj)) or \
                (common and h["t"] not in (subj, subj[:1].upper() + subj[1:]) and h["t"].lower() == subj.lower())
            if not ambiguous and not wrong_kind:
                st = set(content(subj))
                cover = len(st & (set(content(first)) | set(content(h["t"])))) / max(1, len(st))
                copula = bool(re.search(r"\b(is|are|was|were|refers to|means|describes|denotes)\b", first))
                conf = 0.55 + 0.25 * cover + 0.15 * copula
                text = ss[0] if len(ss) < 2 or len(ss[1].split()) > 35 else " ".join(ss)
                if conf >= rank.threshold("definition", 0.75):
                    return {"answer": text + f" [{cite(h)}]", "refused": False, "confidence": round(min(conf, 0.97), 4),
                            "citations": [cite(h)], "route": "definition-article"}
    # 2) definitional sentences anywhere ("A volcano is a rupture in the crust ...")
    forms = sorted(_plural_forms(subj), key=len, reverse=True)
    alt = "|".join(re.escape(f) for f in forms)
    pat = re.compile(r"^(?:(A|An|The)\s+)?(?:" + alt + r")\b(?:\s*\([^)]{0,80}\))?,?\s+(?:is|are|was|were|refers to|describes|denotes|can be defined as|is defined as)\s+((?:a|an|the|any|one|any of)\s+)?(.{8,})", re.I)
    appos = re.compile(r"\b(?:" + alt + r")\s*,\s+(?:a|an|the)\s+([^,]{8,80}),", re.I)
    st = content(subj)
    hits = W.search(" ".join(f"{w}^2" for w in st), k=60, must=" ".join(st))
    best = None
    for h in hits:
        tl = F.cand_key(h["t"])
        rel = 1.0 if tl == F.cand_key(subj) else (0.6 if F.cand_key(subj) in tl else 0.0)
        for s_ in sentences(clean_passage(h["x"])):
            m = pat.match(s_)
            sc = 0.0
            if m:
                det, pdet, pred = m.group(1), m.group(2), m.group(3)
                if det and det.lower() == "the" and rel < 1.0:
                    continue  # "The volcano is ..." talks about one particular volcano
                if not pdet and (re.match(r"(located|situated|found|known|reported|used|within|in|on|at|from|part|also|not|one of the|more|less|most|often|usually|very|sometimes|still|now|being|believed|thought|said|common|rare|frequent)\b", pred) or re.match(r"\w+(ed|ly)\b", pred)):
                    continue
                if h["t"].lower() == subj.lower() and h["t"] not in (subj, subj[:1].upper() + subj[1:], subj.title()):
                    continue
                qual = re.search(r"\(([^)]+)\)\s*$", h["t"])
                if qual and not set(content(qual.group(1))) & set(q.terms) and qual.group(1).lower() != "disambiguation":
                    sc_pen = 0.2
                else:
                    sc_pen = 0.0
                sc = (0.7 if pdet else 0.55) - sc_pen
            elif appos.search(s_):
                sc = 0.45
            else:
                continue
            if (FICTION.search(s_[:160]) or FICTION.search(h["t"])) and not FICTION.search(q.text):
                sc -= 0.4
            if re.search(r"\b(this|that|these|it|its|first|largest|only|fictional|named)\b", s_[:len(subj) + 25], re.I):
                sc -= 0.15
            sc += 0.15 * rel + (0.05 if h.get("i") == 0 else 0.0) - 0.002 * max(0, len(s_) - 250)
            if best is None or sc > best[0]:
                best = (sc, s_, h)
    if best and best[0] >= 0.6:
        conf = min(0.9, 0.35 + 0.6 * best[0])
        if conf >= rank.threshold("definition_pattern", 0.7):
            return {"answer": best[1] + f" [{cite(best[2])}]", "refused": False, "confidence": round(conf, 4),
                    "citations": [cite(best[2])], "route": "definition-pattern"}
    return refuse("definition", "no definitional sentence found", best[0] if best else 0.0)


# ------------------------------------------------------------------ explanation
WHY_CUES = re.compile(r"\b(because|due to|caused by|causes|cause|result(s|ed)? (in|from)|as a result|reason|since|therefore|thus|leads? to|led to|so that|responsible for|owing to|explain)", re.I)
HOW_CUES = re.compile(r"\b(by|through|works|work by|process|uses?|using|allows?|enables?|when|which|then|converts?|produces?|mechanism)\b", re.I)


STRONG_CUE = re.compile(r"\b(because|due to|caused by|results? from|as a result of|is the result of|owing to|so that|in order to|works by|by means of|through the process|is produced by|are produced by|occurs when|happens when|is what causes|responsible for)\b", re.I)
EXPL_SKIP = {"work", "explain", "describe", "happen", "reason", "cause", "caused", "make", "made", "way", "happens", "exactly", "actually", "really", "basically"}


def topic_terms(q):
    """The thing the question is about: 'Why is the sky blue' -> sky; 'How do vaccines work' -> vaccine."""
    ql = q.stem.lower()
    m = re.match(r"^(?:why|how)\s+(?:do|does|did|is|are|was|were|can|could|would|will)\s+(?:the\s+|a\s+|an\s+|we\s+|people\s+|you\s+)?([a-z][a-z-]*(?:\s+[a-z][a-z-]*)?)", ql)
    m2 = re.match(r"^what (?:causes|caused|makes|made|leads to|led to|happens (?:when|to))\s+(?:the\s+|a\s+|an\s+)?([a-z][a-z-]*(?:\s+[a-z][a-z-]*)?)", ql)
    mm = m or m2
    if not mm:
        return q.terms[:1]
    ws = [w for w in mm.group(1).split() if w not in STOP]
    ts = [stem(w) for w in ws[:1]]
    return [t for t in ts if t not in EXPL_SKIP] or q.terms[:1]


def explanation_frames(q, hits, topic):
    """Reason / means / purpose clauses attached to a predicate that matches the question's event.

    "Why do leaves change color?" -> a sentence whose frame is change(leaf, color) with a "because ..."
    clause on "change". "How does X work / produce Y?" -> a "by -ing" or "through" clause, or a purpose
    clause. "What causes X?" -> "X is caused by ...", "... causes X", "X occurs when ...".
    Returns (confidence, sentence, hit, clause) or None.
    """
    qf, wh = QF.question_frame(q)
    ql = q.stem.lower()
    why = ql.startswith("why") or ql.startswith(("what causes", "what caused", "what makes", "what leads"))
    causes = ql.startswith(("what causes", "what caused"))
    want = {"reason"} if why else {"means", "purpose"}
    best = None
    for hi, h in enumerate(hits[:60]):
        fiction = bool(FICTION.search(h["t"])) and not FICTION.search(q.text)
        if fiction:
            continue
        for s_ in sentences(clean_passage(h["x"])):
            if len(s_) > 400 or len(s_.split()) < 6:
                continue
            toks = content(s_)
            if not any(t in toks for t in topic):
                continue
            if re.match(r"^(although|while|though|despite|unlike|whereas|however)\b", s_, re.I) or re.search(r"\b(not|never|no longer|may|might|could|can|the word|the term)\b", s_, re.I):
                continue
            # the topic must not be narrowed by a noun compound ("Brane inflation", "Inversion thunder")
            compound = False
            for sent_words in QF.parse_of(s_):
                for w in sent_words:
                    if stem(w.lemma.lower()) in topic or stem(w.form.lower()) in topic:
                        if w.deprel == "compound" or any(k.head == w.i and k.deprel in ("acl:relcl", "acl", "nmod") for k in sent_words):
                            compound = True  # "rainbow displays", "Blood in carbon monoxide poisoning", "Birds that nest ..."
                        if any(k.head == w.i and ((k.deprel in ("compound", "nmod:poss") and k.upos in ("NOUN", "PROPN")) or (k.deprel == "amod" and k.lemma.lower() not in ("most", "many", "all", "typical", "common", "normal", "natural", "human", "living", "green", "adult"))) and k.lemma.lower() not in ("daytime", "night", "sea", "ocean") for k in sent_words):
                            compound = True
                        break
                break
            if compound:
                continue
            sc = 0.0
            clause = ""
            if causes:
                x = " ".join(topic)
                m = re.search(r"\b(?:is|are|was|were|can be) (?:mainly |usually |often |primarily |mostly )?caused by (.+)", s_, re.I)
                m2 = re.search(r"\b(?:results?|arises?|occurs?|happens?|forms?) (?:from|when|because) (.+)", s_, re.I)
                if (m or m2) and any(t in content(s_[: (m or m2).start()]) for t in topic):
                    sc, clause = 0.8, (m or m2).group(0)
            if qf is None and why and not causes and not sc:
                # copular why-question ("Why is the sky blue?"): topic opens the sentence, the asked property
                # comes before a reason clause
                subj_ok = False
                for sw in QF.parse_of(s_)[:1]:
                    root = next((w for w in sw if w.head == 0), None)
                    if root is not None:
                        subj_ok = any(w.head == root.i and w.deprel.startswith("nsubj") and stem(w.lemma.lower()) in topic for w in sw)
                if subj_ok:
                    rest = [t for t in q.terms if t not in topic and t not in EXPL_SKIP]
                    for head, kind, mk, text in QF.causal_clauses(s_):
                        if kind != "reason" or len(text.split()) < 3:
                            continue
                        before = content(s_[:s_.find(text)]) if text in s_ else []
                        if rest and all(any(soft(t, b) >= 0.8 for b in before) for t in rest):
                            sc, clause = 0.85, text
                            break
            if qf is not None and not sc and not causes:
                for f in QF.frames_of(s_):
                    ps = QF._pred_sim(qf, f, soft)
                    if ps < 0.7 or f.get("neg"):
                        continue
                    roles_q = {k: r for k, r in qf["roles"].items() if not r.get("wh")}
                    hit_ = 0
                    for rk, r in roles_q.items():
                        hd = stem(str(r.get("head", "")).lower())
                        same = f["roles"].get(rk)
                        if hd and same and hd == stem(str(same.get("head", "")).lower()):
                            hit_ += 1
                    agree = hit_ / max(1, len(roles_q))
                    if agree < 0.5:
                        continue
                    for head, kind, mk, text in QF.causal_clauses(s_):
                        if head.split()[0] == f["pred"].split()[0] and kind in want and len(text.split()) >= 3:
                            c = 0.55 + 0.2 * ps + 0.15 * agree + (0.05 if kind == "reason" and why else 0.0)
                            if c > sc:
                                sc, clause = c, text
            if sc:
                tl = set(content(h["t"]))
                sc += 0.05 if tl & set(topic) else 0.0
                if best is None or sc > best[0]:
                    best = (sc, s_, h, clause)
    return best


def explanation(q, src="wiki"):
    S = search.wiki() if src == "wiki" else search.docs()
    if S is None:
        return refuse("explanation", "no docs index")
    terms = [t for t in q.terms if t not in EXPL_SKIP]
    if not terms:
        return refuse("explanation", "no content terms")
    topic = [t for t in topic_terms(q) if t in terms] or terms[:1]
    ents = sorted(q.entities, key=len, reverse=True)
    boost = " ".join(f"{w}^2" for e in ents for w in content(e)) + " " + " ".join(f"{t}^2" for t in topic)
    hits = S.search(" ".join(terms) + " " + boost, k=40, must=" ".join(topic))
    if len(hits) < 5:
        hits += S.search(" ".join(terms) + " " + boost, k=20)
    subj_aid = None
    if src == "wiki":
        for s_ in (ents[:1] or []) + [" ".join(topic)]:
            art = find_article(s_)
            if art:
                subj_aid = art["aid"]
                seen = {h["pid"] for h in hits}
                for h in S.search(" ".join(terms), k=10, lo=art["first"], hi=art["end"]):
                    if h["pid"] not in seen:
                        hits.append(h)
                break
    if not hits:
        return refuse("explanation", "no passages")
    if src == "wiki":
        fb = explanation_frames(q, hits, topic)
        if fb and fb[0] >= rank.threshold("explanation_frame", 0.8):
            r = ok("explanation-frame", fb[1], min(0.95, fb[0]), [fb[2]])
            r["answer"] = fb[1] + f" [{cite(fb[2])}]"
            r["support"] = fb[3]
            return r
    qw = idf(src)(terms)
    why = q.wh == "why" or q.text.lower().startswith(("what causes", "what caused", "what is the reason", "what are the reasons", "what are the causes", "what makes", "what leads"))
    top = max(h["s"] for h in hits) or 1.0
    scored = []
    for hi, h in enumerate(hits):
        fiction = bool(FICTION.search(h["t"])) and not FICTION.search(q.text)
        tl = set(content(h["t"]))
        for si, s_ in enumerate(sentences(clean_passage(h["x"]))):
            toks = content(s_)
            if len(toks) < 5 or len(toks) > 60:
                continue
            if not any(t in toks or any(soft(t, x) >= 0.8 for x in toks) for t in topic):
                continue
            m = F.match_frac(qw, toks)
            cue = 1.0 if (WHY_CUES.search(s_) if why else HOW_CUES.search(s_)) else 0.0
            title_rel = 1.0 if tl & set(topic) else (0.5 if tl & set(terms) else 0.0)
            story = 1.0 if (fiction or FICTION.search(s_)) else 0.0
            listy = 1.0 if (len(re.findall(r"\(\d{4}\)|\s[-–]\s", s_)) >= 2 or not re.search(r"\b(is|are|was|were|has|have|can|causes?|makes?|uses?|becomes?|appears?|occurs?|forms?|produces?|results?|allows?|\w+s)\b", s_)) else 0.0
            opening = toks[:4]
            subj_first = 1.0 if any(t in opening or any(soft(t, o) >= 0.8 for o in opening) for t in topic) else 0.0
            strong = 1.0 if STRONG_CUE.search(s_) else 0.0
            neg = 1.0 if re.search(r"\b(not|never|no longer)\b", s_) else 0.0
            sc = m * (1 + 0.3 * cue) + 0.1 * cue + 0.35 * strong + 0.25 * subj_first - 0.4 * listy - 0.2 * neg + 0.15 * title_rel + 0.05 * h["s"] / top + (0.1 if h["aid"] == subj_aid else 0.0) - 0.5 * story
            scored.append((sc, m, cue, hi, si, s_, h, title_rel, story))
    if not scored:
        return refuse("explanation", "no sentence about the topic")
    scored.sort(key=lambda x: -x[0])
    best = scored[0]
    chosen = [best]
    # compress: keep the best sentence, plus its neighbour in the same passage when it continues the point
    for cand in scored[1:60]:
        if cand[3] == best[3] and abs(cand[4] - best[4]) == 1 and cand[1] >= 0.3 and not cand[8]:
            chosen.append(cand)
            break
    chosen.sort(key=lambda c: (c[3], c[4]))
    # structural check: the sentence is about the topic (topic word opens it) and gives a strong reason/mechanism
    bs = best[5]
    opening = content(bs)[:3]
    subj_first = any(t in opening or any(soft(t, o) >= 0.8 for o in opening) for t in topic)
    strong = re.search(r"\b(because|due to|caused by|results? from|as a result of|is the result of|owing to|so that|in order to|works by|by means of|through the process|is produced by|are produced by|occurs when|happens when|when the)\b", bs, re.I)
    feats_struct = 1.0 if (subj_first and strong) else 0.0
    feats = {"struct": feats_struct, "subjfirst": 1.0 if subj_first else 0.0, "strong": 1.0 if strong else 0.0,
             "m": best[1], "cue": best[2], "title": best[7], "story": best[8], "n": len(chosen),
             "agree": sum(1 for c in scored[:10] if c[6]["aid"] != best[6]["aid"] and c[1] >= 0.5) / 10}
    mdl = rank.model().get("explain")
    if mdl:
        conf = rank._lr("explain", feats)
    else:
        conf = max(0.0, min(0.9, 0.2 + 0.25 * feats["m"] + 0.25 * feats["struct"] + 0.1 * feats["strong"] - 0.4 * feats["story"]))
    text = " ".join(c[5] for c in chosen)
    hs = [c[6] for c in chosen]
    r = ok("explanation", text, conf, hs)
    r["answer"] = text + " [" + "; ".join(r["citations"]) + "]"
    r["_feats"] = feats
    if conf < rank.threshold("explanation", 0.6):
        rr = refuse("explanation", "weak support", conf)
        rr["best_guess"] = r["answer"]
        rr["_feats"] = feats
        return rr
    return r


# ------------------------------------------------------------------ how-to (local docs first)
_MAN = None
HOWTO_GENERIC = {"command", "line", "linux", "terminal", "shell", "way", "best", "use", "using", "unix", "system", "computer", "my", "i"}
HOWTO_WEAK = {"show", "see", "print", "find", "get", "check", "display", "make", "file", "run", "out", "current", "new", "text"}


def man_names():
    global _MAN
    if _MAN is None:
        try:
            _MAN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "man_names.json")))
        except Exception:
            _MAN = {}
    return _MAN


def howto_verb(ql):
    m = re.match(r"^how (?:do|can|could|would|should) (?:i|you|we|one) (?:\w+ly )?(\w+)", ql) or re.match(r"^how to (\w+)", ql) \
        or re.match(r"^(?:what|which) (?:command|option|flag) (?:do i use to |is used to |to |can )?(\w+)", ql)
    return m.group(1) if m else ""


def discover_command(q, verb):
    """Pick a command whose one-line NAME description matches the question (verb and objects)."""
    D = search.docs()
    terms = [t for t in q.terms if t not in HOWTO_GENERIC and t not in HOWTO_WEAK]
    if len(terms) < 1:
        return None
    w = idf("docs")(terms)
    scored = []
    for title, e in man_names().items():
        dt = set(content(e["desc"] + " " + e["names"].replace(",", " ")))
        if not dt:
            continue
        if "-" in title.split("(")[0] and not any(p in q.stem.lower() for p in title.split("(")[0].split("-")[:1]):
            continue  # docker-system-df, xdg-user-dir: subcommands of tools the question doesn't name
        hit = [t for t in terms if t in dt or any(soft(t, x) >= 0.8 for x in dt)]
        if len(hit) < min(2, len(terms)):
            continue
        sc = sum(w[t] for t in hit) / (sum(w.values()) or 1)
        if verb and (stem(verb) in dt or any(soft(stem(verb), x) >= 0.8 for x in dt)):
            sc += 0.25
        sc -= 0.01 * len(dt)
        scored.append((sc, title))
    scored.sort(reverse=True)
    if not scored or scored[0][0] < 0.6 or (len(scored) > 1 and scored[0][0] - scored[1][0] < 0.1):
        return None
    t = scored[0][1]
    arts = D.title(t)
    return (arts[0], scored[0][0]) if arts else None


def howto(q):
    D = search.docs()
    ql = q.stem.lower()
    verb = howto_verb(ql)
    cmd = None
    named = False
    if D is not None:
        ws = re.findall(r"[a-z][a-z0-9_.+-]*", ql)
        found = []
        for i, w in enumerate(ws):
            if w in STOP or w in ("how", "do", "can", "list", "make", "file", "files", "using", "use", "command", "with", "i", "to", "all", "ones", "lines", "line", "search", "show", "find", "copy", "print", "change", "see", "create", "remove", "send", "save", "check", "keep", "edit", "convert", "compare", "watch", "download", "replace", "rename", "clone"):
                continue
            for sec in ("1", "8"):
                arts = D.title(f"{w}({sec})")
                if arts:
                    prev = ws[i - 1] if i else ""
                    found.append((2 if prev in ("with", "using", "use", "the", "in", "command") else 1, i, arts[0]))
                    break
        # "git commit", "git log": a subcommand page
        mg = re.search(r"\bgit\b", ql)
        if mg:
            for w in ws:
                if w != "git" and D.title(f"git-{w}(1)"):
                    found.append((3, 0, D.title(f"git-{w}(1)")[0]))
                    break
        if found:
            cmd = max(found, key=lambda x: (x[0], x[1]))[2]
            named = True
        else:
            dc = discover_command(q, verb)
            if dc:
                cmd = dc[0]
    if D is None or cmd is None:
        return refuse("howto", "no man page for the task")
    cname = cmd["t"].split("(")[0]
    e = man_names().get(cmd["t"], {})
    cparts = {stem(p) for p in re.split(r"[-\s]", cname.lower()) if p}
    dterms = set(content(e.get("desc", "") + " " + e.get("names", "").replace(",", " ")))
    # qualifiers: what the question asks beyond the command's own purpose ("numerically", "with a message")
    qual = [t for t in q.terms if t not in HOWTO_GENERIC and t not in HOWTO_WEAK and t not in cparts and t not in ("file", "files")
            and not (t in dterms or any(soft(t, x) >= 0.8 for x in dterms))]
    if not qual:
        if not e.get("desc"):
            return refuse("howto", "no description for the command")
        text = f"{cname} — {e['desc']}" + (f". Usage: {e['synopsis']}" if e.get("synopsis") else "")
        conf = 0.8 if named else 0.75
        h = D.article(cmd["aid"], 1)[0]
    else:
        qw = idf("docs")(qual)
        hits = D.search(" ".join(qual), k=12, lo=cmd["first"], hi=cmd["end"])
        best = None
        for h in hits:
            lines = h["x"].split("\n")
            for i, l in enumerate(lines):
                st = l.strip()
                if not st.startswith("-"):
                    continue
                desc = st
                j = i + 1
                while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith("-") and j < i + 4:
                    desc += " " + lines[j].strip()
                    j += 1
                opt_names = " ".join(re.findall(r"--?([a-z][\w-]*)", st.split("  ")[0]))
                mf = F.match_frac(qw, content(desc + " " + opt_names.replace("-", " ")))
                if best is None or mf > best[0]:
                    best = (mf, desc, h)
        if not best or best[0] < 0.7:
            return refuse("howto", "no option matches what the question adds")
        flat = re.sub(r"\s+", " ", best[1])
        text = f"{cname}: {flat}"
        conf = min(0.95, 0.45 + 0.4 * best[0] + (0.1 if named else 0.0))
        h = best[2]
    if conf < rank.threshold("howto", 0.7):
        return refuse("howto", "weak match", conf)
    r = ok("howto", text, conf, [h])
    r["answer"] = text + f" [{r['citations'][0]}]"
    return r


# ------------------------------------------------------------------ yes / no
def _same(a, b):
    ka, kb = F.cand_key(a), F.cand_key(b)
    if not ka or not kb:
        return False
    return ka == kb or (" " + kb + " ") in (" " + ka + " ") or (" " + ka + " ") in (" " + kb + " ")


MODAL = re.compile(r"\b(intended to|planned to|was to|were to|was supposed to|attempted to|tried to|proposed|hoped to|aimed to|would have|was meant to)\b", re.I)
NEGATE = re.compile(r"\b(failed to|never|did not|didn't|was not|were not|wasn't|weren't|no longer|aborted|cancelled|canceled|was unable to|could not)\b", re.I)
DEMONYM_ADJ = re.compile(r"\b(American|British|English|French|German|Italian|Spanish|Portuguese|Russian|Chinese|Japanese|Korean|Indian|Greek|Roman|Egyptian|Dutch|Swedish|Norwegian|Danish|Polish|Austrian|Swiss|Belgian|Irish|Scottish|Welsh|Canadian|Mexican|Brazilian|Australian|Persian|Turkish|Arab|Thracian|Macedonian|Byzantine|Ottoman|Mongol|Prussian|Hungarian|Czech|Finnish|Israeli|Iranian|Iraqi|Syrian|Vietnamese|Thai|Filipino|Indonesian)\b")
PATHOGENS = {"virus": "virus", "viruse": "virus", "viral": "virus", "bacteria": "bacterium", "bacterium": "bacterium", "bacterial": "bacterium",
             "fungus": "fungus", "fungi": "fungus", "fungal": "fungus", "parasite": "parasite", "parasitic": "parasite", "prion": "prion", "protozoan": "parasite"}


def _lead_text(name, n=3):
    art = find_article(name) or resolve_entity(name)
    if not art:
        return None, None, []
    h, ss = lead_sentences(art["aid"], n)
    if not ss or re.search(r"\bmay (also )?refer to\b", ss[0]):
        return None, None, []
    return art, h, ss


def yesno_rules(q):
    """Direct checks against the subject's own lead: class with a clashing nationality, location in one
    country or another, adjectives, 'caused/spread by'. Returns an answer dict or None."""
    from .places import COUNTRIES, CONTINENTS
    s = q.stem.strip().rstrip("?")
    # X caused / spread / transmitted by Y
    m = re.match(r"^(?:is|are|was|were)\s+(?:the\s+)?(.+?)\s+(caused|spread|transmitted|carried)\s+by\s+(?:an?\s+|the\s+)?(.+)$", s, re.I)
    if m:
        x, verb, y = m.group(1), m.group(2).lower(), m.group(3)
        art, h, ss = _lead_text(x)
        if ss:
            lead = " ".join(ss)
            mm = re.search(r"\b(?:caused|spread|transmitted|carried)\s+(?:mainly |mostly |primarily |usually )?by\s+(?:an?\s+|the\s+)?([^.;,]+)", lead)
            if mm:
                got = mm.group(1).lower()
                yt = content(y)
                if yt and all(any(soft(t, g) >= 0.8 or g.startswith(t[:5]) for g in content(got)) for t in yt):
                    return {"answer": f'Yes according to "{ss[0]}" [{cite(h)}]', "refused": False, "confidence": 0.85, "citations": [cite(h)], "route": "yesno-rule"}
                py = {PATHOGENS[t] for t in content(y) if t in PATHOGENS}
                pg = {PATHOGENS[t] for t in content(got) if t in PATHOGENS}
                if py and pg and not (py & pg):
                    return {"answer": f'No according to "{mm.group(0)}" [{cite(h)}]', "refused": False, "confidence": 0.8, "citations": [cite(h)], "route": "yesno-rule"}
        return None
    # X in / part of Y (countries and continents are exclusive at the same level)
    m = re.match(r"^(?:is|are|was|were|does|do)\s+(?:the\s+)?(.+?)\s+(?:located\s+|situated\s+)?(?:in|part of|a part of|lie in|lies in)\s+(?:the\s+)?(.+)$", s, re.I)
    if m:
        x, y = m.group(1), m.group(2).strip()
        yk = next((c for c in list(COUNTRIES) + list(CONTINENTS) if c.lower() == y.lower()), None)
        if yk:
            art, h, ss = _lead_text(x)
            if ss:
                lead = " ".join(ss)
                same_level = COUNTRIES if yk in COUNTRIES else CONTINENTS
                named = [c for c in same_level if re.search(r"\b" + re.escape(c) + r"\b", lead)]
                if yk in named:
                    if len(named) == 1 or re.search(r"\b(?:and|between|shared by)\b", s):
                        return {"answer": f'Yes according to "{ss[0]}" [{cite(h)}]', "refused": False, "confidence": 0.8, "citations": [cite(h)], "route": "yesno-rule"}
                    return None
                others = [c for c in same_level if c != yk and re.search(r"\b(?:in|of)\s+(?:the\s+)?(?:\w+\s+){0,3}" + re.escape(c) + r"\b", lead)]
                if len(others) == 1:
                    return {"answer": f'No, it is in {others[0]} according to "{ss[0]}" [{cite(h)}]', "refused": False, "confidence": 0.75, "citations": [cite(h)], "route": "yesno-rule"}
        return None
    # X is/was (a) NATIONALITY Y  -> the lead names a different nationality
    m = re.match(r"^(?:is|are|was|were)\s+(?:the\s+)?(.+?)\s+(?:an?\s+)?(\w+)(?:\s+(.+))?$", s, re.I)
    if m:
        x, adj, rest = m.group(1), m.group(2), m.group(3) or ""
        if DEMONYM_ADJ.fullmatch(adj) and x[:1].isupper():
            art, h, ss = _lead_text(x)
            if ss:
                first = ss[0][:300]
                found = [d for d in DEMONYM_ADJ.findall(first)]
                if adj in found:
                    if not rest or all(any(soft(t, f) >= 0.8 for f in content(first)) for t in content(rest)):
                        return {"answer": f'Yes according to "{ss[0]}" [{cite(h)}]', "refused": False, "confidence": 0.8, "citations": [cite(h)], "route": "yesno-rule"}
                elif found:
                    return {"answer": f'No, according to "{ss[0]}" [{cite(h)}]', "refused": False, "confidence": 0.75, "citations": [cite(h)], "route": "yesno-rule"}
    # "Is Nepal landlocked?", "Is Mount Etna an active volcano?"
    m = re.match(r"^(?:is|are|was|were)\s+(?:the\s+)?([A-Z][\w .'-]+?)\s+(?:an?\s+)?([a-z][\w -]+)$", s)
    if m:
        x, pred = m.group(1), m.group(2)
        pt = content(pred)
        art, h, ss = _lead_text(x)
        if ss and pt:
            first = content(ss[0])
            if all(t in first for t in pt):
                return {"answer": f'Yes according to "{ss[0]}" [{cite(h)}]', "refused": False, "confidence": 0.8, "citations": [cite(h)], "route": "yesno-rule"}
    return None


def yesno(q):
    r0 = yesno_rules(q)
    if r0:
        return r0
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
                return ok("yesno", f"Yes according to: {ss[0]}", 0.85, [h]) | {"answer": f"Yes according to: {' '.join(ss[:2])} [{cite(h)}]"}
    if m5:
        x, y = m5.group(2), m5.group(3)
        art = find_article(x)
        if not art and x[:1].islower():
            d = definition(classify(f"What is a {x}?"))
            if not d["refused"]:
                yt = content(y)
                dt = content(d["answer"].split(" [")[0])
                if yt and all(any(soft(t, f_) >= 0.8 for f_ in dt) for t in yt):
                    return {"answer": f"Yes according to: {d['answer']}", "refused": False, "confidence": round(0.9 * d["confidence"], 4),
                            "citations": d["citations"], "route": "yesno-class"}
        if art:
            h, ss = lead_sentences(art["aid"], 2)
            if ss:
                yt = content(y)
                first = content(ss[0])
                if yt and all(any(soft(t, f) >= 0.8 for f in first) for t in yt):
                    return {"answer": f"Yes according to: {ss[0]} [{cite(h)}]", "refused": False, "confidence": 0.85,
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
    if best and best[0] >= 0.95 and q.entities:
        snt = best[1]
        toks = content(snt)
        st = [t for t in terms]
        # every statement word present, in order, inside a tight window, and the sentence is about the first entity
        pos, ok_order = [], True
        start = 0
        for t in st:
            try:
                i = toks.index(t, start)
            except ValueError:
                ok_order = False
                break
            pos.append(i)
            start = i + 1
        subj0 = content(q.entities[0])
        lead_ok = bool(subj0) and toks[:len(subj0) + 1].count(subj0[0]) > 0
        # no other named thing may sit inside the matched span ("Toronto is the capital of Ontario ... Canada")
        qwords = set(w.lower() for w in re.findall(r"[A-Za-z]+", q.stem))
        span_words = []
        if ok_order and pos:
            sw = re.findall(r"[A-Za-z][\w'-]*", snt)
            span_words = [w for w in sw[1:] if w[:1].isupper() and w.lower() not in qwords and w.lower() not in STOP]
        if MODAL.search(snt) or NEGATE.search(snt):
            # "Apollo 13 was intended to land on the Moon, but ... aborted": the sentence does not assert it
            if MODAL.search(snt) and NEGATE.search(snt) or re.search(r"\b(failed to|never)\b", snt, re.I):
                return {"answer": f'No according to "{snt}" [{cite(best[2])}]', "refused": False, "confidence": 0.7,
                        "citations": [cite(best[2])], "route": "yesno-modality"}
            return refuse("yesno", "support sentence is modal or negated")
        if ok_order and pos and pos[-1] - pos[0] <= len(st) + 3 and lead_ok and not span_words:
            return {"answer": f'Yes according to "{snt}" [{cite(best[2])}]', "refused": False, "confidence": 0.75,
                    "citations": [cite(best[2])], "route": "yesno-support"}
    return refuse("yesno", "no decisive evidence", 0.0)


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
        return {"answer": f'Yes according to "{sent}" [{cite(h)}]', "refused": False, "confidence": c, "citations": [cite(h)], "route": route}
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
                    return {"answer": f'Yes according to {top.text}: "{sent}" [{cite(h)}]; "{ss[0]}" [{cite(hh)}]', "refused": False,
                            "confidence": c, "citations": [cite(h), cite(hh)], "route": route}
        if F.cand_key(x) in F.cand_key(sent):
            return refuse(route, "ambiguous place", conf)
    if not xs and conf >= rank.threshold("yesno_no", 0.75):
        return {"answer": f'No, the evidence points to {top.text}: "{sent}" [{cite(h)}]', "refused": False,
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


def resolve_entity(name):
    """Article for a named thing: exact title, else a lead passage whose title contains the name."""
    art = find_article(name)
    if art:
        return art
    W = search.wiki()
    key = F.cand_key(name)
    if not key or len(key.split()) < 2:
        return None  # a bare surname or single word is too ambiguous to resolve by search
    found = []
    for h in W.search(" ".join(f"{w}^2" for w in content(name)), k=30, must=" ".join(content(name))):
        tk = F.cand_key(h["t"])
        if h.get("i") == 0 and (f" {key} " in f" {tk} ") and not re.search(r"\b(list|discography|bibliography|filmography|works|legacy|family|house|cultural|in popular culture)\b", tk):
            arts = W.title(h["t"])
            size = max((a["end"] - a["first"] for a in arts), default=0)
            if arts and all(f[1]["aid"] != arts[0]["aid"] for f in found):
                found.append((size, max(arts, key=lambda a: a["end"] - a["first"])))
    found.sort(key=lambda x: -x[0])
    if not found or (len(found) > 1 and found[1][0] * 2 > found[0][0]):
        return None  # ambiguous: several articles could be meant
    return found[0][1]


def life_dates(name):
    """(birth, death, hit, sentence) from the subject article's lead: '(12 March 1879 – 18 April 1955)'."""
    art = resolve_entity(name)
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
    art = resolve_entity(name)
    W = search.wiki()
    if not art:
        return None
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
            if re.search(r"\((?:" + pats + r")\w* \d{4}\)", s) and not s.lower().startswith(("it ", F.cand_key(name).split()[0])):
                continue  # "(founded 1546)" about some other thing in the sentence
            m = re.search(r"\b(?:" + pats + r")\w*\b[^.;()]{0,40}?\b(?:in|on)\s+" + DATE_FULL, s, re.I)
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
    try:
        r2 = C2.solve(sys.modules[__name__], q)
    except Exception as e:
        r2 = refuse("compute2", f"error: {type(e).__name__}: {e}")
    if r2 is not None:
        return r2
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
    if re.search(r"\blived (longer|shorter|the longest|the shortest)\b|\blonger life\b|\bolder when (they|he|she) died\b", tl):
        la, lb = life_dates(a), life_dates(b)
        if not (la and lb and la[1] and lb[1]):
            return refuse("compute", "missing a lifespan")
        age_a, age_b = _years_between(la[0], la[1]), _years_between(lb[0], lb[1])
        if age_a == age_b:
            return refuse("compute", "same age at death to the year")
        longer = re.search(r"longer|longest|older", tl) is not None
        pick = (a if age_a > age_b else b) if longer else (a if age_a < age_b else b)
        facts = (f'{a}: {_fmt(la[0])} – {_fmt(la[1])}, about {age_a} years ("{la[3][:160]}" [{cite(la[2])}]); '
                 f'{b}: {_fmt(lb[0])} – {_fmt(lb[1])}, about {age_b} years ("{lb[3][:160]}" [{cite(lb[2])}])')
        return {"answer": f"{pick}. {facts}", "refused": False, "confidence": 0.85, "citations": [cite(la[2]), cite(lb[2])],
                "route": "compute-lifespan"}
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
        return {"answer": f"{'Yes' if yes else 'No'} according to these facts: {facts}", "refused": False, "confidence": conf, "citations": cits, "route": "compute-order"}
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
        res["answer"] += f" [{cite(best[1])}]"
        res["support"] = best[2]
    if not always and (conf < rank.threshold("choice", 0.6) or best[1] is None):
        r = refuse("choice", "options not separated by evidence", conf)
        r["best_guess"] = res["answer"]
        r["scores"] = res["scores"]
        return r
    return res


# ------------------------------------------------------------------ entry
_COMMON = None


def common_words():
    """Lower-case dictionary words (a proper noun appears there only capitalised)."""
    global _COMMON
    if _COMMON is None:
        _COMMON = set()
        try:
            for l in open("/usr/share/dict/american-english", encoding="utf8", errors="ignore"):
                w = l.strip()
                if w and w.islower():
                    _COMMON.add(w.replace("'s", ""))
        except OSError:
            pass
    return _COMMON


def truecase(question):
    """Lower-case questions ("who wrote he ain't heavy he's my brother lyrics") get the capitals that the
    entity extraction relies on, from Wikipedia titles: multi-word spans that are titles, and single words
    whose article is a person, place, organisation or work."""
    body = question.strip()
    if re.search(r"[A-Z]", body[1:]) or not body:
        return question
    W = search.wiki()
    toks = body.rstrip("?").split()
    out = list(toks)
    i = 0
    while i < len(toks):
        done = False
        for n in (5, 4, 3, 2):
            if i + n > len(toks):
                continue
            span = " ".join(toks[i:i + n])
            if span.split()[0] in STOP and n > 1:
                continue
            arts = [a for a in W.title(span) if a["end"] - a["first"] >= 5]
            if arts:
                t = max(arts, key=lambda a: a["end"] - a["first"])["t"].split(" (")[0]
                if len(t.split()) == n and t.lower() == span.lower():
                    out[i:i + n] = t.split()
                    i += n
                    done = True
                    break
        if done:
            continue
        w = toks[i]
        if w not in STOP and len(w) > 2 and w.isalpha() and w not in common_words():
            ty = F.lookup_types([w])[0]
            if ty in ("PERSON", "PLACE", "ORG", "WORK"):
                out[i] = w[:1].upper() + w[1:]
        i += 1
    res = " ".join(out)
    res = res[:1].upper() + res[1:]
    return res + ("?" if not res.endswith("?") else "")


def answer(question, options=None):
    lower = 0.0 if re.search(r"[A-Z]", question.strip()[1:]) else 1.0
    from . import style as ST
    qstyle = ST.prob(question, rank.model())
    question = truecase(question)
    q = classify(question)
    q._lower = lower
    q._style = qstyle
    if options:
        q.options = list(options)
        q.qclass = "choice"
    if q.qclass != "choice" and arithmetic(q.stem):
        q.qclass = "compute"
    elif re.search(r"\b(sum|total|average|mean|product|difference|remainder)\s+of\b|\bminus\b|\bplus\b|\bdivided by\b|\bmultiplied by\b|\btimes\b", q.stem, re.I) \
            and not re.search(r"\d", q.stem):
        # arithmetic over values that are not in the question (e.g. from an earlier tool result) is not ours to answer
        r = refuse("compute", "arithmetic over values not given in the question")
        r["qclass"], r["atype"] = "compute", q.atype
        return r
    try:
        if q.qclass == "compute":
            r = compute(q)  # no factoid fallback: it returned date fragments instead of computing
        elif q.qclass == "definition":
            r = definition(q)
        elif q.qclass == "explanation":
            r = explanation(q)
        elif q.qclass == "howto":
            r = howto(q)
        elif q.qclass == "yesno":
            r = yesno(q)
        elif q.qclass == "choice":
            r = choice(q)
        else:
            r = None
            if re.search(r"\bhow (many years|long|old)\b|\bcame first\b|\bborn first\b", q.stem, re.I):
                try:
                    r = C2.solve(sys.modules[__name__], q)
                except Exception:
                    r = None
                if r is not None and r["refused"]:
                    r = None
            if r is None:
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
               "citations": r["citations"], "support": r.get("support", ""), "route": r.get("route"), "qclass": r.get("qclass")}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
