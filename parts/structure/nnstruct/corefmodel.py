"""Learned coreference: a mention-ranking averaged perceptron trained on the entity annotation of
UD GUM (the Entity field in MISC, CoNLL-2012 bracket format; GUM is CC BY-NC-SA, so the weights are
non-commercial and the EWT-only model set keeps the rule-based resolver in roles.coref).

Mentions are nominal heads in our own trees (nouns, names, pronouns, numerals heading a partitive).
For each mention the model scores every earlier mention in the last few sentences and a "new entity"
option, and links the mention to the best. Training aligns our mention heads with GUM's gold
mentions by their head token (the minspan field), on gold trees of GUM train; evaluation on GUM dev
uses predicted trees.

chains(trees) -> {(sent, i): entity number}; antecedent(trees) -> {(sent, i): (sent, i) of antecedent}
"""
import json
import os
import re

from .config import models_dir

PRON = {"he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself", "they", "them",
        "their", "theirs", "themselves", "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
        "you", "your", "yours", "yourself", "yourselves", "this", "that", "these", "those", "one", "ones"}
MALE = {"he", "him", "his", "himself"}
FEMALE = {"she", "her", "hers", "herself"}
PLUR = {"they", "them", "their", "theirs", "themselves", "we", "us", "our", "ours", "these", "those"}
NEUT = {"it", "its", "itself", "this", "that"}
FIRST = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"}
SECOND = {"you", "your", "yours", "yourself", "yourselves"}
WINDOW = 4
_W = [None]


def _path():
    return os.path.join(models_dir(), "coref.json")


def weights():
    if _W[0] is None:
        p = _path()
        _W[0] = json.load(open(p)) if os.path.exists(p) and not os.environ.get("NNSTRUCT_NOCOREFMODEL") else {}
    return _W[0]


def mentions(T):
    """Mention heads of a tree: [(i, kind)] with kind pron/name/def/indef/bare/poss/num."""
    out = []
    for w in T.w:
        low = w.form.lower()
        if w.upos == "PRON":
            if w.deprel in ("expl",) or low in ("who", "whom", "which", "that", "what", "whose") and w.deprel != "nsubj" and T.child(w.i, "cop") is None:
                continue
            if low in ("who", "which", "that", "what", "whose", "whom"):
                continue
            out.append((w.i, "pron"))
        elif w.upos == "PROPN" and w.deprel not in ("flat", "compound", "flat:name"):
            out.append((w.i, "name"))
        elif w.upos == "NOUN" and w.deprel not in ("compound",):
            dets = [c.form.lower() for c in T.children(w.i) if c.deprel in ("det", "det:poss", "nmod:poss")]
            if any(c.deprel.startswith("nmod:poss") for c in T.children(w.i)):
                k = "poss"
            elif any(d in ("the", "this", "that", "these", "those") for d in dets):
                k = "def"
            elif any(d in ("a", "an", "some", "any", "another") for d in dets):
                k = "indef"
            else:
                k = "bare"
            out.append((w.i, k))
        elif w.upos == "NUM" and any(c.deprel.startswith("nmod") for c in T.children(w.i)):
            out.append((w.i, "num"))
    return out


def _info(T, i, kind):
    from .roles import noun_cats, is_animate
    w = T[i]
    low = w.form.lower()
    cats = noun_cats(w) if w.upos in ("NOUN", "PROPN") else set()
    gender = "m" if low in MALE else "f" if low in FEMALE else "n" if low in NEUT else "p" if low in PLUR else "?"
    plural = w.xpos in ("NNS", "NNPS") or low in PLUR
    anim = low in MALE | FEMALE | FIRST | SECOND or (w.upos in ("NOUN", "PROPN") and is_animate(T, i))
    name = " ".join([w.form] + [c.form for c in T.children(i) if c.deprel in ("flat", "flat:name")]).lower() if w.upos == "PROPN" else None
    from .roles import _gov_verb
    gv = _gov_verb(T, i) if w.deprel not in ("nsubj", "nsubj:pass") else (w.head or None)
    return {"head_of": w.head, "gov": (w.sent, gv) if gv else None, "subj": w.deprel in ("nsubj", "nsubj:pass"),
            "refl": low.endswith("self") or low.endswith("selves"), "poss": w.deprel.startswith("nmod:poss"),
            "i": i, "sent": w.sent, "kind": kind, "low": low, "lemma": w.lemma.lower(), "upos": w.upos, "rel": w.deprel,
            "plural": plural, "anim": anim, "gender": gender, "name": name,
            "person": "1" if low in FIRST else "2" if low in SECOND else "3",
            "cat": "person" if "person" in cats else "place" if cats & {"location", "structure"} else "org" if "organization" in cats else "thing"}


def _b(x, cuts):
    for k, c in enumerate(cuts):
        if x <= c:
            return str(k)
    return str(len(cuts))


def pair_features(m, a, dm, ds):
    """Features for linking mention m to earlier mention a (dm = mentions between, ds = sentences between)."""
    f = ["b", "mk=%s|ak=%s" % (m["kind"], a["kind"]), "ds=" + _b(ds, (0, 1, 2)), "dm=" + _b(dm, (0, 1, 2, 4, 8)),
         "mk|ds=%s|%s" % (m["kind"], _b(ds, (0, 1, 2))), "mk|dm=%s|%s" % (m["kind"], _b(dm, (0, 1, 3, 6))),
         "arel=" + a["rel"].split(":")[0], "mk|arel=%s|%s" % (m["kind"], a["rel"].split(":")[0]),
         "mrel|arel=%s|%s" % (m["rel"].split(":")[0], a["rel"].split(":")[0])]
    same_lemma = m["lemma"] == a["lemma"]
    f.append("lemma=%d|mk=%s" % (same_lemma, m["kind"]))
    f.append("lemma=%d|mk=%s|ak=%s" % (same_lemma, m["kind"], a["kind"]))
    if m["name"] and a["name"]:
        f.append("name_overlap=%d" % bool(set(m["name"].split()) & set(a["name"].split())))
    if m["kind"] == "pron":
        g = m["gender"]
        if a["kind"] == "pron":
            f.append("pp=%s|%s" % (m["low"], a["low"]))
            f.append("pron_same=%d" % (m["low"] == a["low"] or (m["gender"] == a["gender"] and m["gender"] != "?")))
        else:
            f.append("pg=%s|acat=%s" % (g, a["cat"]))
            f.append("pg=%s|aanim=%d" % (g, a["anim"]))
            f.append("pg=%s|apl=%d" % (g, a["plural"]))
            f.append("pper=%s|acat=%s" % (m["person"], a["cat"]))
        f.append("pform=%s|ak=%s|ds=%s" % (m["low"], a["kind"], _b(ds, (0, 1))))
    else:
        f.append("num=%d|%d" % (m["plural"], a["plural"]))
        f.append("cat=%s|%s" % (m["cat"], a["cat"]))
        f.append("anim=%d|%d" % (m["anim"], a["anim"]))
    if a["sent"] == m["sent"]:
        f.append("same_sent|mrel=%s|arel=%s" % (m["rel"].split(":")[0], a["rel"].split(":")[0]))
    return f


def new_features(m, first_of_lemma):
    return ["NEW", "NEW|mk=" + m["kind"], "NEW|low=" + (m["low"] if m["kind"] == "pron" else m["kind"]),
            "NEW|seen_lemma=%d" % (not first_of_lemma), "NEW|rel=" + m["rel"].split(":")[0], "NEW|cat=" + m["cat"]]


def doc_mentions(trees):
    out = []
    for T in trees:
        for i, kind in mentions(T):
            out.append(_info(T, i, kind))
    return out


OVERRIDE = {}      # (sent, i) of a mention -> (sent, i) of the antecedent to use instead (set by the passage beam)


def decide(ms, W, gold=None, update=None, alts=None):
    """Greedy left-to-right ranking. Returns antecedent index (or None) per mention.
    With gold (entity per mention or None) and update, performs perceptron updates."""
    ante = []
    ent = []
    seen_lemmas = set()
    for k, m in enumerate(ms):
        # binding: a plain object pronoun can't be the subject of its own verb
        banned = set()
        if gold is None and m["kind"] == "pron" and not m["refl"] and not m["subj"] and not m["poss"] and m["gov"]:
            for j in range(k - 1, -1, -1):
                if ms[j]["sent"] != m["sent"]:
                    break
                if ms[j]["subj"] and ms[j]["gov"] == m["gov"]:
                    banned.add(ent[j])
        # "his brother" is not the person "his" refers to
        if gold is None and m["kind"] == "poss":
            for j in range(k - 1, -1, -1):
                if ms[j]["sent"] != m["sent"]:
                    break
                if ms[j]["poss"] and ms[j].get("head_of") == m["i"]:
                    banned.add(ent[j])
        cands = []
        for j in range(k - 1, -1, -1):
            a = ms[j]
            ds = m["sent"] - a["sent"]
            if ds > WINDOW:
                break
            if ent[j] in banned:
                continue
            cands.append((j, pair_features(m, a, k - j - 1, ds)))
        nf = new_features(m, m["lemma"] not in seen_lemmas)
        seen_lemmas.add(m["lemma"])
        sc_new = sum(W.get(f, 0.0) for f in nf)
        best, bs, bf = None, sc_new, nf
        scored = []
        for j, fs in cands:
            s = sum(W.get(f, 0.0) for f in fs)
            scored.append((s, j))
            if s > bs:
                best, bs, bf = j, s, fs
        if alts is not None and m["kind"] == "pron":
            # the best-scoring mention of each distinct earlier entity, for the passage beam
            per_ent = {}
            for s_, j in scored:
                e_ = ent[j]
                if e_ not in per_ent or s_ > per_ent[e_][0]:
                    per_ent[e_] = (s_, j)
            alts[k] = sorted(per_ent.values(), reverse=True)[:4]
        key = (m["sent"], m["i"])
        if gold is None and key in OVERRIDE:
            want = OVERRIDE[key]
            for j, fs in cands:
                if (ms[j]["sent"], ms[j]["i"]) == want:
                    best, bf = j, fs
                    break
        if gold is not None and update is not None:
            g = gold[k]
            good = [(j, fs) for j, fs in cands if g is not None and gold[j] == g]
            if good:
                gj, gfs = max(good, key=lambda x: sum(W.get(f, 0.0) for f in x[1]))
                ok = best is not None and gold[best] == g
                if not ok:
                    update(gfs, 1.0); update(bf, -1.0)
            else:
                if best is not None:
                    update(nf, 1.0); update(bf, -1.0)
        ante.append(best)
        ent.append(ent[best] if best is not None else k)
    return ante


def antecedents(trees):
    """{(sent, i): (sent, i)} for mentions the model links to an earlier mention."""
    W = weights()
    if not W:
        return None
    ms = doc_mentions(trees)
    ante = decide(ms, W)
    return {(m["sent"], m["i"]): (ms[j]["sent"], ms[j]["i"]) for m, j in zip(ms, ante) if j is not None}


def pronoun_choices(trees):
    """For each pronoun: [(score, antecedent key)] for the best mention of up to four distinct earlier
    entities, best first. Empty without model weights."""
    W = weights()
    if not W:
        return {}
    ms = doc_mentions(trees)
    alts = {}
    decide(ms, W, alts=alts)
    return {(ms[k]["sent"], ms[k]["i"]): [(s_, (ms[j]["sent"], ms[j]["i"])) for s_, j in v] for k, v in alts.items()}


REST = {"rest", "remainder", "other", "others", "each", "both", "all", "half", "some", "none", "most", "many", "few",
        "several", "majority", "third", "quarter", "fifth", "part", "remaining", "leftover", "one"}


NOT_KIND = {"more", "many", "few", "other", "remaining", "extra", "several", "same", "different", "new", "total", "whole",
            "last", "first", "next", "left", "own", "additional", "only", "fewer", "much", "such", "equal", "entire"}


def _kind_mod(T, i):
    for c in T.children(i):
        if c.deprel == "amod" and c.upos == "ADJ" and c.lemma.lower() not in NOT_KIND:
            return c.lemma.lower()
        if c.deprel == "compound" and c.upos == "NOUN":
            return c.lemma.lower()
    return None


def passage_links(trees, a):
    """Links for story passages, added to the model's: quantity words that point to a set ("the rest",
    "each of them", "3 of her friends", "half of the cookies") join the set they are part of, and a
    noun repeated later ("apples" ... "the apples" ... "5 apples") joins its earlier mention, since a
    story tracks one entity per kind of counted thing."""
    a = dict(a)
    last_by_lemma = {}
    last_name = {}
    recent_plural = []
    animate = set()
    from .roles import is_animate
    for T in trees:
        for i, kind in mentions(T):
            w = T[i]
            key = (w.sent, i)
            low = w.form.lower()
            lem = w.lemma.lower()
            of = [c for c in T.children(i) if c.deprel.startswith("nmod") and
                  any(g.form.lower() == "of" for g in T.children(c.i))]
            if of and (w.upos == "NUM" or lem in REST or w.upos == "PRON" and low in REST):
                a[key] = (w.sent, of[0].i)        # the part points to its whole; the whole is linked in turn
            elif lem in REST and recent_plural:
                # "the rest" points to the set last counted, "the others"/"both" to the people last counted
                people = [k2 for k2 in recent_plural if k2 in animate]
                things = [k2 for k2 in recent_plural if k2 not in animate]
                if lem in ("other", "others", "both", "each", "all") and people:
                    a[key] = people[-1]
                elif things:
                    a[key] = things[-1]
                else:
                    a[key] = recent_plural[-1]
            elif w.upos == "NOUN" and key not in a:
                mod = _kind_mod(T, i)
                if (lem, mod) in last_by_lemma:
                    a[key] = last_by_lemma[(lem, mod)]
                elif mod is None:
                    variants = [k2 for k2 in last_by_lemma if k2[0] == lem]
                    if len(variants) == 1:
                        a[key] = last_by_lemma[variants[0]]
            elif w.upos == "NOUN" and key in a and _kind_mod(T, i) is not None:
                # the model linked "4 blue pens" to "6 red pens": different kinds stay apart
                mod = _kind_mod(T, i)
                if (lem, mod) not in last_by_lemma:
                    a.pop(key)
                else:
                    a[key] = last_by_lemma[(lem, mod)]
            if w.upos == "PROPN":
                nm = w.form.lower()
                if nm in last_name and key not in a:
                    a[key] = last_name[nm]          # the same name again (the rule-only path has no name links)
                last_name[nm] = key
            if w.upos == "NOUN" and lem not in REST:
                last_by_lemma[(lem, _kind_mod(T, i))] = key
                if (w.xpos == "NNS" or any(c.upos == "NUM" for c in T.children(i))) and \
                        w.deprel.split(":")[0] not in ("nmod", "obl", "iobj"):
                    recent_plural.append(key)      # sets that were counted, not receivers ("to each of the students")
                    try:
                        if is_animate(T, i):
                            animate.add(key)
                    except Exception:
                        pass
    return a


def rule_antecedents(trees):
    """Pronoun links from the rule-based resolver (roles.coref_rules), for model sets without coref.json
    (the EWT-only, commercially usable set)."""
    from .roles import coref_rules
    out = {}
    for key, f in coref_rules(trees).items():
        if f and f.get("sent") is not None and f.get("i"):
            out[key] = (f["sent"], f["i"])
    return out


def chains(trees, passage=False):
    a = antecedents(trees)
    if a is None:
        if not passage:
            return None
        a = rule_antecedents(trees)
    if passage:
        a = passage_links(trees, a)
    # resolve links that point forward or to non-mentions by following to the earliest mention
    order = {}
    for T in trees:
        for i, _ in mentions(T):
            order[(T.w[0].sent, i)] = len(order)
    for k in sorted(a, key=lambda x: order.get(x, 0)):
        tgt = a[k]
        if tgt not in order:
            a.pop(k); continue
        if order[tgt] > order.get(k, -1):
            # the whole comes after the part ("3 of her friends"): use the whole's own antecedent if it has one,
            # otherwise let the whole point back to the part
            t2 = a.get(tgt)
            if t2 is not None and order.get(t2, 1e9) < order[k]:
                a[k] = t2
            else:
                a.pop(k)
                a[tgt] = k
    ent, n = {}, 0
    for T in trees:
        for i, _ in mentions(T):
            key = (T.w[0].sent, i)
            if key in a and a[key] in ent and order.get(a[key], 1e9) < order[key]:
                ent[key] = ent[a[key]]
            else:
                n += 1
                ent[key] = n
    return ent


# ---------------------------------------------------------------- GUM gold
def gum_entities(sent):
    """[(entity id, start, end, head token)] 1-based word indices, from the Entity field."""
    out, stack = [], []
    for k, misc in enumerate(sent.misc):
        m = re.search(r"Entity=([^|]+)", misc or "")
        if not m:
            continue
        s = m.group(1)
        for tok in re.findall(r"\(\d+-[^()]*\)?|\d+\)", s):
            if tok.startswith("("):
                parts = tok.strip("()").split("-")
                eid = parts[0]
                minspan = parts[5] if len(parts) > 5 else "1"
                try:
                    heads = [int(x) for x in minspan.split(",") if x.isdigit()]
                except ValueError:
                    heads = [1]
                if tok.endswith(")"):
                    out.append((eid, k + 1, k + 1, heads))
                else:
                    stack.append((eid, k + 1, heads))
            else:
                eid = tok.rstrip(")")
                for j in range(len(stack) - 1, -1, -1):
                    if stack[j][0] == eid:
                        _, st, heads = stack.pop(j)
                        out.append((eid, st, k + 1, heads))
                        break
    return out


def gold_entity_of(sent, gm, i):
    """Entity id whose mention has word i as its head (by minspan, or the span's syntactic head)."""
    best = None
    for eid, st, en, heads in gm:
        if not (st <= i <= en):
            continue
        hs = [st + h - 1 for h in heads] if heads else []
        if i in hs:
            if best is None or en - st < best[0]:
                best = (en - st, eid)
        else:
            # the span's syntactic head: the word whose head lies outside the span
            sh = [k for k in range(st, en + 1) if not (st <= sent.head[k - 1] <= en)]
            if sh and sh[0] == i and (best is None or en - st < best[0]):
                best = (en - st, eid)
    return best[1] if best else None
