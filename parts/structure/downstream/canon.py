"""Frames -> canonical wording, for wording-bound consumers (the maths formaliser).

Each narrative sentence whose only quantity is carried by one recognised frame is
rewritten from the frame ("Kim was handed 3 apples by Jo" -> "Jo gave 3 apples to Kim.");
every other sentence (comparisons, rates, several quantities, unknown verbs) stays as
written, as does the question."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct.pipeline import parse
from nnstruct.roles import Tree, frames_from_trees, MONEY_WORDS

PAST = {"buy": "bought", "get": "got", "receive": "received", "find": "found", "earn": "earned", "collect": "collected",
        "pick": "picked", "catch": "caught", "win": "won", "make": "made", "bake": "baked", "grow": "grew",
        "add": "added", "save": "saved", "gain": "gained", "borrow": "borrowed", "take": "took", "plant": "planted",
        "harvest": "harvested", "bring": "brought", "eat": "ate", "sell": "sold", "spend": "spent", "use": "used",
        "lose": "lost", "donate": "donated", "drink": "drank", "break": "broke", "pay": "paid", "throw": "threw",
        "drop": "dropped", "give": "gave", "hand": "handed", "pass": "passed", "lend": "lent", "send": "sent",
        "mail": "mailed", "deliver": "delivered", "have": "had", "purchase": "bought", "obtain": "got",
        "acquire": "got", "gather": "collected", "consume": "ate", "devour": "ate", "misplace": "lost",
        "present": "gave", "award": "gave", "offer": "gave", "donate": "donated", "feed": "fed", "share": "shared"}
GAINV = {"buy", "get", "receive", "find", "earn", "collect", "pick", "catch", "win", "make", "bake", "grow", "add",
         "save", "gain", "borrow", "take", "plant", "harvest", "bring", "purchase", "obtain", "acquire", "gather"}
LOSEV = {"eat", "sell", "spend", "use", "lose", "donate", "drink", "break", "drop", "consume", "devour", "misplace",
         "throw"}
GIVEV = {"give", "hand", "pass", "lend", "send", "mail", "deliver", "present", "award", "offer", "donate", "feed", "pay",
         "sell", "share"}
HAVEV = {"have", "own", "possess", "hold", "keep", "contain"}
SKIP = re.compile(r"\b(than|as many|as much|times|twice|half|each|per|every|apiece|%|percent|more|fewer|less|left|rest|remaining|some|all)\b", re.I)


def _surface(T, f, keep_det=False):
    if f is None:
        return None
    if f.get("sent") is None or f.get("i") is None:
        return f.get("head")
    w = T[f["i"]] if f.get("sent") == T.w[0].sent else None
    if w is None or w.upos == "PRON":
        h = f.get("head") or ""
        if f.get("num") not in (None, 1) and h and not h[0].isupper() and not h.endswith("s"):
            h = h[:-1] + "ies" if h.endswith("y") and h[-2:-1] not in "aeiou" else (h + "es" if h.endswith(("ch", "sh", "x")) else h + "s")
        return h
    if w.upos == "PROPN":
        return f.get("head")
    drop = set()
    for c in T.children(w.i):
        if (c.deprel == "det" and not keep_det) or c.deprel in ("nummod", "nummod:gov", "punct") or c.deprel.startswith("acl"):
            drop |= set(T.subtree(c.i))
    return re.sub(r" (?=['’]s\b)", "", " ".join(T[k].form for k in T.subtree(w.i) if k not in drop))


def _num(v):
    return str(int(v)) if float(v) == int(v) else str(v)


def pres(v):
    irr = {"have": "has", "do": "does", "go": "goes"}
    if v in irr:
        return irr[v]
    if v.endswith(("s", "sh", "ch", "x", "z")):
        return v + "es"
    if v.endswith("y") and v[-2:-1] not in "aeiou":
        return v[:-1] + "ies"
    return v + "s"


def realise(T, fr, past):
    ro = fr["roles"]
    base = fr["pred"].split()[0]
    ag, rc, th, am = ro.get("agent"), ro.get("recipient"), ro.get("theme"), ro.get("amount")
    if ag is None:
        return None
    A = _surface(T, ag, keep_det=True)
    A = A[0].upper() + A[1:] if A else A
    if th is not None and th.get("num") is not None:
        obj = "%s %s" % (_num(th["num"]), _surface(T, th))
    elif am is not None and am.get("num") is not None and th is None:
        aw = T[am["i"]] if am.get("sent") == T.w[0].sent and am.get("i") else None
        if aw is None:
            return None
        sub = [T[k] for k in T.subtree(aw.i)]
        if len([x for x in sub if x.upos == "NUM"]) != 1:
            return None
        obj = " ".join(x.form for x in sub if x.upos != "DET")
        obj = re.sub(r"\$ (\d)", r"$\1", obj)
    else:
        return None
    if base in HAVEV and rc is None:
        return "%s %s %s." % (A, "had" if past else "has", obj)
    if rc is not None and base in GIVEV | GAINV | {"receive", "get"}:
        vb = base if base in GIVEV else "give"
        v = PAST.get(vb, "gave") if past else pres(vb)
        return "%s %s %s to %s." % (A, v, obj, _surface(T, rc))
    if base in GAINV | LOSEV and rc is None:
        if base not in PAST:
            return None
        v = PAST[base] if past else pres(base)
        return "%s %s %s." % (A, v, obj)
    return None


def covered(T, fr):
    """True when every content word of the sentence belongs to the frame: the predicate (with
    its auxiliaries, particle, negation) and the role fillers we realise. Anything else
    (rates like 'an hour', clauses, extra phrases) means the rewrite would lose meaning."""
    ok = {fr["i"]}
    for c in T.children(fr["i"]):
        if c.deprel in ("aux", "aux:pass", "compound:prt", "punct", "cop", "mark", "cc", "advmod") and c.form.lower() not in ("each", "per", "every", "then", "later", "also", "now"):
            ok |= set(T.subtree(c.i)) if c.deprel != "advmod" else {c.i}
    for r in ("agent", "recipient", "theme", "amount"):
        f = fr["roles"].get(r)
        if f and f.get("sent") == T.w[0].sent and f.get("i"):
            ok |= set(T.subtree(f["i"]))
            h = T[f["i"]]
            # the preposition or by-phrase head of the filler
            if h.head and T[h.head].deprel.startswith(("obl", "nmod")):
                ok.add(h.head)
            for c in T.children(h.i):
                if c.deprel == "case":
                    ok.add(c.i)
    for w in T.w:
        if w.i in ok or w.upos in ("PUNCT", "DET", "CCONJ"):
            continue
        # a case marker under a covered filler is fine
        if w.deprel == "case" and w.head in ok:
            continue
        return False
    for w in T.w:   # no clause or rate inside the fillers either
        if w.i in ok and w.deprel in ("acl", "acl:relcl", "advcl", "ccomp", "xcomp", "conj", "nmod:npmod", "nmod:tmod", "obl:npmod", "obl:tmod"):
            return False
    return True


def canonical(text):
    """Rewrite what frames can say plainly; keep the rest. Returns (text, n rewritten)."""
    text = re.sub(r"\s+", " ", text.strip())
    P = parse(text, repair=True)
    trees = [Tree(x) for x in P if x]
    frames = frames_from_trees(trees)
    out, n = [], 0
    for T in trees:
        a, b = T.w[0].start, T.w[-1].end
        s = text[a:b]
        k = T.w[0].sent
        if s.endswith("?") or SKIP.search(s):
            out.append(s); continue
        fs = [f for f in frames if f["sent"] == k and ((f["roles"].get("theme") or {}).get("num") is not None
              or (f["roles"].get("amount") or {}).get("num") is not None)]
        nums = [w for w in T.w if w.upos == "NUM"]
        if len(fs) != 1 or len(nums) != 1 or fs[0]["neg"]:
            out.append(s); continue
        past = any(w.xpos == "VBD" for w in T.w) or any(w.xpos == "VBN" and w.deprel == "root" for w in T.w)
        if not covered(T, fs[0]):
            out.append(s); continue
        r = realise(T, fs[0], past)
        if r is None:
            out.append(s); continue
        out.append(r); n += 1
    return " ".join(out), n
