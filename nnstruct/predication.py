"""Frames that don't come from verbs: copulas, existentials, predicate adjectives, relational nouns
and arithmetic operations.

  "What is the capital of France?"      be(theme capital, attribute what)  +  capital(theme France, attribute what?)
  "Who is the author of Hamlet?"        author(theme Hamlet, attribute who?)
  "How many letters are in banana?"     be(theme letter [how many], location banana)
  "There are 5 apples in the basket."   exist(theme apple 5, location basket)
  "The box is heavy."                   be(theme box, attribute heavy)
  "What is 7 times 8?"                  operation times(operands 7, 8; value what?)
  "the sum of the numbers"              operation sum(operands number)
  "the number of things Fred carries"   operation count(operands thing; restriction: the carry frame)

Event names: "be", "exist", "relation" (pred = the relational noun), "operation" (pred = the operation).
The asked-for role carries "wh": True, as in verb frames.
"""
from .roles import mention, prep_of, NEG_WORDS

OPERATIONS = {"sum": "sum", "total": "sum", "difference": "difference", "product": "product", "quotient": "quotient",
              "average": "average", "mean": "average", "ratio": "ratio", "remainder": "remainder", "square": "square",
              "cube": "cube", "root": "root", "count": "count", "number": "count", "amount": "count", "half": "half",
              "double": "double", "twice": "double", "percentage": "percent", "percent": "percent", "fraction": "fraction",
              "maximum": "max", "minimum": "min", "median": "median", "multiple": "multiple", "factor": "factor"}
INFIX = {"times": "product", "plus": "sum", "minus": "difference", "divided": "quotient", "multiplied": "product",
         "over": "quotient", "x": "product", "×": "product", "+": "sum", "-": "difference", "*": "product", "/": "quotient"}
RELATIONAL = {"capital", "author", "writer", "president", "leader", "king", "queen", "mother", "father", "son", "daughter",
              "wife", "husband", "brother", "sister", "owner", "founder", "inventor", "director", "composer", "painter",
              "population", "height", "length", "width", "age", "weight", "price", "cost", "value", "name", "color",
              "colour", "size", "area", "speed", "distance", "depth", "temperature", "location", "birthplace", "date",
                "year", "currency", "language", "meaning", "opposite", "synonym", "plural", "answer", "result", "cause",
              "part", "member", "symbol", "unit", "square", "number", "author", "creator", "head", "mayor", "ceo",
              "chairman", "winner", "champion", "headquarters", "home", "origin", "source", "shape", "total", "sum"}


def _frame(event, pred, roles, T, anchor, neg=False, **extra):
    fr = {"event": event, "pred": pred, "vn": None, "roles": {r: f for r, f in roles.items() if f}, "numbers": {},
          "neg": neg, "voice": "active", "quantities": [], "relations": [], "sent": T.w[0].sent, "i": anchor,
          "_dbg": {}, "kind": "predication"}
    for r, f in fr["roles"].items():
        if f.get("num") is not None and r not in ("amount", "operand") and f.get("head"):
            fr["numbers"][str(f["head"]).lower()] = f["num"]
    fr.update(extra)
    return fr


def _operands(T, k, ants):
    """Fillers for the complement(s) of an operation noun: 'of the numbers', 'of 3 and 4', 'between 9 and 4'."""
    out = []
    for c in T.children(k):
        if c.deprel.startswith("nmod") and prep_of(T, c) in ("of", "between", "from", "in"):
            out.append(mention(T, c.i, ants))
            for g in T.children(c.i):
                if g.deprel == "conj":
                    out.append(mention(T, g.i, ants))
    return out


def _value_side(T, k, ants):
    """The other side of a copula around token k (the value an operation or relation equals).
    In a question the parser sometimes misses the copula: then the fronted wh-word is the value."""
    v = _value_side0(T, k, ants)
    if v is None and T.w and T.w[0].form.lower() in ("what", "who", "which", "whom") and T.w[-1].form == "?" and \
            any(x.lemma.lower() == "be" for x in T.w[1:3]):
        v = mention(T, 1, ants)
    return v


def _value_side0(T, k, ants):
    w = T[k]
    if any(c.deprel == "cop" for c in T.children(k)):
        sj = T.child(k, "nsubj")
        return mention(T, sj.i, ants) if sj is not None else None
    if w.deprel in ("nsubj",) and w.head and any(c.deprel == "cop" for c in T.children(w.head)):
        return mention(T, w.head, ants)
    return None


def predication_frames(T, ants):
    out = []
    W = T.w
    for w in W:
        low = w.form.lower()
        # ---- copular clause
        if any(c.deprel == "cop" for c in T.children(w.i)):
            sj = T.child(w.i, "nsubj") or T.child(w.i, "nsubj:outer")
            if sj is None:
                continue
            neg = any(c.form.lower() in NEG_WORDS for c in T.children(w.i))
            p = prep_of(T, w)
            th = mention(T, sj.i, ants)
            if p:
                role = {"in": "location", "at": "location", "on": "location", "inside": "location", "near": "location",
                        "from": "source", "for": "beneficiary", "with": "co-theme", "under": "location",
                        "behind": "location", "above": "location", "between": "location"}.get(p, "attribute")
                out.append(_frame("be", "be", {"theme": th, role: mention(T, w.i, ants)}, T, w.i, neg))
            else:
                at = mention(T, w.i, ants)
                if w.upos == "ADJ" and any(c.form.lower() == "how" for c in T.children(w.i)):
                    at = dict(at); at["wh"] = True; at["head"] = "how " + w.form.lower()   # "How old is Mia?"
                out.append(_frame("be", "be", {"theme": th, "attribute": at}, T, w.i, neg, predicate=w.upos))
        # ---- existential: "there are 5 apples in the basket"
        if w.lemma.lower() == "be" and w.upos in ("VERB", "AUX") and any(c.deprel == "expl" for c in T.children(w.i)):
            sj = T.child(w.i, "nsubj")
            if sj is not None:
                roles = {"theme": mention(T, sj.i, ants)}
                for c in T.children(w.i):
                    if c.deprel.startswith("obl"):
                        p = prep_of(T, c)
                        if p in ("in", "at", "on", "inside", "near", "under"):
                            roles.setdefault("location", mention(T, c.i, ants))
                out.append(_frame("exist", "exist", roles, T, w.i))
        # ---- relational and operation nouns
        if w.upos in ("NOUN",) and (low in OPERATIONS or w.lemma.lower() in OPERATIONS or w.lemma.lower() in RELATIONAL):
            ops = _operands(T, w.i, ants)
            if not ops:
                continue
            val = _value_side(T, w.i, ants)
            name = OPERATIONS.get(w.lemma.lower())
            if name and (w.lemma.lower() not in RELATIONAL or any(o.get("num") is not None or o.get("upos") == "NUM" for o in ops)
                         or w.lemma.lower() in ("sum", "total", "difference", "product", "average", "count", "number")):
                roles = {"value": val}
                for k, o in enumerate(ops):
                    roles["operand%d" % (k + 1)] = o
                # "the number of things Fred is carrying": the restriction is the relative clause's frame
                restr = [c.i for o in ops for c in T.children(o["i"]) if o.get("sent") == w.sent and o.get("i")
                         and c.deprel.startswith("acl")]
                out.append(_frame("operation", name, roles, T, w.i, restriction=restr or None))
            else:
                roles = {"theme": ops[0], "attribute": val}
                out.append(_frame("relation", w.lemma.lower(), roles, T, w.i))
        # ---- infix arithmetic: "7 times 8", "9 minus 4", "8 divided by 2"
        if low in INFIX and w.i > 1:
            left = T[w.i - 1]
            right = None
            for j in range(w.i + 1, min(len(W) + 1, w.i + 3)):
                if T[j].upos == "NUM" or T[j].form.replace(".", "", 1).isdigit():
                    right = T[j]
                    break
            if left.upos == "NUM" and right is not None:
                val = None
                # the copula around the expression: "What is 7 times 8?"
                for k in (right.i, left.i, w.i):
                    val = _value_side(T, k, ants)
                    if val:
                        break
                roles = {"operand1": mention(T, left.i, ants), "operand2": mention(T, right.i, ants), "value": val}
                out.append(_frame("operation", INFIX[low], roles, T, w.i))
    return out
