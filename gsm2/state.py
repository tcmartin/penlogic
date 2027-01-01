"""World state for word problems: who has what, and how each event changes it.

Every number in the story is attached to an owner (a named person, or a possessed noun
such as "her brother"), a thing (the counted noun or money) and an event:
  set       "Ann has 12 apples", "There are 30 chairs"
  gain      "she buys / finds / earns 5 more"
  loss      "she eats / sells / spends / uses 3"
  give      "she gives 4 to Ben"  (owner loses, Ben gains)
  get       "she gets 4 from Ben" (owner gains, Ben loses)
  cmp       "Ben has 3 more / twice as many as Ann"  (refers to another owner)
  rate      "$5 each", "12 per box", "an hour"
Pronouns go to the last person named as a subject. The PenLogic story interpreter's verb
classes (give, take, drop; penlogic/public/verbs.json, read only) seed the lexicon.

Two uses:
  simulate(prob) runs the events and answers stock questions when every number was
  understood (who has how many now, the total, or the difference);
  plan_feats(nd, prob) scores a search plan by whether each number is used the way its
  event says: a loss by the asked-about owner is subtracted, a gain added, a rate
  multiplies the amount of the thing it is "per", a comparison uses the right referent.
"""
import json
import os
import re
from fractions import Fraction

PENLOGIC_VERBS = "/home/trevor/Projects/Research/penlogic/public/verbs.json"
GAIN = {"buys", "bought", "buy", "gets", "got", "get", "receives", "received", "receive", "finds", "found", "find",
        "earns", "earned", "earn", "collects", "collected", "collect", "picks", "picked", "pick", "catches",
        "caught", "catch", "wins", "won", "win", "makes", "made", "bakes", "baked", "grows", "grew", "adds", "added",
        "saves", "saved", "gains", "gained", "borrows", "borrowed", "takes", "took", "grabbed", "inherits",
        "inherited", "adopts", "adopted", "plants", "planted", "harvests", "harvested", "brings", "brought",
        "orders", "ordered", "purchases", "purchased", "deposits", "deposited", "raises", "raised", "scores",
        "scored", "writes", "wrote", "reads", "read", "builds", "built", "prints", "printed"}
LOSS = {"eats", "ate", "eat", "sells", "sold", "sell", "spends", "spent", "spend", "uses", "used", "use", "loses",
        "lost", "lose", "donates", "donated", "donate", "drinks", "drank", "breaks", "broke", "pays", "paid", "pay",
        "throws", "threw", "discards", "discarded", "drops", "dropped", "withdraws", "withdrew", "shares", "shared",
        "returns", "returned", "burns", "burned", "cuts", "removes", "removed", "delivers", "delivered",
        "mails", "mailed", "sends", "sent", "ships", "shipped", "feeds", "fed", "leaves", "left"}
GIVE = {"gives", "gave", "give", "hands", "handed", "passes", "passed", "lends", "lent", "sends", "sent",
        "donates", "donated", "sells", "sold", "pays", "paid", "mails", "mailed", "delivers", "delivered"}
try:
    _v = json.load(open(PENLOGIC_VERBS))
    for w, c in _v.items():
        if c == "give":
            GIVE.add(w); LOSS.add(w)
        elif c == "take":
            GAIN.add(w)
        elif c == "drop":
            LOSS.add(w)
except (OSError, ValueError):
    pass

NOT_NAMES = {"If", "The", "On", "In", "At", "After", "Before", "During", "When", "Then", "How", "What", "She", "He",
             "They", "It", "Each", "Every", "There", "This", "That", "These", "Those", "A", "An", "But", "And", "So",
             "Her", "His", "Their", "Its", "Last", "Next", "Today", "Yesterday", "Tomorrow", "Monday", "Tuesday",
             "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March", "April", "May",
             "June", "July", "August", "September", "October", "November", "December", "One", "Two", "Three",
             "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "For", "With", "All", "Both", "Find",
             "Calculate", "Determine", "Since", "While", "Also", "However", "Now", "Later", "I", "We", "You", "My",
             "Our", "Your", "As", "Of", "To", "From", "By", "Half", "Twice", "Mr", "Mrs", "Ms", "Dr", "Some",
             "Over", "Because", "Once", "Instead", "Including", "Altogether", "Together", "Given", "Let", "Suppose",
             "Twenty", "Thirty", "Forty", "Fifty", "Hundred", "Thousand", "Most", "Many", "Any", "No", "Only"}
PRON = {"he", "she", "they", "him", "her", "them", "his", "their", "i", "we", "me", "us"}
KIN = {"brother", "sister", "mom", "mother", "dad", "father", "friend", "friends", "son", "daughter", "wife",
       "husband", "grandma", "grandmother", "grandpa", "grandfather", "aunt", "uncle", "cousin", "teacher",
       "boss", "neighbor", "parents", "grandparents", "classmate", "classmates", "coach", "store", "shop",
       "bakery", "farmer", "company", "class", "team", "school", "sibling", "siblings", "roommate", "partner"}


def entities(prob):
    """List of (token index, entity key) for every mention, pronouns resolved."""
    toks, low, sent = prob["toks"], prob["low"], prob["sent"]
    out = []
    last_subj = None
    prev_subj = None
    sent_first = {}
    for i, t in enumerate(toks):
        base = re.sub(r"'s?$", "", t)
        key = None
        if base[:1].isupper() and base.isalpha() and base not in NOT_NAMES and len(base) > 1 and not base.isupper():
            if not (i == 0 or sent[i - 1] != sent[i]) or (i + 1 < len(toks) and low[i + 1] in
                                                           ("has", "had", "is", "was", "buys", "bought", "gets", "got", "sold",
                                                            "sells", "gave", "gives", "and", "spent", "spends", "earns",
                                                            "earned", "makes", "made", "wants", "needs", "can", "will",
                                                            "ate", "eats", "collected", "found", "received", "paid", "'s")):
                key = base.lower()
        elif low[i] in KIN and i > 0 and low[i - 1] in ("her", "his", "their", "my", "the", "a"):
            key = low[i].rstrip("s") if low[i] not in ("parents", "grandparents", "siblings") else low[i]
        elif low[i] in PRON and last_subj is not None:
            if low[i] in ("her", "his", "their") and i + 1 < len(low) and low[i + 1] in KIN:
                continue
            key = last_subj
            if low[i] in ("him", "them", "her", "me", "us") and prev_subj is not None and i > 0 and low[i - 1] in GIVE | {"to", "for"}:
                key = prev_subj
        if key is None:
            continue
        out.append((i, key))
        if sent[i] not in sent_first:
            sent_first[sent[i]] = key
        if low[i] not in PRON and key != last_subj:
            prev_subj, last_subj = last_subj, key
    return out


def clause_bounds(prob, a):
    low, sent = prob["low"], prob["sent"]
    s = sent[a]
    lo = a
    while lo > 0 and sent[lo - 1] == s and low[lo - 1] not in (";",) and not (
            low[lo - 1] in ("and", "but", "then", ",") and lo - 2 >= 0 and False):
        lo -= 1
    hi = a
    while hi + 1 < len(low) and sent[hi + 1] == s:
        hi += 1
    return lo, hi


def annotate(prob, lex=None):
    """Give every quantity an owner, event, thing and (for comparisons) a referent.
    lex: optional extra gain / loss verbs (formal2's grown lexicon); cached separately."""
    key = "state" if lex is None else "state_lex"
    if key in prob:
        return prob[key]
    GAIN_, LOSS_ = (GAIN, LOSS) if lex is None else (GAIN | lex["gain"], LOSS | lex["loss"])
    low, sent = prob["low"], prob["sent"]
    ents = entities(prob)
    qstart = prob["qstart"]
    ann = []
    last_owner = None
    for q in prob["quants"]:
        a, b = q["pos"][0], q["pos"][-1]
        s = sent[a]
        before = [(i, k) for i, k in ents if sent[i] == s and i < a]
        after = [(i, k) for i, k in ents if sent[i] == s and b < i <= b + 10]
        # owner: the nearest entity before the number in its clause (stop at ", and" of another subject)
        owner = before[-1][1] if before else None
        if owner is None:
            owner = last_owner
        lo = a
        while lo > 0 and sent[lo - 1] == s and low[lo - 1] not in (",", ";", "and", "but", "then") and a - lo < 8:
            lo -= 1
        prevq = max([qq["pos"][-1] + 1 for qq in prob["quants"] if qq["pos"][-1] < a] + [0])
        win = low[max(lo, prevq, before[-1][0] if before else 0):a]
        if not any(w in GAIN_ or w in LOSS_ for w in win):
            # "He sells the old card for $300": the verb may sit before a comma-free object phrase
            win = low[max(prevq, a - 8, before[-1][0] if before else 0):a]
        right = low[b + 1:b + 10]
        ev = "set"
        other = None
        if q["scalar"] or q["pct"]:
            ev = "mod"
        elif q.get("den"):
            ev = "rate"
        elif any(w in ("more", "less", "fewer", "older", "younger", "longer", "shorter", "taller") for w in right[:3]) and "than" in right[:7]:
            ev = "cmp"
            k = right.index("than")
            other = next((kk for i, kk in after if i > b + 1 + k), None)
        else:
            g = [w for w in win if w in GAIN_]
            l = [w for w in win if w in LOSS_]
            if l and not g:
                ev = "loss"
                if [w for w in win if w in GIVE]:
                    to = re.search(r"\bto ([a-z]+)", " ".join(low[b + 1:b + 8]))
                    if after and (to or low[b + 1:b + 2] == ["to"]):
                        ev, other = "give", after[0][1]
                    elif before and len(before) >= 2 and before[-1][0] > a - 4:
                        # "gave Ben 4": the recipient sits between the verb and the number
                        owner, other = before[-2][1], before[-1][1]
                        ev = "give"
            elif g and not l:
                ev = "gain"
                if re.search(r"\bfrom\b", " ".join(low[b + 1:b + 8])) and after:
                    ev, other = "get", after[0][1]
        # the owner is the subject: the nearest entity before the event verb, not an object after it
        vpos = [i for i in range(max(0, a - 10), a) if sent[i] == s and (low[i] in GAIN_ or low[i] in LOSS_ or low[i] in
                                                                          ("has", "had", "have", "is", "was", "are", "were"))]
        if vpos and ev not in ("give",) and vpos[-1] > 0 and low[vpos[-1] - 1] in ("and", "then") and last_owner is not None:
            owner = last_owner  # "She gave 4 to her friend and bought 6 more": same subject
        elif vpos and ev not in ("give",):
            subj = [k for i, k in before if i < vpos[-1]]
            if subj:
                owner = subj[-1]
            elif not [1 for i, k in before if i < vpos[-1]]:
                owner = last_owner if last_owner is not None else owner
        if a >= qstart:
            ev = "q:" + ev
        ann.append({"owner": owner, "event": ev, "other": other, "thing": q.get("of_noun") or q.get("noun")})
        if owner is not None:
            last_owner = owner
    # entities of the asked clause: after the question word when there is one ("If Raquel has $40, how much do Tom ... have")
    qw = [i for i in range(qstart, len(low)) if low[i] in ("how", "what", "calculate", "find")]
    qfrom = qw[-1] if qw else qstart
    qents = [k for i, k in ents if i >= qfrom] or [k for i, k in ents if i >= qstart]
    prob[key] = {"ann": ann, "qent": qents[-1] if qents else last_owner, "qents": list(dict.fromkeys(qents))}
    return prob[key]


def simulate(prob):
    """Answer a stock question by running the events; None unless every number is used."""
    st = annotate(prob)
    Q = prob["quants"]
    if not 2 <= len(Q) <= 8:
        return None
    qtext = " ".join(prob["low"][prob["qstart"]:])
    stock = {}
    for q, an in zip(Q, st["ann"]):
        ev, own = an["event"], an["owner"]
        if own is None or ev.startswith("q:") or ev in ("mod", "rate"):
            return None
        v = Fraction(q["val"])
        if ev == "set":
            if own in stock:
                return None
            stock[own] = v
        elif ev == "gain":
            if own not in stock:
                return None
            stock[own] += v
        elif ev == "loss":
            if own not in stock:
                return None
            stock[own] -= v
        elif ev in ("give", "get"):
            other = an["other"]
            if own not in stock or other is None:
                return None
            d = v if ev == "get" else -v
            stock[own] += d
            stock[other] = stock.get(other, 0) - d
        elif ev == "cmp":
            ref = an["other"]
            if ref is None or ref not in stock or own in stock:
                return None
            b = q["pos"][-1]
            word = next(w for w in prob["low"][b + 1:b + 4] if w in ("more", "less", "fewer", "older", "younger", "longer", "shorter", "taller"))
            stock[own] = stock[ref] + (v if word in ("more", "older", "longer", "taller") else -v)
        else:
            return None
        if any(x < 0 for x in stock.values()):
            return None
    if re.search(r"\b(each|per|every|percent|average|times|twice|half|halfway|money|rest|cost|worth|value|hours?|minutes?|days?|weeks?)\b", qtext):
        return None
    things = {an["thing"] for an in st["ann"] if an["thing"] and an["thing"] not in ("them", "it", "more")}
    if len(things) != 1:
        return None
    thing = things.pop()
    if thing != (prob.get("target") or {}).get("noun") and not re.search(r"\b%s" % re.escape(thing[:4]), qtext):
        return None
    body = " ".join(prob["low"][:prob["qstart"]])
    if re.search(r"\b(each|per|every|times|twice|half|if|would|could|needs?|wants?|plans?|instead|rest|remaining|kept)\b", body):
        return None
    if re.search(r"\bhow many (more|fewer|less)\b", qtext):
        qe = st["qents"]
        if len(qe) != 2 or any(e not in stock for e in qe):
            return None
        return abs(stock[qe[0]] - stock[qe[1]])
    if re.search(r"\b(altogether|in total|total|combined|together|in all|both|they)\b", qtext):
        qe = [e for e in st["qents"] if e in stock]
        if len(qe) >= 2:
            return sum(stock[e] for e in qe)
        return sum(stock.values())
    qe = st["qent"]
    if qe is None or qe not in stock:
        return None
    return stock[qe]


EVENT_SIGN = {"gain": 1, "get": 1, "loss": -1, "give": -1}


def plan_feats(nd, prob, leaf_roles):
    """Features saying whether a plan uses each number as its event says."""
    st = annotate(prob)
    ann = st["ann"]
    qent = st["qent"]
    f = []
    roles = leaf_roles(nd)
    first_sign = None
    for leaf, sg, nm in roles:
        if leaf.src is None:
            continue
        a = ann[leaf.src]
        ev = a["event"]
        rel = "q" if a["owner"] == qent and qent is not None else ("o" if a["owner"] else "n")
        if leaf.desc == "der":
            ev = "der"
        role = ("+" if sg > 0 else "-") + ("n" if nm > 0 else "d")
        f.append("st:%s|%s|%s" % (ev, rel, role))
        exp = EVENT_SIGN.get(ev)
        if exp is not None and nm > 0:
            # a give by the asked-about owner subtracts; a give to the asked-about owner adds
            if ev in ("give", "get") and a["other"] == qent and a["owner"] != qent:
                exp = -exp
            ok = (sg > 0) == (exp > 0)
            f.append("st:sign:%s" % ("ok" if ok else "bad"))
            f.append("st:sign:%s|%s" % ("ok" if ok else "bad", rel))
    # rates should multiply (or divide) the amount of the thing they are per
    def walk(x):
        t = x.tree
        if not isinstance(t, tuple):
            return
        op, a, b = t
        if op in ("*", "/"):
            la = a.tree if not isinstance(a.tree, tuple) else None
            lb = b.tree if not isinstance(b.tree, tuple) else None
            for r, o in ((la, lb), (lb, la)):
                if r is not None and o is not None and r.src is not None and o.src is not None:
                    qr, qo = prob["quants"][r.src], prob["quants"][o.src]
                    if qr.get("den") and qr["den"] not in ("item", "each"):
                        thing = qo.get("of_noun") or qo.get("noun")
                        f.append("st:rate-%s|%s" % ("match" if thing == qr["den"] or (qo.get("cls") and qo.get("cls") == qr.get("den_cls")) else "miss", op))
        walk(a)
        walk(b)
    walk(nd)
    sim = prob.get("_sim", "unset")
    if sim == "unset":
        sim = simulate(prob)
        prob["_sim"] = sim
    if sim is not None:
        f.append("st:sim-%s" % ("agree" if abs(nd.val - float(sim)) < 1e-6 else "disagree"))
    return f
