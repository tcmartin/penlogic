"""Statistical GSM8K solver without neural networks.

1. Pull the quantities out of the problem text (digits, number words, "half",
   "twice", "dozen", percentages) and add a few unit constants (7 days a week,
   60 minutes an hour, ...) when the text mentions both units.
2. Search arithmetic expression trees over those quantities with a beam over
   subsets (dynamic programming). Every problem quantity is used exactly once.
   Problems with more than four quantities are skipped (abstain).
3. Score trees with a linear model. Each pair of quantities gets a score for
   the operation at their lowest common ancestor (as in Roy & Roth, 2015), from
   words around the two numbers. The root gets extra features from the question
   sentence. Weights come from an averaged perceptron trained on the GSM8K
   *train* split, using the gold final answer only.
4. Answer only if the best tree beats the best tree with a different value by
   a score margin chosen on dev; otherwise abstain.
"""
import json
import math
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100,
}
MULT_WORDS = {"twice": 2, "double": 2, "doubled": 2, "triple": 3, "tripled": 3, "thrice": 3,
              "quadruple": 4, "half": 0.5, "halves": 0.5, "dozen": 12, "dozens": 12,
              "quarter": 0.25, "pair": 2, "pairs": 2}
FRACTION_WORDS = {"third": 1 / 3, "thirds": 1 / 3, "fourth": 0.25, "fourths": 0.25, "fifth": 0.2,
                  "fifths": 0.2, "tenth": 0.1, "tenths": 0.1, "quarter": 0.25, "quarters": 0.25,
                  "sixth": 1 / 6, "eighth": 0.125}
CUES = {"each", "per", "every", "more", "less", "fewer", "times", "twice", "half", "left", "remain",
        "remaining", "spent", "spend", "gave", "give", "lost", "lose", "sold", "sell", "bought", "buy",
        "earn", "earns", "earned", "cost", "costs", "total", "altogether", "all", "together", "%",
        "percent", "discount", "off", "increase", "increased", "decrease", "decreased", "average",
        "difference", "than", "as", "much", "many", "how", "rest", "split", "share", "shared",
        "equally", "divide", "divided", "among", "between", "ate", "eats", "use", "used", "uses",
        "takes", "took", "need", "needs", "save", "saved", "profit", "pay", "paid", "pays", "per",
        "hour", "hours", "minute", "minutes", "day", "days", "week", "weeks", "month", "months",
        "year", "years", "older", "younger", "faster", "slower", "longer", "shorter", "taller",
        "heavier", "lighter", "after", "before", "already", "still", "only", "other", "rest",
        "another", "additional", "extra", "added", "add", "plus", "minus", "of", "a", "an", "if",
        "dozen", "pairs", "pair", "groups", "group", "packs", "pack", "boxes", "box", "rate",
        "speed", "mph", "away", "back", "return", "trip", "round", "both", "twice", "triple"}

TOKEN_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?|\$?\.\d+%?|\d+/\d+|[a-z]+(?:-[a-z]+)*|[%$?.!,;:]")


def tokenize(text):
    text = text.lower().replace("’", "'").replace("—", " ").replace("–", " ")
    text = re.sub(r"(\d):(\d\d)", r"\1 colon \2", text)
    return TOKEN_RE.findall(text)


def stem(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and w[-3] in "sxz":
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _num_value(tok):
    t = tok.replace("$", "").replace(",", "")
    pct = t.endswith("%")
    t = t.rstrip("%")
    if "/" in t:
        a, b = t.split("/")
        if int(b) == 0:
            return None, False
        return int(a) / int(b), pct
    try:
        return float(t), pct
    except ValueError:
        return None, False


def extract(question):
    toks = tokenize(question)
    sent_id = []
    s = 0
    for t in toks:
        sent_id.append(s)
        if t in (".", "?", "!"):
            s += 1
    last_sent = sent_id[-1] if toks else 0
    # the question sentence is the last one that has a '?' or the final sentence
    qs = max((sent_id[i] for i, t in enumerate(toks) if t == "?"), default=last_sent)
    quants = []
    skip = set()
    for i, t in enumerate(toks):
        if i in skip:
            continue
        val, pct = None, False
        kind = "num"
        if re.match(r"\$?\d|\$?\.\d", t):
            val, pct = _num_value(t)
            if val is None:
                continue
            if i + 1 < len(toks) and toks[i + 1] in ("percent", "%"):
                pct = True
                skip.add(i + 1)
            # clock time 1:00 pm -> 1 colon 00
            if i + 2 < len(toks) and toks[i + 1] == "colon":
                mins = _num_value(toks[i + 2])[0] or 0
                val = val + mins / 60.0
                skip.add(i + 1)
                skip.add(i + 2)
                if i + 3 < len(toks) and toks[i + 3] == "pm" and val < 12:
                    val += 12
                kind = "time"
        elif t in NUM_WORDS:
            val = NUM_WORDS[t]
            # "twenty five" / "twenty-five"
            if i + 1 < len(toks) and toks[i + 1] in NUM_WORDS and NUM_WORDS[toks[i + 1]] < 10 and val >= 20:
                val += NUM_WORDS[toks[i + 1]]
                skip.add(i + 1)
            if i + 1 < len(toks) and toks[i + 1] in ("percent", "%"):
                pct = True
                skip.add(i + 1)
            # "one third", "two thirds"
            if i + 1 < len(toks) and toks[i + 1] in FRACTION_WORDS and toks[i + 1] not in ("quarter",) or \
                    (i + 1 < len(toks) and toks[i + 1] in ("quarter", "quarters")):
                val = val * FRACTION_WORDS[toks[i + 1]]
                skip.add(i + 1)
                kind = "frac"
            if t == "one" and kind == "num" and i + 1 < len(toks) and toks[i + 1] in ("of", "day", "time", "more", "another"):
                continue  # "one of the", "one day": usually not a quantity
        elif "-" in t and all(p in NUM_WORDS for p in t.split("-")):
            parts = t.split("-")
            val = sum(NUM_WORDS[p] for p in parts)
        elif "-" in t and t.split("-")[0] in NUM_WORDS and t.split("-")[1] in FRACTION_WORDS:
            a, b = t.split("-")
            val = NUM_WORDS[a] * FRACTION_WORDS[b]
            kind = "frac"
        elif t in MULT_WORDS:
            if t in ("pair", "pairs") and i > 0 and re.match(r"\d|[a-z]+", toks[i - 1]) and \
                    (toks[i - 1] in NUM_WORDS or re.match(r"\d", toks[i - 1])):
                continue  # "3 pairs of shoes": the 3 is the quantity
            if t in ("pair", "pairs"):
                continue
            if t in ("dozen", "dozens"):
                joined = " ".join(toks)
                priced = re.search(r"\b(per|a|each|the|by the) dozen\b", joined) is not None
                counted = re.search(r"(\d|\b(?:%s)) dozens?\b" % "|".join(NUM_WORDS), joined) is not None
                prev_is_num = i > 0 and quants and quants[-1]["pos"] == i - 1
                if prev_is_num:
                    if not priced:
                        quants[-1]["val"] *= 12  # "3 dozen eggs" = 36 eggs
                    continue
                if i > 0 and toks[i - 1] in ("per", "each", "the", "by"):
                    if counted:
                        continue  # "$68 per dozen" with "3 dozen": unit, not a quantity
                    val = 12
                elif i > 0 and toks[i - 1] == "a":
                    if counted and priced:
                        continue
                    val = 12
                elif i > 0 and toks[i - 1] == "half":
                    continue
                else:
                    continue  # "how many dozens": handled by a constant
            else:
                val = MULT_WORDS[t]
            kind = "mult"
        elif t in FRACTION_WORDS and i > 0 and toks[i - 1] in ("a", "one", "each"):
            val = FRACTION_WORDS[t]
            kind = "frac"
        if val is None:
            continue
        if pct:
            val = val / 100.0
        quants.append({"val": float(val), "pos": i, "sent": sent_id[i], "pct": pct, "kind": kind,
                       "inq": sent_id[i] == qs, "const": False})
    # contexts
    for q in quants:
        i = q["pos"]
        left = [stem(w) for w in toks[max(0, i - 4):i] if re.match(r"[a-z%]", w)]
        right = [stem(w) for w in toks[i + 1:i + 4] if re.match(r"[a-z%]", w)]
        q["left"] = left
        q["right"] = right
        q["unit"] = right[0] if right else ""
        q["sentcues"] = sorted(set(stem(w) for j, w in enumerate(toks) if sent_id[j] == q["sent"] and w in CUES))
    qtoks = [w for j, w in enumerate(toks) if sent_id[j] == qs]
    text = " ".join(toks)
    consts = []
    have = {round(q["val"], 6) for q in quants}

    def add_const(v, tag):
        if round(v, 6) not in have and len(consts) < 2:
            consts.append({"val": float(v), "pos": len(toks), "sent": -1, "pct": False, "kind": "const",
                           "inq": False, "const": True, "left": [tag], "right": [], "unit": tag,
                           "sentcues": []})
            have.add(round(v, 6))

    has = lambda *ws: all(re.search(r"\b%s" % w, text) for w in ws)
    if has("week") and has("day") and not has("weekday"):
        add_const(7, "c7week")
    if has("hour") and has("minute"):
        add_const(60, "c60hour")
    if has("minute") and has("second"):
        add_const(60, "c60min")
    if has("year") and has("month"):
        add_const(12, "c12year")
    if has("year") and has("week"):
        add_const(52, "c52year")
    if has("day") and has("hour") and not has("week"):
        add_const(24, "c24day")
    if (has("cent") and (has("dollar") or "$" in text)):
        add_const(100, "c100cent")
    if any(q["pct"] for q in quants) and re.search(r"\b(off|discount|less|decrease|more|increase|tax|tip|markup|interest|raise|cheaper|reduced|fewer)\b", text):
        add_const(1, "c1pct")
    if re.search(r"\bdozens?\b", " ".join(qtoks)) and not any(q["val"] == 12 for q in quants):
        add_const(12, "c12dozen")
    if re.search(r"\b(round trip|back and forth|there and back|both ways)\b", text):
        add_const(2, "c2trip")
    return {"toks": toks, "quants": quants, "consts": consts, "qtoks": qtoks, "text": text}


# ---------------------------------------------------------------------------
# features

OPS = ("add", "sub", "mul", "div")
MAX_DROP = 0  # every problem quantity must be used


def pair_features(op, a, b, toks):
    """Features for quantities a (left side) and b (right side) meeting at op."""
    sym = op in ("add", "mul")
    ta, tb = ("A", "A") if sym else ("L", "R")
    f = [op]
    for w in a["left"][-3:]:
        f.append("%s|%sl:%s" % (op, ta, w))
    for w in a["right"][:2]:
        f.append("%s|%sr:%s" % (op, ta, w))
    for w in b["left"][-3:]:
        f.append("%s|%sl:%s" % (op, tb, w))
    for w in b["right"][:2]:
        f.append("%s|%sr:%s" % (op, tb, w))
    for c in a["sentcues"]:
        f.append("%s|%sc:%s" % (op, ta, c))
    for c in b["sentcues"]:
        f.append("%s|%sc:%s" % (op, tb, c))
    f.append("%s|unit:%s" % (op, "same" if a["unit"] and a["unit"] == b["unit"] else "diff"))
    f.append("%s|kinds:%s-%s" % (op, a["kind"], b["kind"]) if not sym else "%s|kinds:%s" % (op, "-".join(sorted((a["kind"], b["kind"])))))
    if a["pct"] or b["pct"]:
        f.append("%s|pct:%s%s" % (op, "L" if a["pct"] and not sym else "", "R" if b["pct"] and not sym else "") if not sym else "%s|pct" % op)
    if not sym:
        f.append("%s|order:%s" % (op, "ab" if a["pos"] < b["pos"] else "ba"))
        f.append("%s|bigger:%s" % (op, "L" if a["val"] > b["val"] else ("eq" if a["val"] == b["val"] else "R")))
        f.append("%s|Lint:%d|Rint:%d" % (op, a["val"] == int(a["val"]), b["val"] == int(b["val"])))
    f.append("%s|samesent:%d" % (op, a["sent"] == b["sent"]))
    f.append("%s|inq:%d%d" % (op, a["inq"], b["inq"]) if not sym else "%s|inq:%d" % (op, a["inq"] + b["inq"]))
    lo, hi = sorted((a["pos"], b["pos"]))
    if a["sent"] == b["sent"] and hi - lo < 15:
        for w in set(toks[lo + 1:hi]):
            if w in CUES:
                f.append("%s|btw:%s" % (op, w))
    for q, t in ((a, ta), (b, tb)):
        if q["kind"] in ("mult", "frac", "const"):
            f.append("%s|%sv:%g" % (op, t, q["val"]))
    return f


ROOT_CUES = ("more", "less", "fewer", "left", "remain", "total", "altogether", "all", "each", "per",
             "average", "difference", "percent", "%", "times", "much", "many", "cost", "spend", "spent",
             "earn", "make", "profit", "save", "change", "pay", "longer", "older", "faster", "rest", "still",
             "lose", "lost", "need", "now", "week", "day", "hour", "minute", "year", "month", "together", "both")


def root_features(tree, prob):
    op = tree[1]
    val = tree[0]
    f = ["root:%s" % op]
    for w in set(prob["qtoks"]):
        sw = stem(w)
        if sw in ROOT_CUES or w in ROOT_CUES:
            f.append("root:%s|q:%s" % (op, sw))
    isint = abs(val - round(val)) < 1e-9
    f.append("val:int" if isint else ("val:cent" if abs(val * 100 - round(val * 100)) < 1e-6 else "val:frac"))
    f.append("val:mag%d" % min(6, int(math.log10(max(val, 1e-9)) + 2) if val > 0 else 0))
    used = tree[3]
    nq = len(prob["quants"])
    dropped = [i for i in range(nq) if not (used >> i) & 1]
    f.append("ndrop:%d" % len(dropped))
    for i in dropped:
        q = prob["quants"][i]
        f.append("drop:kind:%s" % q["kind"])
        for w in q["left"][-2:] + q["right"][:2]:
            f.append("drop:w:%s" % w)
        if q["inq"]:
            f.append("drop:inq")
    nc = bin(used >> nq).count("1")
    for j, c in enumerate(prob["consts"]):
        if (used >> (nq + j)) & 1:
            f.append("const:%s" % c["unit"])
            f.append("const:%s|root:%s" % (c["unit"], op))
    f.append("nconst:%d" % nc)
    return f


# ---------------------------------------------------------------------------
# search

class Model:
    def __init__(self, w=None):
        self.w = w if w is not None else defaultdict(float)

    def score(self, feats):
        w = self.w
        return sum(w.get(f, 0.0) for f in feats)


def _pair_tables(prob, model):
    Q = prob["quants"] + prob["consts"]
    n = len(Q)
    toks = prob["toks"]
    T = {}
    F = {}
    for op in OPS:
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if op in ("add", "mul") and j < i:
                    continue
                feats = pair_features(op, Q[i], Q[j], toks)
                F[(op, i, j)] = feats
                T[(op, i, j)] = model.score(feats)
    for op in ("add", "mul"):
        for i in range(n):
            for j in range(i):
                F[(op, i, j)] = F[(op, j, i)]
                T[(op, i, j)] = T[(op, j, i)]
    return Q, T, F


def _bits(mask):
    out = []
    i = 0
    while mask:
        if mask & 1:
            out.append(i)
        mask >>= 1
        i += 1
    return out


def search(prob, model, K=12, max_q=4, gold=None):
    """Beam DP over subsets. Returns final candidate list of trees.

    A tree is (value, op, children, mask, score, pairfeats-free repr string).
    """
    nq = len(prob["quants"])
    if nq == 0 or nq > max_q:
        return []
    Q, T, F = _pair_tables(prob, model)
    n = len(Q)
    beams = {}
    for i in range(n):
        beams[1 << i] = [(Q[i]["val"], "leaf", i, 1 << i, 0.0, "q%d" % i)]
    full_q = (1 << nq) - 1
    masks = sorted(range(1, 1 << n), key=lambda m: bin(m).count("1"))
    bitcache = {}
    for mask in masks:
        if bin(mask).count("1") < 2:
            continue
        # only subsets that can be part of a final tree: missing at most one problem quantity overall is checked at the end
        cands = {}
        low = mask & -mask
        sub = (mask - 1) & mask
        while sub:
            if sub & low and sub != mask:
                A, B = sub, mask ^ sub
                ba, bb = beams.get(A), beams.get(B)
                if ba and bb:
                    ia = bitcache.setdefault(A, _bits(A))
                    ib = bitcache.setdefault(B, _bits(B))
                    pair = {}
                    for op in OPS:
                        s1 = 0.0
                        s2 = 0.0
                        for i in ia:
                            for j in ib:
                                s1 += T[(op, i, j)]
                                s2 += T[(op, j, i)]
                        pair[op] = (s1, s2)
                    for ta in ba:
                        va = ta[0]
                        for tb in bb:
                            vb = tb[0]
                            base = ta[4] + tb[4]
                            opts = [(va + vb, "add", pair["add"][0], ta, tb),
                                    (va * vb, "mul", pair["mul"][0], ta, tb),
                                    (va - vb, "sub", pair["sub"][0], ta, tb),
                                    (vb - va, "sub", pair["sub"][1], tb, ta)]
                            if vb != 0:
                                opts.append((va / vb, "div", pair["div"][0], ta, tb))
                            if va != 0:
                                opts.append((vb / va, "div", pair["div"][1], tb, ta))
                            for v, op, ps, l, r in opts:
                                if v <= 1e-9 or v > 1e9:
                                    continue
                                key = round(v, 6)
                                sc = base + ps
                                old = cands.get(key)
                                if old is None or sc > old[4]:
                                    cands[key] = (v, op, (l, r), mask, sc, None)
            sub = (sub - 1) & mask
        if cands:
            beams[mask] = sorted(cands.values(), key=lambda t: -t[4])[:K]
    # final candidates: all problem quantities used, or all but one
    finals = []
    for mask, beam in beams.items():
        qm = mask & full_q
        missing = nq - bin(qm).count("1")
        if missing > MAX_DROP or (missing == 1 and nq <= 1):
            continue
        if bin(mask).count("1") < 1:
            continue
        for t in beam:
            finals.append(t)
    return finals


def tree_pair_feats(t, F):
    """All pair features of a tree (for perceptron updates)."""
    out = []

    def leaves(x):
        if x[1] == "leaf":
            return [x[2]]
        return leaves(x[2][0]) + leaves(x[2][1])

    def rec(x):
        if x[1] == "leaf":
            return
        l, r = x[2]
        for i in leaves(l):
            for j in leaves(r):
                out.extend(F[(x[1], i, j)])
        rec(l)
        rec(r)

    rec(t)
    return out


def tree_str(t, Q):
    if t[1] == "leaf":
        v = Q[t[2]]["val"]
        return ("%g" % v)
    sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[t[1]]
    return "(%s %s %s)" % (tree_str(t[2][0], Q), sym, tree_str(t[2][1], Q))


def rank(prob, model, K=12):
    finals = search(prob, model, K=K)
    out = []
    for t in finals:
        rf = root_features(t, prob)
        out.append((t[4] + model.score(rf), t, rf))
    out.sort(key=lambda x: -x[0])
    return out


def solve(question, model, threshold=None, K=12):
    prob = extract(question)
    ranked = rank(prob, model, K=K)
    if not ranked:
        return None, 0.0, None
    # softmax confidence over distinct answer values
    best = {}
    for s, t, _ in ranked:
        key = round(t[0], 6)
        if key not in best:
            best[key] = s
    vals = sorted(best.values(), reverse=True)
    top = ranked[0]
    conf = vals[0] - vals[1] if len(vals) > 1 else 1e9  # score margin over the best different answer
    Q = prob["quants"] + prob["consts"]
    expr = tree_str(top[1], Q)
    ans = top[1][0]
    if threshold is not None and conf < threshold:
        return None, conf, expr
    return ans, conf, expr


# ---------------------------------------------------------------------------
# training


def load_model(path=os.path.join(HERE, "gsm_weights.json")):
    with open(path) as f:
        d = json.load(f)
    return Model(defaultdict(float, d["w"])), d.get("threshold")


def train(items, epochs=4, K=12, log=print):
    """Averaged perceptron. items: list of (question, gold_float)."""
    model = Model()
    total = defaultdict(float)  # for averaging (lazy)
    stamp = defaultdict(int)
    c = 1
    probs = [(extract(q), g) for q, g in items]
    probs = [(p, g) for p, g in probs if 0 < len(p["quants"]) <= 4]
    log("training problems with 1-4 quantities: %d" % len(probs))

    def upd(feats, delta):
        for f in feats:
            w = model.w[f]
            total[f] += (c - stamp[f]) * w
            stamp[f] = c
            model.w[f] = w + delta

    for ep in range(epochs):
        right = reach = 0
        for k, (prob, gold) in enumerate(probs):
            ranked = rank(prob, model, K=K)
            if not ranked:
                continue
            good = [r for r in ranked if abs(r[1][0] - gold) < 1e-6 * max(1, abs(gold))]
            if not good:
                c += 1
                continue
            reach += 1
            top = ranked[0]
            if abs(top[1][0] - gold) < 1e-6 * max(1, abs(gold)):
                right += 1
            else:
                Q, T, F = _pair_tables(prob, model)
                g = good[0]
                upd(tree_pair_feats(g[1], F) + g[2], 1.0)
                upd(tree_pair_feats(top[1], F) + top[2], -1.0)
            c += 1
        log("epoch %d: train top-1 correct %d / reachable %d / %d" % (ep, right, reach, len(probs)))
    # finalize averages
    avg = {}
    for f, w in model.w.items():
        tot = total[f] + (c - stamp[f]) * w
        v = tot / c
        if abs(v) > 1e-6:
            avg[f] = v
    return Model(defaultdict(float, avg))
