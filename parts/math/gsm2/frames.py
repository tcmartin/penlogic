"""Backward problems: a total and comparisons between unknown groups.

  "There were 133 people. There were 33 more boys than girls. How many girls?"
  "She spends seven times as long on A as on B. She worked 560 minutes. How long on B?"
  "The ratio of books to pens is 7:3. He bought 400 in total. How many books?"

The comparison x -> f(x) is read from the text, the total gives x + f(x) = T, and the
question picks x or f(x) by word overlap with the two sides of the comparison. Every
number in the text must be used, the two sides must be told apart by the question, and
the answer must be a positive integer; otherwise the frame refuses.
"""
import re
from fractions import Fraction

from quant import stem

TOTAL_CUES = re.compile(r"\b(total|totals|totaled|combined|altogether|together|in all|sum|overall|all together)\b")
STOP = {"the", "a", "an", "of", "and", "as", "than", "to", "in", "on", "at", "for", "is", "are", "was", "were",
        "did", "does", "do", "how", "many", "much", "there", "she", "he", "they", "it", "her", "his", "their",
        "has", "have", "had", "more", "fewer", "less", "times", "twice", "spend", "spent", "spends", "many",
        "will", "would", "be", "that", "this", "with", "what", "if", "by", "from", "number", "total", "?", ".", ","}


def _words(seq):
    return {stem(re.sub(r"'s?$", "", w)) for w in seq if re.match(r"[a-z]", w) and w not in STOP}


def _head(seq):
    """The first content word of a phrase (skipping 'many', 'more', articles)."""
    for w in seq:
        if re.match(r"[a-z]", w) and w not in STOP:
            return {stem(re.sub(r"'s?$", "", w))}
    return set()


def solve_frame(prob):
    Q = prob["quants"]
    low = prob["low"]
    if len(Q) not in (2, 3):
        return None
    qlow = low[prob["qstart"]:]
    hw = [i for i, w in enumerate(qlow) if w in ("how", "what", "find", "calculate")]
    if hw:
        qlow = qlow[hw[-1]:]
    qwords = _words(qlow)
    qtext = " ".join(low[prob["qstart"]:])
    if re.search(r"\b(nickels?|dimes?|quarters?|penn(y|ies)|cents?)\b", " ".join(low)):
        return None
    if not re.search(r"\bhow (many|much|long|old)\b", qtext) or TOTAL_CUES.search(qtext) or \
            re.search(r"\b(each|both|they|them|equally|per|left|remain)\b", qtext):
        return None
    text = " ".join(low)
    # ratio a:b
    m = re.search(r"\bratio of ([a-z ]+?) to ([a-z ]+?) (?:is|was|are|were)?\s*(\d+) colon (\d+)", text)
    if m and len(Q) == 3:
        a, b = Fraction(m.group(3)), Fraction(m.group(4))
        rest = [q for q in Q if q["val"] not in (a, b) or q["kind"] == "clock"]
        tot = [q for q in Q if q["kind"] not in ("clock",) and q["val"] not in (a, b)]
        if len(tot) != 1:
            return None
        T = tot[0]["val"]
        A, B = _words(m.group(1).split()), _words(m.group(2).split())
        ia, ib = len(qwords & A), len(qwords & B)
        if ia == ib:
            return None
        ans = T * (a if ia > ib else b) / (a + b)
        return ans if ans.denominator == 1 and ans > 0 else None
    # one comparison number (+/-) or multiplier, one total
    comps = []
    for q in Q:
        b = q["pos"][-1]
        right = low[b + 1:b + 9]
        if q["kind"] == "mult" or (q["kind"] == "frac" and "as" in right[:3]):
            if right[:1] and right[0] in ("less", "shorter", "smaller", "fewer", "lower", "cheaper", "younger"):
                return None
            if "as" in right or "than" in right:
                comps.append(("x", q))
        elif q["kind"] in ("num", "word", "money") and right[:1] and right[0] in ("more", "fewer", "less", "older", "younger", "longer", "shorter", "taller") and "than" in right:
            comps.append(("+" if right[0] in ("more", "older", "longer", "taller") else "-", q))
    if not comps or len(comps) > 2:
        return None
    others = [q for q in Q if all(q is not c for _, c in comps)]
    if len(others) != 1:
        return None
    T = others[0]
    tsent = [low[i] for i in range(len(low)) if prob["sent"][i] == T["sent"]]
    if T["sent"] == prob["qs"]:
        tsent = [low[i] for i in range(len(low)) if prob["sent"][i] == T["sent"] and i < prob["qstart"] + 100]
    if not (TOTAL_CUES.search(" ".join(tsent)) or (tsent[:2] in (["there", "are"], ["there", "were"]) and T["sent"] != comps[0][1]["sent"])):
        return None
    # a single relation: A = f(B)
    if len(comps) == 1:
        kind, q = comps[0]
        f = (lambda x: x * q["val"]) if kind == "x" else ((lambda x: x + q["val"]) if kind == "+" else (lambda x: x - q["val"]))
        a, b = q["pos"][0], q["pos"][-1]
        s = q["sent"]
        sent_words = [low[i] for i in range(len(low)) if prob["sent"][i] == s]
        start = min(i for i in range(len(low)) if prob["sent"][i] == s)
        rel = sent_words[b - start + 1:]
        kw = "than" if "than" in rel else "as"
        if kw not in rel:
            return None
        k = rel.index(kw)
        if kind == "x":
            # "seven times as long doing accounting as calling clients": A side is before 'as ... as'
            k2 = [i for i, w in enumerate(rel) if w == "as"]
            if len(k2) >= 2:
                aside = sent_words[:a - start] + rel[k2[0] + 1:k2[1]]
                bside = rel[k2[1] + 1:]
            elif "than" in rel:
                aside = sent_words[:a - start] + rel[:k]
                bside = rel[k + 1:]
            else:
                # "some raccoons and 6 times as many squirrels": A follows 'as many', B came before
                aside = rel[k + 1:]
                bside = sent_words[:a - start]
        else:
            aside = sent_words[:a - start] + rel[:k]
            bside = rel[k + 1:]
        A, B = _words(aside), _words(bside)
        if kind != "x" or "than" in rel:
            A = _head(rel[:k])
            B = _head(rel[k + 1:])
            if not A:
                A = _words(sent_words[:a - start]) - B
        tb = T["pos"][-1]
        tphrase = _words(low[tb + 1:tb + 4])
        if tphrase & (A | B):
            return None
        # x + f(x) = T for linear f(x) = p*x + c
        p = f(Fraction(1)) - f(Fraction(0))
        c = f(Fraction(0))
        x = (T["val"] - c) / (1 + p)
        ia, ib = len(qwords & (A - B)), len(qwords & (B - A))
        if ia == ib or x <= 0:
            return None
        ans = f(x) if ia > ib else x
        if ans.denominator != 1 or ans <= 0:
            return None
        return ans
    return None
