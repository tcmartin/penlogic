"""A small SARSA(lambda) policy over existing PenLogic operations."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json, re
from datetime import date
from pipeline import neighbors, NUMW, words, as_num


def op_letters(v, a=None):
    return sum(c.isalpha() for c in str(v))


def op_count_char(v, c):
    return str(v).lower().count(c.lower())


# the operations this policy may run (moved here from pipeline.py, which no longer needs them)
EXEC = {
    "vowels": lambda v, a: sum(c in "aeiou" for c in str(v).lower()),
    "consonants": lambda v, a: sum(c.isalpha() and c not in "aeiou" for c in str(v).lower()),
    "char": lambda v, a: op_count_char(v, a),
    "reverse": lambda v, a: str(v)[::-1].lower() if isinstance(v, str) else (v[::-1] if isinstance(v, list) else str(v)[::-1]),
    "upper": lambda v, a: str(v).upper(),
    "lower": lambda v, a: str(v).lower(),
    "word": lambda v, a: words(as_num(v)) if as_num(v) is not None else None,
    "letters": lambda v, a: op_letters(v),
    "digitsum": lambda v, a: sum(int(c) for c in str(as_num(v) if as_num(v) is not None else v) if c.isdigit()),
    "sum": lambda v, a: sum(v) if isinstance(v, list) else None,
    "first": lambda v, a: v[0] if isinstance(v, list) and v else None,
    "last": lambda v, a: v[-1] if isinstance(v, list) and v else None,
    "max": lambda v, a: max(v) if isinstance(v, list) else None,
    "min": lambda v, a: min(v) if isinstance(v, list) else None,
    "multiple": lambda v, a: "yes" if as_num(v) % a == 0 else "no",
    "half": lambda v, a: as_num(v) / 2,
    "double": lambda v, a: as_num(v) * 2,
    "triple": lambda v, a: as_num(v) * 3,
    "square": lambda v, a: as_num(v) ** 2,
    "cube": lambda v, a: as_num(v) ** 3,
    "add": lambda v, a: as_num(v) + a,
    "sub": lambda v, a: as_num(v) - a,
    "mul": lambda v, a: as_num(v) * a,
    "div": lambda v, a: as_num(v) / a if a else None,
    "parity": lambda v, a: "even" if as_num(v) % 2 == 0 else "odd",
    "weekday": lambda v, a: v.strftime("%A") if isinstance(v, date) else None,
}

# Types constrain which functions can run. No trigger regex is used here.
ACTIONS = {
    "text": "vowels consonants letters reverse upper lower".split(),
    "int": "word digitsum double triple square parity".split(),
    "list": "sum max min first last reverse".split(),
    "argument": "add sub mul".split(),
}
STOP = set(
    "a an the and its it those that of this from to as in on by out for me now then next please result answer give show tell get make take just all how is what are with find them into return only".split()
)


def tokens(phrase):
    return tuple(w for w in re.findall("[a-z]+", phrase.lower()) if w not in STOP)


def kind(value):
    return (
        "int" if type(value) is int else "list" if isinstance(value, list) else "text"
    )


def action(value, name, n=None):
    v = EXEC[name](value, n)
    if v is None or (type(v) is int and abs(v) > 10**10):
        raise ValueError("unsupported value")
    return v


def rank(table, t, features):
    return sorted(
        (
            (
                sum(table.get(t + ":" + w, {}).get(a, 0.0) for w in features)
                / max(len(features), 1),
                a,
            )
            for a in ACTIONS[t]
        ),
        reverse=True,
    )


def episode(
    table, x, phrases, target, rng, rate=0.12, gamma=0.93, lam=0.85, epsilon=0.22
):
    """One episode. Observe the final answer, never an intermediate action label."""
    eligibility = defaultdict(float)

    def choose(v, p):
        text, n = p
        t = "argument" if n is not None and kind(v) == "int" else kind(v)
        f = tokens(text)
        if not f:
            return None
        ranking = rank(table, t, f)
        score, name = rng.choice(ranking) if rng.random() < epsilon else ranking[0]
        return score, name, tuple(t + ":" + w for w in f)

    current = choose(x, phrases[0])
    for i, (_, n) in enumerate(phrases):
        score, name, features = current
        try:
            x = action(x, name, n)
        except (ArithmeticError, ValueError, TypeError):
            x = None
        end = i == len(phrases) - 1 or x is None
        nxt = None if end else choose(x, phrases[i + 1])
        reward = (1.0 if x == target else -1.0) if end else 0.0
        delta = reward + (0.0 if end else gamma * nxt[0]) - score
        for key in features:
            eligibility[key, name] += 1.0
        for (key, op), trace in eligibility.items():
            row = table.setdefault(key, {})
            row[op] = row.get(op, 0.0) + rate * delta * trace
            eligibility[key, op] *= gamma * lam
        if end:
            return x == target
        current = nxt


@lru_cache(None)
def policy():
    return json.loads(Path(__file__).with_name("td_policy.json").read_text())


def execute(value, phrases, table=None, expand=True, margin=0.15):
    if table is None:
        table = policy()
    trace = []
    for phrase in phrases:
        phrase = re.sub(
            r"\b(?:if (?:it is |it.s )?)?(?:even or odd|odd or even)\b",
            "parity",
            phrase,
            flags=re.I,
        )
        if re.search(r"\d[.]\d|\b(?:and|but|unless|instead)\b", phrase, re.I):
            return None, trace
        # Guard against silently dropping a constraint or mistaking a root for a square.
        if re.search(
            r"\b(?:root|roots|modulo|remainder|divide|divided|omit|excluding|unless|except|repeat|repeated|letter [a-z]\b|occurrences|prefix|suffix)\b|\b(?:double|triple|square)\b.*\b(?:twice|times)\b",
            phrase,
            re.I,
        ):
            return None, trace
        if re.search(r"\bdigits?\b", phrase, re.I) and not re.search(
            r"\b(sum|add|total)\b", phrase, re.I
        ):
            return None, trace
        if kind(value) == "int" and not re.fullmatch(
            r"three times that|multiply by (?:two|three)", phrase, re.I
        ):
            phrase = re.sub(
                r"\b(" + "|".join(NUMW) + r")\b",
                lambda m: str(NUMW.index(m[0].lower())),
                phrase,
                flags=re.I,
            )
        nums = re.findall(r"(?<!\w)-?\d+", phrase)
        if len(nums) > 1 or re.search(
            r"\b(?:not|except|never|without|don.t|instead|unless|if|or|before|after)\b",
            phrase,
            re.I,
        ):
            return None, trace
        if (
            not nums
            and not re.fullmatch(
                r"three times that|multiply by (?:two|three)", phrase, re.I
            )
            and re.search(
                r"\b(?:plus|minus|times|subtract|multiply|multiplied|increase|decrease)\b",
                phrase,
                re.I,
            )
        ):
            return None, trace
        n = int(nums[0]) if nums and len(nums[0]) <= 6 else None
        if nums and (kind(value) != "int" or n is None):
            return None, trace
        t = "argument" if n is not None else kind(value)
        f = []
        for w in tokens(phrase):
            if t + ":" + w in table:
                f.append(w)
            elif expand:
                match = next(
                    (v for v in neighbors().get(w, [])[:5] if t + ":" + v in table),
                    None,
                )
                if match:
                    f.append(match)
        if not f:
            return None, trace
        (best, op), (second, _) = rank(table, t, f)[:2]
        if best <= 0 or best - second < margin:
            return None, trace
        try:
            value = action(value, op, n)
        except (ValueError, TypeError, ArithmeticError):
            return None, trace
        trace.append((op, value, round(best - second, 3)))
    return value, trace
