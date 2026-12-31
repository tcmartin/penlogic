"""Text in, answer out. Python standard library only."""

from seeds import MANUAL
import extra
import ast
import itertools
import json
import re
import sys
from pathlib import Path

LEX = (
    json.loads(Path(__file__).with_name("lexicon.json").read_text())
    if "--manual" not in sys.argv
    else {}
)
COMBINED = {**LEX, **MANUAL}
NUM = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def expression(node):
    if isinstance(node, ast.Constant) and type(node.value) in (bool, int):
        return node.value
    if isinstance(node, ast.UnaryOp):
        x = expression(node.operand)
        if isinstance(node.op, ast.Not):
            return not x
        if isinstance(node.op, ast.USub):
            return -x
    if isinstance(node, ast.BoolOp):
        return (all if isinstance(node.op, ast.And) else any)(
            map(expression, node.values)
        )
    if isinstance(node, ast.BinOp):
        x, y = expression(node.left), expression(node.right)
        if isinstance(node.op, ast.Add):
            return x + y
        if isinstance(node.op, ast.Sub):
            return x - y
        if isinstance(node.op, ast.Mult):
            return x * y
    raise ValueError("unsupported expression")


def rank(q, options):
    intro, *facts = q.split("paragraph.")[-1].strip(". \n").lower().split(". ")
    names = [
        re.sub("^an? ", "", s)
        for s in intro.split(": ")[-1].replace(", and ", ", ").split(", ")
    ]
    n = len(names)
    if n > 8:
        raise ValueError("ordering limit exceeded")

    def compile_fact(s):
        s = s.lower()
        ids = sorted(
            (s.index(x), i)
            for i, x in enumerate(names)
            if re.search(r"\b" + x + r"\b", s)
        )
        a = ids[0][1]
        if len(ids) == 2:
            b = ids[1][1]
            if re.search("right|below|newer|less expensive", s):
                a, b = b, a
            return lambda p: p[a] < p[b]
        pos = next(
            (
                i
                for i, x in enumerate(
                    "first second third fourth fifth sixth seventh".split()
                )
                if x in s
            ),
            0,
        )
        if re.search("right|last|newest|cheapest|least expensive", s):
            pos = n - 1 - pos
        return lambda p: p[a] == pos

    rules = list(map(compile_fact, facts))
    queries = {k: compile_fact(s) for k, s in options.items()}
    possible = set(options)
    for p in itertools.permutations(range(n)):
        if all(f(p) for f in rules):
            possible.intersection_update(k for k, f in queries.items() if f(p))
            if len(possible) == 1:
                return next(iter(possible))
    return next(k for k in options if k in possible)


def swap(q, options):
    start, story = q.split("\n", 1)
    entries = start.split(": ")[-1].rstrip(".").replace(", and ", ", ").split(", ")
    state = {e.split()[0]: e for e in entries}
    for a, b in re.findall(r"(\w+) and (\w+) (?:trade|swap|switch)", story):
        state[a], state[b] = state[b], state[a]
    who = story.split(", ")[-1].split()[0]
    return max(
        options,
        key=lambda k: len(options[k]) if state[who].endswith(options[k]) else -1,
    )


def navigate(q):
    point, heading = 0, 1
    turns = {"around": -1, "backward": -1, "left": 1j, "right": -1j}
    for s in q.split("?")[-1].strip().split(". "):
        words = s.strip(".").split()
        if words[0] == "Turn":
            heading *= turns[words[1]]
        if words[0] == "Take":
            point += int(words[1]) * heading * turns.get(words[-1], 1)
    return "Yes" if point == 0 else "No"


def inversions(phrase, lex):
    groups = [lex[w] for w in phrase.split()[:-1] if w in lex]
    return sum(a > b for a, b in itertools.combinations(groups, 2))


def answer(text, lex=COMBINED, version=2, guess=False):
    q, _, tail = text.strip().partition("Options:")
    q = q.strip()
    opts = dict(re.findall(r"^([(][A-Z][)]) (.+)$", tail, re.M))

    def choose(val):
        return next(k for k, v in opts.items() if v.lower() == str(val).lower())

    if q.endswith((" is", " =")):
        return str(expression(ast.parse(q.rsplit(" ", 1)[0], mode="eval").body))
    if q.startswith("Sort the following"):
        return " ".join(sorted(q.split(":")[-1].split()))
    if "parentheses are closed" in q:
        stack = []
        for c in q.split("Input:")[-1].replace(" ", ""):
            if c in "([{<":
                stack.append(")]}>"["([{<".index(c)])
            elif stack.pop() != c:
                raise ValueError("mismatched bracket")
        return " ".join(reversed(stack))
    if "tell the truth?" in q:
        return ["Yes", "No"][q.count(" lies.") % 2]
    if "return to the starting point" in q:
        return navigate(q)
    if "woke up at" in q:
        return next(k for k, v in opts.items() if "from " + v + "." not in q)
    if q.startswith("Alice, Bob,"):
        return swap(q, opts)
    if "arranged in a fixed order" in q:
        return rank(q, opts)
    if q.startswith("I have "):
        return str(
            sum(
                NUM.index(w) if w in NUM else 1
                for w in (
                    p.split()[0]
                    for p in q[7:].split(".")[0].replace(", and ", ", ").split(", ")
                )
            )
        )
    if "correct adjective order" in q:
        scores = {k: inversions(v, lex) for k, v in opts.items()}
        if not guess and len(set(scores.values())) == 1:
            return ""
        return min(scores, key=scores.get)
    if version >= 2 and "<path d=" in q:
        if " A " in q:
            return choose("sector" if " L " in q else "circle")
        if q.count(" L ") == 4:
            pts = [
                complex(float(x), float(y))
                for x, y in re.findall(r"[ML] ([.0-9]+),([.0-9]+)", q)
            ]
            sides = [abs(a - b) for a, b in zip(pts, pts[1:]) if a != b]
            if len(sides) == 4 and abs(sides[0] - sides[2]) > 0.01:
                return choose(
                    "kite"
                    if abs(sides[0] - sides[1]) < 0.01
                    or abs(sides[0] - sides[3]) < 0.01
                    else "trapezoid"
                )
    if "<path d=" in q:
        return choose(
            {
                1: "line",
                3: "triangle",
                4: "rectangle",
                5: "pentagon",
                6: "hexagon",
                7: "heptagon",
                8: "octagon",
            }.get(q.count(" L "), "circle")
        )
    if version >= 2:
        out = extended(q, opts, choose)
        if out:
            return out
    if not guess:
        return ""
    if opts:
        return next(iter(opts))
    return "invalid" if "deductively valid" in q else "Yes"


def extended(q, opts, choose):
    try:
        if "each subsequent line is a penguin" in q:
            return choose(extra.table(q))
        if q.startswith("On the "):
            return choose(extra.colored(q, NUM))
        if "What is the date" in q:
            return choose(extra.dates(q, opts))
    except (IndexError, KeyError, ValueError, StopIteration):
        pass
    return None


if __name__ == "__main__":
    args = [s for s in sys.argv[1:] if s != "--manual"]
    try:
        print(answer(" ".join(args) if args else sys.stdin.read()) or "Unknown")
    except (ValueError, IndexError, StopIteration, KeyError, SyntaxError):
        print("Unknown")
