"""Paraphrase families of multi-step requests with known answers (synthetic data for spot.py).

    python3 -S gen_families.py [N]      writes dev/families.json

Each case also has a twin: the same instance in each operation's first (plainest) wording, so a
learner can check a new reading against the plain one without looking at the answer.
Each case is built from: a setup (none, memory, tool result, story, list examples), a chain of one to three
operations, a wording of each operation drawn from its phrasing family, and a sentence frame. Answers are
computed here, independently of the parser. Every case records its families, so whole families can be held
out: `held` marks phrasings and frames whose sha1 puts them in the held-out fifth. The first wording
of each operation is the system's own (the twin uses it), so it is never held out.
"""
import hashlib, json, random, sys
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from pipeline import words

PLURAL = {"city": "cities", "box": "boxes", "child": "children", "knife": "knives", "leaf": "leaves", "baby": "babies", "woman": "women", "tooth": "teeth", "bus": "buses", "story": "stories"}
PAST = {"teach": "taught", "run": "ran", "swim": "swam", "buy": "bought", "carry": "carried", "jump": "jumped", "bring": "brought", "catch": "caught", "write": "wrote", "drive": "drove"}
WORDS = "planet garden window candle rabbit kettle silver orange marble pencil lantern harbor meadow violin thunder".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def held(name):
    return int(hashlib.sha1(name.encode()).hexdigest(), 16) % 5 == 0


# operation: (input kind, output kind, function, phrasing family: suffix forms "{x} P" and prefix forms "P {x}")
OPS = {
    "rev": ("w", "w", lambda w: w[::-1], ["{x} backwards", "{x} reversed", "{x} in reverse", "{x} in reverse order", "{x} spelled backwards", "{x} written backwards", "the reverse of {x}", "{x} back to front"]),
    "caps": ("w", "w", str.upper, ["{x} in capitals", "{x} in capital letters", "{x} in upper case", "{x} in all caps", "{x} in uppercase", "{x} in block capitals", "{x} capitalised"]),
    "letters": ("w", "n", lambda w: sum(c.isalpha() for c in w), ["the number of letters in {x}", "the letter count of {x}", "how many letters {x} has", "the length of {x}", "the number of characters in {x}", "how long {x} is"]),
    "vowels": ("w", "n", lambda w: sum(c in "aeiou" for c in w.lower()), ["the number of vowels in {x}", "the vowel count of {x}", "how many vowels {x} has", "the count of vowels in {x}"]),
    "words": ("n", "w", words, ["{x} in words", "{x} written out", "{x} spelled out", "{x} as a word", "the English word for {x}", "{x} in English"]),
    "square": ("n", "n", lambda n: n * n, ["{x} squared", "the square of {x}", "{x} to the power of two", "{x} times itself"]),
    "double": ("n", "n", lambda n: 2 * n, ["{x} doubled", "twice {x}", "double {x}", "two times {x}"]),
    "half": ("n", "n", lambda n: n / 2, ["half of {x}", "{x} halved", "{x} divided by two", "{x} split in half"]),
    "plus7": ("n", "n", lambda n: n + 7, ["{x} plus 7", "7 more than {x}", "{x} increased by 7", "{x} with 7 added", "the sum of {x} and 7"]),
    "minus3": ("n", "n", lambda n: n - 3, ["{x} minus 3", "3 less than {x}", "{x} take away 3", "{x} reduced by 3", "the difference between {x} and 3"]),
    "digits": ("n", "n", lambda n: sum(int(c) for c in str(n) if c.isdigit()), ["the digit sum of {x}", "the sum of the digits of {x}", "the total of the digits in {x}", "what the digits of {x} add up to"]),
    "max": ("l", "n", max, ["the largest number in {x}", "the biggest number in {x}", "the maximum of {x}", "the highest value in {x}", "the greatest number in {x}"]),
    "min": ("l", "n", min, ["the smallest number in {x}", "the lowest number in {x}", "the minimum of {x}", "the least value in {x}"]),
    "sum": ("l", "n", sum, ["the sum of {x}", "the total of {x}", "the numbers in {x} added up", "{x} added together", "what {x} adds up to"]),
    "count": ("l", "n", len, ["how many numbers are in {x}", "the number of numbers in {x}", "the length of {x}", "the count of numbers in {x}"]),
    "first": ("l", "n", lambda l: l[0], ["the first number in {x}", "the first entry of {x}", "the opening number of {x}", "the initial number in {x}"]),
    "last": ("l", "n", lambda l: l[-1], ["the last number in {x}", "the final number in {x}", "the last entry of {x}", "the closing number of {x}"]),
    "weekday": ("d", "w", lambda d: DAYS[d.weekday()], ["the day of the week of {x}", "the weekday of {x}", "which day of the week {x} falls on", "the weekday {x} lands on"]),
    "cube": ("n", "n", lambda n: n ** 3, ["{x} cubed", "the cube of {x}", "{x} to the power of three", "{x} to the third power", "{x} raised to the power of 3"]),
    "triple": ("n", "n", lambda n: 3 * n, ["{x} tripled", "three times {x}", "triple {x}", "{x} multiplied by three"]),
    "firstl": ("w", "w", lambda w: w[0], ["the first letter of {x}", "the initial letter of {x}", "the letter {x} starts with", "the opening letter of {x}"]),
    "lastl": ("w", "w", lambda w: w[-1], ["the last letter of {x}", "the final letter of {x}", "the letter {x} ends with"]),
    "plural": ("p", "w", lambda w: PLURAL[w], ["the plural of {x}", "the plural form of {x}", "{x} in the plural", "more than one {x}"]),
    "past": ("v", "w", lambda w: PAST[w], ["the past tense of {x}", "{x} in the past tense", "the past form of {x}", "what {x} becomes in the past tense"]),
    "toprow": ("g", "l", lambda g: g[0], ["the top row of {x}", "the first row of {x}", "the upper row of {x}", "the row at the top of {x}"]),
    "botrow": ("g", "l", lambda g: g[-1], ["the bottom row of {x}", "the last row of {x}", "the lowest row of {x}", "the row at the bottom of {x}"]),
    "col1": ("g", "l", lambda g: [r[0] for r in g], ["the first column of {x}", "the left column of {x}", "the leftmost column of {x}", "the column on the left of {x}"]),
    "tl": ("g", "n", lambda g: g[0][0], ["the top-left cell of {x}", "the top left corner of {x}", "the upper-left value of {x}", "the number in the top-left corner of {x}", "the cell in the top left of {x}"]),
    "br": ("g", "n", lambda g: g[-1][-1], ["the bottom-right cell of {x}", "the bottom right corner of {x}", "the lower-right value of {x}", "the number in the bottom-right corner of {x}"]),
    "rows": ("g", "n", len, ["the number of rows in {x}", "how many rows {x} has", "the row count of {x}", "the height of {x}"]),
    "cols": ("g", "n", lambda g: len(g[0]), ["the number of columns in {x}", "how many columns {x} has", "the column count of {x}", "the width of {x}"]),
    "zeros": ("g", "n", lambda g: sum(r.count(0) for r in g), ["the number of cells equal to 0 in {x}", "how many cells in {x} are 0", "how many zeros {x} contains", "the count of 0 cells in {x}", "how many empty cells {x} has"]),
    "gsum": ("g", "n", lambda g: sum(map(sum, g)), ["the sum of all the cells in {x}", "the total of the values in {x}", "the cells of {x} added up", "what all the cells of {x} add up to"]),
    "flipx": ("g", "g", lambda g: [r[::-1] for r in g], ["{x} flipped horizontally", "{x} mirrored left to right", "the mirror image of {x}", "{x} reflected left-right", "{x} flipped left to right"]),
    "flipy": ("g", "g", lambda g: g[::-1], ["{x} flipped vertically", "{x} turned upside down", "{x} flipped top to bottom", "{x} upside down"]),
    "rot": ("g", "g", lambda g: [list(r) for r in zip(*g[::-1])], ["{x} rotated 90 degrees clockwise", "{x} rotated clockwise", "{x} turned a quarter turn clockwise", "{x} rotated by a quarter turn"]),
    "transpose": ("g", "g", lambda g: [list(r) for r in zip(*g)], ["the transpose of {x}", "{x} transposed", "{x} with rows and columns swapped"]),
}
SHIFT = ["If today is {d}, what day will it be in {n} days?", "If today is {d}, what day of the week is it {n} days from now?", "Today is {d}. Which day comes {n} days later?",
         "Suppose it's {d} today. What day is it after {n} days?", "It is {d}. What weekday will it be in {n} days' time?", "Say today is {d}: what day is it {n} days on?"]
ARC = ["Input: {a} Output: {b}.", "Here is an example. The input grid is {a} and the output grid is {b}.", "In this puzzle the input {a} becomes the output {b}.",
       "Example: input {a} -> output {b}.", "Training pair: {a} turns into {b}."]
ARCQ = {"diff": ["How many cells change?", "How many cells change from the input to the output?", "How many cells differ between the input and the output?",
                 "What number of cells changed?", "Count the cells that are different in the output."],
        "botrow": ["What is the last row of the output grid?", "What is the bottom row of the output?", "Give me the output grid's bottom row.", "Tell me the lowest row of the output."],
        "toprow": ["What is the top row of the output grid?", "What is the first row of the output?", "Give me the output's top row."],
        "tl": ["What is the top-left cell of the output grid?", "What number is in the top-left corner of the output?", "What is in the upper-left cell of the output grid?"],
        "zeros": ["How many cells of the output grid are 0?", "How many zeros does the output grid contain?", "How many empty cells does the output have?"]}
FINAL = {"n": ["is it even or odd", "is the result prime"], "w": [], "l": [], "d": []}
FRAMES = ["What is {q}?", "Tell me {q}.", "Could you work out {q}?", "I need {q}, please.", "Quick one: {q}?", "Please give me {q}.",
          "so um what's {q}", "{q}?", "Can you figure out {q} for me?", "Kindly provide {q}."]


def value(kind, rng):
    if kind in "wpv":
        return rng.choice({"w": WORDS, "p": list(PLURAL), "v": list(PAST)}[kind]), None
    if kind == "n":
        return rng.randint(11, 99), None
    if kind == "l":
        return [rng.randint(1, 60) for _ in range(rng.randint(3, 6))], None
    if kind == "d":
        return date(2026, 1, 1) + timedelta(rng.randint(0, 1500)), None
    if kind == "g":
        h, w = rng.randint(2, 4), rng.randint(2, 4)
        return [[rng.choice([0, 0, 0] + list(range(1, 10))) for _ in range(w)] for _ in range(h)], None
    return None, None


def show(v, kind):
    if kind in "wpv":
        return f"'{v}'"
    if kind in "lg":
        return str(v)
    if kind == "d":
        return f"{v.day} {v.strftime('%B')} {v.year}"
    return str(v)


def chain(rng, length):
    """A chain of operations whose types line up, applied to a starting value."""
    start = rng.choice("wnldggpv")
    ops, kind = [], start
    for _ in range(length):
        nxt = [k for k, o in OPS.items() if o[0] == kind and k not in ops]
        if not nxt:
            break
        k = rng.choice(nxt)
        ops.append(k)
        kind = OPS[k][1]
    return start, ops


STEPS = ["Then give me {p}.", "Now work out {p}.", "After that, what is {p}?", "Next, tell me {p}.", "And then {p}?", "Then I need {p}."]
REFS = ["it", "that", "the result", "that number"]


def make(rng):
    """One step: a frame around the phrase. Several steps: 'Take X.' then one sentence per step, each
    referring back to the previous value ('it', 'that', 'the result')."""
    start, ops = chain(rng, rng.choice((1, 1, 2, 2, 3)))
    v, _ = value(start, rng)
    ans, fams, parts, canon = v, [], [], []
    for i, k in enumerate(ops):
        form = rng.choice(OPS[k][3])
        x = show(v, start) if i == 0 else rng.choice({"w": ["it", "that", "the result", "that word"], "g": ["it", "that grid", "the result", "the new grid"], "l": ["it", "that", "that row", "the result"]}.get(OPS[ops[i - 1]][1], REFS))
        p = form.format(x=x)
        canon.append(OPS[k][3][0].format(x=x))
        ans = OPS[k][2](ans)
        ans = int(ans) if isinstance(ans, float) and ans == int(ans) else ans
        fams.append(f"{k}:{form}")
        parts.append(p)
    frame = rng.choice(FRAMES)
    step = rng.choice(STEPS)
    say = lambda ps: frame.format(q=ps[0]) + "".join(" " + step.format(p=p) for p in ps[1:])
    q, twin = say(parts), say(canon)
    if len(ops) > 1:
        frame += " / " + step
    expect = answer(ans, ops)
    return {"turns": [q], "twin": [twin], "expect": expect, "ops": ops, "families": fams, "frame": frame,
            "held": any(held(f) for f in fams if f.split(":", 1)[1] != OPS[f.split(":")[0]][3][0]) or held(frame), "steps": len(ops)}


def answer(ans, ops):
    ans = int(ans) if isinstance(ans, float) and ans == int(ans) else ans
    return [ans.lower() if isinstance(ans, str) and ops[-1] == "rev" else str(ans)] + ([words(ans)] if isinstance(ans, int) and 0 <= ans < 1000 else [])


def tail(rng, ans, kind, plain):
    """Zero or one follow-up step on a value ("How many letters does that have?")."""
    nxt = [k for k, o in OPS.items() if o[0] == kind]
    if not nxt or rng.random() < 0.4:
        return "", "", ans, [], []
    k = rng.choice(nxt)
    form = rng.choice(OPS[k][3])
    step = rng.choice(STEPS)
    ref = rng.choice(["it", "that", "the result"])
    return " " + step.format(p=form.format(x=ref)), " " + step.format(p=OPS[k][3][0].format(x=ref)), OPS[k][2](ans), [k], [f"{k}:{form}"]


def make_shift(rng):
    d, n = rng.choice(DAYS), rng.randint(1, 30)
    form = rng.choice(SHIFT)
    ans = DAYS[(DAYS.index(d) + n) % 7]
    t, tw, ans, ops, fams = tail(rng, ans, "w", True)
    return {"turns": [form.format(d=d, n=n) + t], "twin": [SHIFT[0].format(d=d, n=n) + tw], "expect": answer(ans, ["shift"] + ops), "ops": ["shift"] + ops,
            "families": [f"shift:{form}"] + fams, "frame": "shift", "held": held(form) and form != SHIFT[0] or any(held(f) for f in fams if f.split(":", 1)[1] != OPS[f.split(":")[0]][3][0]), "steps": 1 + len(ops)}


def make_arc(rng):
    a, _ = value("g", rng)
    tf = rng.choice(["flipx", "flipy", "rot", "transpose"])
    b = OPS[tf][2](a)
    q = rng.choice(list(ARCQ))
    form, pre = rng.choice(ARCQ[q]), rng.choice(ARC)
    ans = sum(x != y for r, s in zip(a, b) for x, y in zip(r, s)) if q == "diff" else OPS[q][2](b) if len(a) == len(b) or q != "diff" else None
    if q == "diff" and len(a) != len(b):
        return make_arc(rng)
    t, tw, ans, ops, fams = tail(rng, ans, "l" if q.endswith("row") else "n", True)
    text = pre.format(a=a, b=b)
    return {"turns": [text + " " + form + t], "twin": [ARC[0].format(a=a, b=b) + " " + ARCQ[q][0] + tw], "expect": answer(ans, [q] + ops), "ops": ["arc-" + q] + ops,
            "families": [f"arc:{pre}", f"arcq:{form}"] + fams, "frame": "arc",
            "held": held(pre) and pre != ARC[0] or held(form) and form != ARCQ[q][0] or any(held(f) for f in fams if f.split(":", 1)[1] != OPS[f.split(":")[0]][3][0]), "steps": 1 + len(ops)}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    rng = random.Random(7)
    cases = [(make if i % 5 < 3 else make_arc if i % 5 == 3 else make_shift)(rng) for i in range(n)]
    (HERE / "dev/families.json").write_text(json.dumps(cases, default=str))
    held_n = sum(c["held"] for c in cases)
    print(f"{n} cases, {held_n} touch a held-out family; steps", {s: sum(c['steps'] == s for c in cases) for s in (1, 2, 3)})


if __name__ == "__main__":
    main()
