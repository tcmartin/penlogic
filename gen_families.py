"""Paraphrase families of multi-step requests with known answers (synthetic data for spot.py).

    python3 -S gen_families.py [N]      writes dev/families.json

Each case is built from: a setup (none, memory, tool result, story, list examples), a chain of one to three
operations, a wording of each operation drawn from its phrasing family, and a sentence frame. Answers are
computed here, independently of the parser. Every case records its families, so whole families can be held
out: `held` marks phrasings and frames whose sha1 puts them in the held-out fifth.
"""
import hashlib, json, random, sys
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from pipeline import words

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
    "shift": ("t", "w", lambda d: DAYS[(DAYS.index(d[0]) + d[1]) % 7], ["the day {x}"]),
}
FINAL = {"n": ["is it even or odd", "is the result prime"], "w": [], "l": [], "d": []}
FRAMES = ["What is {q}?", "Tell me {q}.", "Could you work out {q}?", "I need {q}, please.", "Quick one: {q}?", "Please give me {q}.",
          "so um what's {q}", "{q}?", "Can you figure out {q} for me?", "Kindly provide {q}."]


def value(kind, rng):
    if kind == "w":
        return rng.choice(WORDS), None
    if kind == "n":
        return rng.randint(11, 99), None
    if kind == "l":
        return [rng.randint(1, 60) for _ in range(rng.randint(3, 6))], None
    if kind == "d":
        return date(2026, 1, 1) + timedelta(rng.randint(0, 1500)), None
    return None, None


def show(v, kind):
    if kind == "w":
        return f"'{v}'"
    if kind == "l":
        return "[" + ", ".join(map(str, v)) + "]"
    if kind == "d":
        return f"{v.day} {v.strftime('%B')} {v.year}"
    return str(v)


def chain(rng, length):
    """A chain of operations whose types line up, applied to a starting value."""
    start = rng.choice("wnld")
    ops, kind = [], start
    for _ in range(length):
        nxt = [k for k, o in OPS.items() if o[0] == kind and k != "shift" and k not in ops]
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
    ans, fams, parts = v, [], []
    for i, k in enumerate(ops):
        form = rng.choice(OPS[k][3])
        x = show(v, start) if i == 0 else rng.choice(REFS if OPS[ops[i - 1]][1] != "w" else ["it", "that", "the result", "that word"])
        p = form.format(x=x)
        ans = OPS[k][2](ans)
        ans = int(ans) if isinstance(ans, float) and ans == int(ans) else ans
        fams.append(f"{k}:{form}")
        parts.append(p)
    frame = rng.choice(FRAMES)
    if len(ops) == 1:
        q = frame.format(q=parts[0])
    else:
        step = rng.choice(STEPS)
        q = frame.format(q=parts[0]) + " " + " ".join(step.format(p=p) for p in parts[1:])
        frame += " / " + step
    expect = [ans.lower() if isinstance(ans, str) and ops[-1] == "rev" else str(ans)] + ([words(ans)] if isinstance(ans, int) and 0 <= ans < 1000 else [])
    return {"turns": [q], "expect": expect, "ops": ops, "families": fams, "frame": frame,
            "held": any(held(f) for f in fams) or held(frame), "steps": len(ops)}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    rng = random.Random(7)
    cases = [make(rng) for _ in range(n)]
    (HERE / "dev/families.json").write_text(json.dumps(cases, default=str))
    held_n = sum(c["held"] for c in cases)
    print(f"{n} cases, {held_n} touch a held-out family; steps", {s: sum(c['steps'] == s for c in cases) for s in (1, 2, 3)})


if __name__ == "__main__":
    main()
