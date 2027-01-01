"""ws-blind-7: blind held-out cross-module cases, written from ws/cases.py and the raw data only.

Every expected answer is computed here from ground truth: the Imagenette folder label (plus
hand-written common-knowledge facts about the class), shapes.json, the digit in the recording's
file name, grid rules defined in this file, and plain Python. Nothing comes from system output.
"""
import sys
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ws.cases import (C, AREA, photo, shapes, wav, words, letters, vowels, biggest, ncol, nshape,
                      json_grid, cnt, nz, flipH, flipV, transpose, scale2)

CASES7 = []


def add(text, expect, mods, **k):
    CASES7.append(C(f"y{len(CASES7) + 1}", text, expect, mods, **k))


# ---------------------------------------------------------------- small helpers
def wd(d):
    return d.strftime("%A")


def dstr(d):
    return f"{d:%A} {d.day} {d:%B} {d.year}"


def area(s):
    return AREA[s["shape"]] * s["size"] ** 2


def big_unique(sh):
    a = sorted((area(s) for s in sh), reverse=True)
    assert len(a) < 2 or a[0] >= 1.15 * a[1], ("biggest shape is not clear", sh)
    return biggest(sh)


def small_unique(sh):
    a = sorted(area(s) for s in sh)
    assert len(a) < 2 or a[1] >= 1.15 * a[0], ("smallest shape is not clear", sh)
    return min(sh, key=area)


SIDES = {"triangle": 3, "square": 4, "circle": 0}


def yn(b):
    return "yes" if b else "no"


def money(x):
    x = round(x, 2)
    if x == int(x):
        return [f"${int(x)}", str(int(x)), f"{int(x)}.00"]
    return [f"${x:.2f}", f"{x:.2f}"] + ([f"{x:.1f}"] if round(x, 1) == x else [])


def isprime(n):
    return n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1))


def wordsx(n):
    """Spelled-out number with and without 'and'."""
    w = words(n)
    return [w, w.replace(" and ", " ")] if " and " in w else [w]


# ---------------------------------------------------------------- grid rules
def rot90(g):
    return [list(r) for r in zip(*g[::-1])]


def rot180(g):
    return [list(r[::-1]) for r in g[::-1]]


def rot270(g):
    return [list(r) for r in zip(*g)][::-1]


def anti(g):
    return rot180(transpose(g))


def ident(g):
    return [list(r) for r in g]


def gravity(g):
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for c in range(w):
        col = [g[r][c] for r in range(h) if g[r][c]]
        for i, v in enumerate(reversed(col)):
            out[h - 1 - i][c] = v
    return out


def gravity_up(g):
    return flipV(gravity(flipV(g)))


def gravity_left(g):
    return [[v for v in r if v] + [0] * sum(v == 0 for v in r) for r in g]


def gravity_right(g):
    return flipH(gravity_left(flipH(g)))


def mirror_right(g):
    return [list(r) + list(r[::-1]) for r in g]


def mirror_down(g):
    return ident(g) + ident(g[::-1])


def tile_right(g):
    return [list(r) + list(r) for r in g]


def tile_down(g):
    return ident(g) + ident(g)


def shift_right(g):
    return [list(r[-1:]) + list(r[:-1]) for r in g]


def shift_left(g):
    return [list(r[1:]) + list(r[:1]) for r in g]


def shift_down(g):
    return ident(g[-1:]) + ident(g[:-1])


def crop(g):
    rows = [i for i, r in enumerate(g) if any(r)]
    cols = [j for j in range(len(g[0])) if any(r[j] for r in g)]
    return [list(g[i][cols[0]:cols[-1] + 1]) for i in range(rows[0], rows[-1] + 1)]


def border8(g):
    h, w = len(g), len(g[0])
    return [[8 if i in (0, h - 1) or j in (0, w - 1) else g[i][j] for j in range(w)] for i in range(h)]


def swap(a, b):
    return lambda g: [[b if x == a else a if x == b else x for x in r] for r in g]


def fill_rows(g):
    return [[r[0]] * len(r) if r[0] and r[0] == r[-1] else list(r) for r in g]


def colfill(g):
    return [[g[0][j] if g[0][j] else g[i][j] for j in range(len(g[0]))] for i in range(len(g))]


def invert(g):
    c = max(x for r in g for x in r)
    return [[0 if x else c for x in r] for r in g]


LIBRARY = [ident, flipH, flipV, transpose, rot90, rot180, rot270, anti, gravity, gravity_up,
           gravity_left, gravity_right, mirror_right, mirror_down, tile_right, tile_down, scale2,
           shift_right, shift_left, shift_down, crop, border8, fill_rows, colfill, invert]

GT = {}


def task(name, f, demos, test):
    GT[name] = ([(d, f(d)) for d in demos], test, f(test))


task("rot90", rot90, [[[1, 2, 0], [0, 0, 0], [0, 0, 3]], [[4, 0, 0], [4, 5, 0], [0, 0, 0]]],
     [[0, 6, 0], [0, 6, 0], [7, 0, 0]])
task("gravity", gravity, [[[1, 0, 2], [0, 0, 0], [0, 3, 0]], [[0, 4, 0, 0], [5, 0, 0, 0], [0, 0, 0, 6], [0, 4, 0, 0]]],
     [[2, 0, 1, 0], [0, 3, 0, 0], [2, 0, 0, 5], [0, 0, 0, 0]])
task("mirrorR", mirror_right, [[[1, 2], [0, 3]], [[4, 0, 0], [0, 5, 6]]],
     [[7, 0, 1], [0, 2, 0], [3, 3, 0]])
task("border", border8, [[[0, 0, 0], [0, 1, 0], [0, 0, 0]], [[2, 0, 0, 0], [0, 0, 3, 0], [0, 0, 0, 0], [0, 4, 0, 0]]],
     [[0, 0, 0, 0, 0], [0, 1, 0, 2, 0], [3, 0, 0, 0, 0], [0, 0, 4, 0, 0], [0, 0, 0, 0, 5]])
task("swap12", swap(1, 2), [[[1, 2, 0], [2, 2, 1]], [[0, 1, 3], [1, 0, 2]]],
     [[2, 1, 1], [0, 2, 3], [1, 1, 2]])
task("shiftR", shift_right, [[[1, 0, 0, 2], [0, 3, 0, 0]], [[4, 4, 0, 0], [0, 0, 0, 5], [6, 0, 0, 0]]],
     [[0, 7, 0, 1], [2, 0, 0, 0], [0, 0, 3, 3]])
task("crop", crop, [[[0, 0, 0, 0], [0, 1, 2, 0], [0, 3, 0, 0], [0, 0, 0, 0]],
                    [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 4, 4, 0], [0, 0, 0, 5, 0]]],
     [[0, 0, 0, 0, 0, 0], [0, 6, 0, 0, 0, 0], [0, 6, 6, 7, 0, 0], [0, 0, 0, 7, 0, 0], [0, 0, 0, 0, 0, 0]])
task("fillrow", fill_rows, [[[3, 0, 0, 3], [1, 0, 0, 2], [0, 0, 0, 0]], [[5, 0, 0, 5], [0, 0, 0, 0], [4, 0, 0, 4]]],
     [[6, 0, 0, 6], [2, 0, 0, 2], [7, 0, 0, 1], [0, 0, 0, 0]])
task("colfill", colfill, [[[0, 2, 0], [0, 0, 0], [0, 0, 0]], [[3, 0, 4, 0], [0, 0, 0, 0], [0, 0, 0, 0]]],
     [[5, 0, 0, 6, 5], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
task("invert", invert, [[[0, 3, 0], [3, 3, 0]], [[5, 0], [0, 0], [5, 5]]],
     [[0, 0, 7, 0], [7, 0, 0, 7], [0, 7, 0, 0]])
task("rot180", rot180, [[[1, 2, 0], [0, 0, 3]], [[4, 0], [0, 0], [5, 6]]],
     [[0, 9, 1], [2, 0, 0], [0, 3, 4]])
task("gleft", gravity_left, [[[0, 1, 0, 2], [3, 0, 0, 0], [0, 0, 4, 0]], [[0, 0, 5], [6, 0, 7]]],
     [[0, 2, 0, 3, 0], [0, 0, 0, 0, 8], [1, 0, 1, 0, 1], [0, 0, 0, 0, 0]])
task("tileD", tile_down, [[[1, 0, 2]], [[3, 4], [0, 5]]],
     [[6, 0], [0, 7], [8, 8]])
task("scale2b", scale2, [[[1, 2], [0, 3]], [[0, 4, 0]]],
     [[3, 0, 3], [0, 3, 1]])
task("flipV2", flipV, [[[1, 0, 0], [0, 2, 0], [0, 0, 0]], [[0, 3], [4, 0], [5, 5]]],
     [[6, 6, 0, 0], [0, 0, 7, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
task("transpose2", transpose, [[[1, 2, 3], [0, 0, 0]], [[4, 0], [5, 6], [0, 7]]],
     [[1, 0, 2], [0, 3, 0], [4, 5, 0], [0, 0, 6]])
task("swap35", swap(3, 5), [[[3, 5, 0], [0, 3, 3]], [[5, 5], [1, 3]]],
     [[3, 3, 5, 0], [5, 0, 1, 3]])
task("flipH3", flipH, [[[1, 2, 0, 0], [0, 0, 0, 3]], [[0, 4], [5, 0], [6, 6]]],
     [[7, 0, 0, 1, 0], [0, 2, 2, 0, 0], [0, 0, 0, 0, 9]])


def rows_slash(g):
    return " / ".join("".join(map(str, r)) for r in g)


def rows_lines(g, sep=" "):
    return "\n".join(sep.join(map(str, r)) for r in g)


def layout(name, style):
    """ARC-style demonstrations in several natural layouts."""
    pairs, test, _ = GT[name]
    out = []
    if style == 0:
        for a, b in pairs:
            out.append(f"Before:\n{rows_lines(a)}\nAfter:\n{rows_lines(b)}\n")
        out.append(f"Now this one:\n{rows_lines(test)}")
    elif style == 1:
        out.append("Each line shows a grid turning into another grid (rows separated by slashes).")
        for a, b in pairs:
            out.append(f"{rows_slash(a)}  =>  {rows_slash(b)}")
        out.append(f"Puzzle: {rows_slash(test)}  =>  ?")
    elif style == 2:
        for i, (a, b) in enumerate(pairs, 1):
            out.append(f"Pair {i}: in = {json_grid(a)}, out = {json_grid(b)}")
        out.append(f"Question grid: {json_grid(test)}")
    else:
        for i, (a, b) in enumerate(pairs, 1):
            out.append(f"Input {i}\n{rows_lines(a, ' | ')}\nOutput {i}\n{rows_lines(b, ' | ')}\n")
        out.append(f"Test\n{rows_lines(test, ' | ')}")
    return "\n".join(out)


def gout(name):
    return GT[name][2]


# ==================================================================== photos + language / knowledge
p, lab = photo("tench", 41)
add("What sort of animal is in this picture: a fish, a bird, a dog or a cat? Write your answer backwards.",
    "hsif", ["vision", "flow"], image=p)

p, lab = photo("English springer", 133)
add("How many legs does the animal in this photo normally have? Multiply that by 3.",
    "12", ["vision", "flow"], image=p)

p, lab = photo("French horn", 222)
add("This instrument belongs to which family: strings, woodwind, brass or percussion? Answer in capital letters.",
    "BRASS", ["vision", "flow"], image=p)

p, lab = photo("gas pump", 91)
add("What does the machine in this photo put into cars? One word please, spelled backwards.",
    ["leuf", "sag", "lortep", "enilosag", "lesieid"], ["vision", "flow"], image=p)

p, lab = photo("church", 301)
assert lab == "church"
add("Is the building in the photo normally used for religious worship? If it is, add the number of letters in "
    "its name to 20. If not, take them away from 20.", str(20 + letters(lab)), ["vision", "flow"], image=p)

p, lab = photo("golf ball", 199)
add("Which sport is the thing in this photo made for? Count the vowels in the name of that sport.",
    [str(vowels("golf")), words(vowels("golf"))], ["vision", "flow"], image=p)

p, lab = photo("parachute", 88)
add("Does the thing in this picture slow a fall down or speed it up? Give me the key word (slow or speed), spelled backwards.",
    "wols", ["vision", "flow"], image=p)

p, lab = photo("garbage truck", 150)
add("Would you expect the truck in this picture to collect rubbish or to deliver milk?",
    ["rubbish", "garbage", "trash", "waste"], ["vision", "flow"], image=p)

p, lab = photo("cassette player", 45)
add("If the gadget in this photo plays tapes, tell me how many letters are in its name (ignore spaces). "
    "If it doesn't, just say 0.", str(letters(lab)), ["vision", "flow"], image=p)

p, lab = photo("chain saw", 177)
add("If the tool in this photo is mainly used for cutting wood, what is 7 times 8? If it's for something else, what is 7 plus 8?",
    "56", ["vision", "flow"], image=p)

p, lab = photo("tench", 301)
add("How many legs does the creature in this picture have? Add 9 to that.", "9", ["vision", "flow"], image=p)

p, lab = photo("golf ball", 333)
d0 = date(2027, 1, 11)
add(f"Today is {dstr(d0)}. If the photo shows a piece of sports equipment, my next match is 9 days from now; "
    "otherwise it's 4 days from now. What day of the week is the match?",
    wd(d0 + timedelta(days=9)), ["vision", "flow"], image=p)

p, lab = photo("French horn", 61)
nv = "".join(c for c in lab if c.lower() not in "aeiou")
add("Write the name of the instrument in the picture with all the vowels taken out.",
    [nv, nv.replace(" ", "")], ["vision", "flow"], image=p)

p, lab = photo("parachute", 199)
add("In the name of the object in this photo, how many letters are either 'a' or 'u'?",
    str(lab.count("a") + lab.count("u")), ["vision", "flow"], image=p)

p, lab = photo("church", 250)
add("Take the one-word name of the building in this photo and put its letters in alphabetical order.",
    "".join(sorted(lab)), ["vision", "flow"], image=p)

p, lab = photo("gas pump", 222)
add("What's in the picture? Give me the two-word name, but with the words swapped around.",
    " ".join(lab.split()[::-1]), ["vision", "flow"], image=p)

# ==================================================================== shape pictures + maths / language
p, sh = shapes(0)
add("Add up the straight sides of every shape in this picture (a circle has none).",
    str(sum(SIDES[s["shape"]] for s in sh)), ["vision", "maths"], image=p)

p, sh = shapes(3)
add("Say each circle in this picture is worth $2.50 and each square is worth $4. What are all the shapes together worth?",
    money(2.5 * nshape(sh, "circle") + 4 * nshape(sh, "square") + 0 * nshape(sh, "triangle")),
    ["vision", "maths"], image=p)

p, sh = shapes(13)
rep = [c for c in {s["colour"] for s in sh} if ncol(sh, c) > 1]
assert len(rep) == 1
add("Only one colour appears on more than one shape here. Multiply the number of letters in that colour by the total number of shapes.",
    str(letters(rep[0]) * len(sh)), ["vision", "flow"], image=p)

p, sh = shapes(7)
dd = nshape(sh, "square") - nshape(sh, "circle")
assert dd > 0
add("How many more squares than circles are in this image? Answer with a word, not a digit.",
    words(dd), ["vision", "flow"], image=p)

p, sh = shapes(11)
add("What percentage of the shapes in this picture are yellow? Round to the nearest whole number.",
    [f"{round(100 * ncol(sh, 'yellow') / len(sh))}%", str(round(100 * ncol(sh, 'yellow') / len(sh)))],
    ["vision", "maths"], image=p)

p, sh = shapes(16)
add("I'll pay you 3 cents for every square in this picture and 5 cents for every shape that isn't a square. "
    "How many cents do I owe you?",
    str(3 * nshape(sh, "square") + 5 * (len(sh) - nshape(sh, "square"))), ["vision", "maths"], image=p)

p, sh = shapes(19)
cc = max({s["colour"] for s in sh}, key=lambda c: ncol(sh, c))
assert sorted((ncol(sh, c) for c in {s["colour"] for s in sh}), reverse=True)[1] < ncol(sh, cc)
add("Which colour is used most often in this picture? Spell it backwards.", cc[::-1], ["vision", "flow"], image=p)

p, sh = shapes(21)
b = big_unique(sh)
add("Describe the largest shape in this picture in two words, colour first (like 'red circle').",
    f"{b['colour']} {b['shape']}", ["vision", "flow"], image=p)

p, sh = shapes(23)
k = sum(s["colour"] not in ("yellow", "orange") for s in sh)
add("How many shapes here are neither yellow nor orange? Multiply that by 15.", str(k * 15), ["vision", "flow"], image=p)

p, sh = shapes(2)
add("List the colours in this picture in alphabetical order, separated by spaces.",
    " ".join(sorted({s["colour"] for s in sh})), ["vision", "flow"], image=p)

p, sh = shapes(22)
assert len({s["shape"] for s in sh}) == 1
add("All the shapes in this picture are the same kind. How many corners do they have between them?",
    str(SIDES[sh[0]["shape"]] * len(sh)), ["vision", "maths"], image=p)

p, sh = shapes(14)
s0 = small_unique(sh)
add("Look at the smaller of the two shapes. How many letters are in its colour, times 7?",
    str(letters(s0["colour"]) * 7), ["vision", "flow"], image=p)

p, sh = shapes(18)
b = big_unique(sh)
add("Take the biggest shape in the picture. Add its number of sides to the number of shapes that share its colour (count it too).",
    str(SIDES[b["shape"]] + ncol(sh, b["colour"])), ["vision", "maths"], image=p)

p, sh = shapes(12)
fr = Fraction(ncol(sh, "yellow"), len(sh))
add("What fraction of the shapes in this image are yellow? Simplify it.",
    [f"{fr.numerator}/{fr.denominator}", f"{float(fr) * 100:g}%", "three quarters", "three-quarters"],
    ["vision", "maths"], image=p)
assert fr == Fraction(3, 4)

p, sh = shapes(15)
add("Is there a green shape anywhere in this picture? If there isn't, tell me the number of shapes squared. "
    "If there is, tell me the number of shapes cubed.",
    str(len(sh) ** (3 if ncol(sh, "green") else 2)), ["vision", "flow"], image=p)

p, sh = shapes(10)
b = big_unique(sh)
add("There are two shapes here. Take the colour of the bigger one and write its first letter three times, with no spaces.",
    b["colour"][0] * 3, ["vision", "flow"], image=p)

# ==================================================================== speech + maths / language / code
w, d = wav(6, "lucas", 0)
add("Listen to the number. If I buy that many coffees at $3.75 each, how much do I pay?",
    money(d * 3.75), ["speech", "maths"], audio=w)

w, d = wav(9, "george", 3)
add("How many whole numbers divide the spoken number exactly (count 1 and the number itself)?",
    str(sum(d % i == 0 for i in range(1, d + 1))), ["speech", "maths"], audio=w)

w, d = wav(4, "yweweler", 1)
d0 = date(2027, 1, 15)
add(f"The speaker says a digit. What day of the week is that many days after {dstr(d0)}?",
    wd(d0 + timedelta(days=d)), ["speech", "flow"], audio=w)

w, d = wav(7, "jackson", 4)
nxt = next(n for n in range(d + 1, 100) if isprime(n))
add("What's the first prime number bigger than the number in the recording?", str(nxt), ["speech", "maths"], audio=w)

w, d = wav(2, "theo", 1)
add("Write the spoken digit as a word in capitals, doubling every letter (so 'AB' would become 'AABB').",
    "".join(c * 2 for c in words(d).upper()), ["speech", "flow"], audio=w)

w, d = wav(0, "nicolas", 2)
add("Multiply 487 by the number you hear, then add 13.", str(487 * d + 13), ["speech", "maths"], audio=w)

w, d = wav(8, "george", 0)
fruit = "apple kiwi mango pear plum fig lime date grape peach".split()
add("Here's my shopping list: apple, kiwi, mango, pear, plum, fig, lime, date, grape, peach. "
    "Which item sits at the position given by the spoken digit (the first item is position 1)?",
    fruit[d - 1], ["speech", "flow"], audio=w)

w, d = wav(5, "theo", 3)
add("Work out the rule: f(1) = 2, f(2) = 5, f(3) = 10, f(4) = 17. Write it as code and run it on the digit in the audio.",
    str(d * d + 1), ["speech", "code"], audio=w)

w, d = wav(3, "lucas", 4)
add("Write 'ha' as many times as the spoken number, with no spaces. How many letters is that?",
    str(2 * d), ["speech", "flow"], audio=w)

w, d = wav(1, "yweweler", 0)
add("If the number in this clip is odd, name the capital of France. If it's even, name the capital of Italy.",
    "Paris" if d % 2 else "Rome", ["speech", "flow"], audio=w)

w, d = wav(6, "nicolas", 4)
add(f"Figure out the rule from [1, 2, 3] -> 6, [4, 4] -> 16, [2, 5] -> 10, then apply it to a list made of "
    "the spoken digit followed by 3 and 2.", str(d * 3 * 2), ["speech", "code"], audio=w)

w, d = wav(9, "jackson", 0)
add("A rectangle is 12 cm long, and its width in cm is the number you hear. What's its perimeter?",
    [str(2 * (12 + d)), f"{2 * (12 + d)} cm"], ["speech", "maths"], audio=w)

w, d = wav(2, "nicolas", 4)
add("Start with 100 and halve it as many times as the recording says. What's left?",
    str(100 / 2 ** d).rstrip("0").rstrip("."), ["speech", "maths"], audio=w)

w, d = wav(5, "jackson", 1)
add("Is the spoken digit bigger than the number of letters in the word 'cat'? Just yes or no.",
    yn(d > 3), ["speech", "flow"], audio=w)

w, d = wav(4, "george", 2)
ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX"}
add("Give me the number spoken in this recording as a Roman numeral.", ROMAN[d], ["speech", "flow"], audio=w)

w, d = wav(8, "yweweler", 3)
add("Convert the spoken digit to binary.", bin(d)[2:], ["speech", "maths"], audio=w)

# ==================================================================== maths + language / dates / memory
add("Jun earns $18 an hour. She works 7.5 hours on Monday and 6 hours on Tuesday. Write her total pay for the two days in words.",
    wordsx(int(18 * 13.5)) + [words(int(18 * 13.5)) + " dollars"], ["maths", "flow"])

add("A train leaves at 9:47 in the morning and the trip takes 2 hours 38 minutes. What time does it get in?",
    ["12:25"], ["maths", "flow"])

ps = [n for n in range(2, 20) if isprime(n)]
add("Add up every prime number below 20, then add up the digits of the result.",
    str(sum(map(int, str(sum(ps))))), ["maths", "flow"])

add("Solve x^2 - 5x + 6 = 0. Write the larger solution as a word.", "three", ["maths", "flow"])

d0 = date(2027, 3, 1)
add(f"{d0:%B} {d0.day}, {d0.year} is a {wd(d0)}. What day of the week is it 100 days later?",
    wd(d0 + timedelta(days=100)), ["maths", "flow"])

add("My budget is $50. A jacket I like costs $80, but it's 25% off, and there's an extra 10% off the sale price at the till. "
    "How much more than my budget is it?", money(80 * 0.75 * 0.9 - 50), ["maths", "flow"])

lst = [14, 9, 27, 3, 18]
add("Take the numbers 14, 9, 27, 3 and 18. Put them in order and find the middle one, then multiply it by how many odd numbers are in the list.",
    str(sorted(lst)[2] * sum(x % 2 for x in lst)), ["maths", "flow"])

add("Cara is 7. Ben is twice Cara's age, and Anna is 3 years older than Ben. How old is the oldest of the three?",
    str(2 * 7 + 3), ["maths", "flow"])

add("Work out 17% of 300 minus 3% of 700. Write the answer as a word, then spell that word backwards.",
    words(int(0.17 * 300 + 0.5) - 21)[::-1], ["maths", "flow"])
assert int(0.17 * 300 + 0.5) - 21 == 30

add("Counting both the first and the last day, how many days are there from March 14 to April 2 of the same year?",
    str((date(2027, 4, 2) - date(2027, 3, 14)).days + 1), ["maths", "flow"])

add("My three cats are 4, 9 and 11 years old. My dog's age is the average of theirs. How many years until the dog turns 12?",
    str(12 - (4 + 9 + 11) // 3), ["maths", "flow"])

add("Find the lowest common multiple of 12 and 18. Which month is it that many days after 1 January 2027?",
    (date(2027, 1, 1) + timedelta(days=36)).strftime("%B"), ["maths", "flow"])

# ==================================================================== code + language / maths
add("From these examples, 'apple' -> 'Apple', 'zebra' -> 'Zebra', 'moon' -> 'Moon', work out the rule and use it on 'river'. "
    "How many capital letters does the result have, plus how many vowels?", str(1 + vowels("river")), ["code", "flow"])

add("f(0) = 3, f(1) = 5, f(2) = 7, f(10) = 23. Write f as code. What is f(f(2))?",
    str(2 * (2 * 2 + 3) + 3), ["code", "maths"])

ev = [x for x in [12, 15, 18, 21, 24] if x % 2 == 0]
add("Here's what a function does: [4, 7, 2, 9] -> [4, 2], [1, 6, 3] -> [6], [8, 8, 5] -> [8, 8]. "
    "Run the same function on [12, 15, 18, 21, 24] and add up what comes out.", str(sum(ev)), ["code", "maths"])

add("Examples: 'hello' -> 'elloh', 'pig' -> 'igp', 'stone' -> 'tones'. Write a function for this and apply it to 'planet', then put the answer in capitals.",
    "LANETP", ["code", "flow"])

run = [3, 1, 4, 1, 5]
add("A function turns [1, 2, 3, 4] into [1, 3, 6, 10], [5, 5] into [5, 10] and [2, 0, 7] into [2, 2, 9]. "
    "What is the last number it gives for [3, 1, 4, 1, 5]?", str(sum(run)), ["code", "flow"])

add("'banana' -> 3, 'sky' -> 0, 'idea' -> 3, 'queue' -> 4. Code up the rule and run it on 'education'.",
    str(vowels("education")), ["code", "flow"])

add("Given f(2) = 8, f(3) = 27 and f(5) = 125, is f(4) bigger than 60? Answer yes or no, then give f(4).",
    "64", ["code", "flow"])

fib = [1, 1]
while len(fib) < 12:
    fib.append(fib[-1] + fib[-2])
add("Spot the pattern and write a function: f(1) = 1, f(2) = 1, f(3) = 2, f(4) = 3, f(5) = 5, f(6) = 8. What's f(12)?",
    str(fib[11]), ["code", "maths"])

add("Examples: 'red green blue' -> 'blue green red', 'one two' -> 'two one'. Apply the same function to 'the quick brown fox'.",
    " ".join("the quick brown fox".split()[::-1]), ["code", "flow"])

add("Learn this from the examples and code it: [3, 9, 4] -> 6, [10, 2, 7, 1] -> 9, [5, 5] -> 0. What does [14, 3, 22, 8] give?",
    str(22 - 3), ["code", "maths"])

add("'hello world' -> 'hw', 'good morning sunshine' -> 'gms'. Write a function that does this and run it on 'portable network graphics'.",
    "png", ["code", "flow"])

add("f('abc') = 'aabbcc' and f('xy') = 'xxyy'. Work out f('dog'), then reverse it.",
    "".join(c * 2 for c in "dog")[::-1], ["code", "flow"])

add("f(3) = 1, f(10) = 0, f(7) = 1, f(4) = 0, f(0) = 0. Write f, then apply it to 17 + 28.", str((17 + 28) % 2), ["code", "maths"])

add("12 -> 3, 305 -> 8, 9999 -> 36, 40 -> 4. Write the function and apply it to 2 to the power 16.",
    str(sum(map(int, str(2 ** 16)))), ["code", "maths"])

# ==================================================================== ARC grids + language / maths
o = gout("rot90")
add(layout("rot90", 0) + "\nWhat do you get if you add up the numbers in the top row of the answer?",
    str(sum(o[0])), ["arc", "flow"])

o = gout("gravity")
add(layout("gravity", 2) + "\nSolve it. How many non-zero cells end up in the bottom row?",
    str(sum(1 for x in o[-1] if x)), ["arc", "flow"])

o = gout("mirrorR")
add(layout("mirrorR", 1) + "\nHow many zeros does the finished grid contain?", str(cnt(o, 0)), ["arc", "flow"])

o = gout("border")
add(layout("border", 3) + "\nCount the 8s in the output and double that.", str(cnt(o, 8) * 2), ["arc", "flow"])

o = gout("swap12")
add(layout("swap12", 0) + "\nIn the output, how many more 2s are there than 1s?", str(cnt(o, 2) - cnt(o, 1)), ["arc", "flow"])

o = gout("shiftR")
add(layout("shiftR", 2) + "\nWhat number sits in the top-right corner of the answer grid?", str(o[0][-1]), ["arc", "flow"])

o = gout("crop")
add(layout("crop", 0) + "\nHow big is the output grid? Answer as rows x columns.",
    [f"{len(o)}x{len(o[0])}", f"{len(o)} x {len(o[0])}", f"{len(o)} by {len(o[0])}"],
    ["arc", "flow"])

o = gout("fillrow")
add(layout("fillrow", 3) + "\nIf every non-zero cell in the output costs 25 cents, what does the whole output grid cost?",
    money(nz(o) * 0.25), ["arc", "maths"])

o = gout("colfill")
add(layout("colfill", 1) + "\nHow many 5s are in the answer?", str(cnt(o, 5)), ["arc", "flow"])

o = gout("invert")
add(layout("invert", 0) + "\nSolve it. Does the answer have more 7s or more 0s?",
    ["7s", "sevens"] if cnt(o, 7) > cnt(o, 0) else ["0s", "zeros", "zeroes"], ["arc", "flow"])
assert cnt(o, 7) != cnt(o, 0)

o = gout("rot180")
add(layout("rot180", 2) + "\nRead the bottom row of the output left to right as one number. What number is it?",
    str(int("".join(map(str, o[-1])))), ["arc", "flow"])
assert o[-1][0] != 0

o = gout("gleft")
add(layout("gleft", 3) + "\nHow many cells in the right-most column of the output are 0?",
    str(sum(r[-1] == 0 for r in o)), ["arc", "flow"])

o = gout("tileD")
add(layout("tileD", 1) + f"\nHow many rows does the output have? What day of the week is that many days after a Sunday?",
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][(len(o) - 1) % 7],
    ["arc", "flow"])

o = gout("scale2b")
add(layout("scale2b", 0) + "\nWhat's the total of all the numbers in the output?", str(sum(map(sum, o))), ["arc", "flow"])

o = gout("flipV2")
n = nz(o)
add(layout("flipV2", 2) + "\nLet n be the number of non-zero cells in the output. Solve 3x - n = 2x + 4.",
    str(n + 4), ["arc", "maths"])

o = gout("transpose2")
add(layout("transpose2", 3) + "\nWhat value is in row 2, column 3 of the output (counting from 1, top-left)?",
    str(o[1][2]), ["arc", "flow"])

# ==================================================================== three or more skills
p, lab = photo("church", 355)
w, d = wav(5, "lucas", 2)
add("Multiply the number of letters in the name of the building in the photo by the digit you hear, then take away 10.",
    str(letters(lab) * d - 10), ["vision", "speech", "flow"], image=p, audio=w)

p, sh = shapes(1)
w, d = wav(3, "theo", 2)
add("Every shape in this picture costs twice the spoken number, in dollars. I pay for all of them with a $50 note. How much change do I get?",
    money(50 - len(sh) * 2 * d), ["vision", "speech", "maths"], image=p, audio=w)

p, lab = photo("golf ball", 71)
add("Here's a rule: 'dog' -> 'dgo', 'tea' -> 'aet', 'milk' -> 'iklm'. Apply it to the first word of what's shown in the photo.",
    "".join(sorted(lab.split()[0])), ["vision", "code", "flow"], image=p)

o = gout("gravity")
w, d = wav(6, "jackson", 3)
add(layout("gravity", 0) + "\nSolve the puzzle. Add the number of non-zero cells in the bottom row of the answer to the spoken digit.",
    str(sum(1 for x in o[-1] if x) + d), ["arc", "speech", "flow"], audio=w)

o = gout("rot90")
p, sh = shapes(8)
add(layout("rot90", 3) + "\nCount the 6s in the output and multiply by the number of shapes in the picture.",
    str(cnt(o, 6) * len(sh)), ["arc", "vision", "flow"], image=p)

add("Solve 7x - 4 = 3x + 24. Then learn f from f(2) = 5, f(4) = 9, f(6) = 13 and work out f(x). "
    "Subtract the number of letters in 'elephant'.", str((2 * 7 + 1) - letters("elephant")), ["maths", "code", "flow"])

w, d = wav(9, "lucas", 1)
add("Book prices follow a rule: f(1) = $4, f(2) = $7, f(3) = $10. Let n be the spoken digit. "
    "What do three books priced at f(n) cost?",
    money(3 * (3 * d + 1)), ["speech", "code", "maths"], audio=w)

p, lab = photo("cassette player", 213)
add("A sign maker charges $1.20 per letter. How much would a sign with the two-word name of the object in this photo cost (spaces are free)?",
    money(1.2 * letters(lab)), ["vision", "maths", "flow"], image=p)

p, sh = shapes(4)
lst = [nshape(sh, "circle"), nshape(sh, "square"), nshape(sh, "triangle")]
add("A function does this: [3, 1, 2] -> 3, [5] -> 5, [2, 2, 9, 1] -> 9. Build the list [circles, squares, triangles] "
    "by counting the shapes in the picture, and run the function on it.",
    str(max(lst)), ["vision", "code", "flow"], image=p)

o = gout("swap12")
add(layout("swap12", 2) + "\nTake the first row of the output as a list and apply the rule [1, 2, 3] -> [3, 2, 1], [4, 0] -> [0, 4]. "
    "What is the first number of the result?", str(o[0][::-1][0]), ["arc", "code", "flow"])

p, lab = photo("parachute", 251)
w, d = wav(7, "george", 1)
add("Is the thing in the photo alive? If it is, multiply the spoken digit by 10. If it isn't, multiply it by 100.",
    str(d * 100), ["vision", "speech", "flow"], image=p, audio=w)

w, d = wav(3, "yweweler", 4)
add("A plant is 4 cm tall and grows 1.5 cm a day. How tall is it, in millimetres, after the number of days said in the recording?",
    [str(int((4 + 1.5 * d) * 10)), f"{int((4 + 1.5 * d) * 10)} mm"], ["speech", "maths", "flow"], audio=w)

p, sh = shapes(6)
d0 = date(2027, 2, 4)
add(f"It's {dstr(d0)}. I'm going to water one plant a day, one for each shape in this picture, starting tomorrow. "
    "On what day of the week do I water the last one?", wd(d0 + timedelta(days=len(sh))), ["vision", "flow", "maths"], image=p)

o = gout("mirrorR")
add(layout("mirrorR", 0) + "\nSolve it, then treat the output's first row as a list and learn this rule: [1, 2, 3] -> 6, [4, 0, 4] -> 8. "
    "What does the rule give for that row?", str(sum(o[0])), ["arc", "code", "flow"])

p, lab = photo("French horn", 141)
w, d = wav(1, "jackson", 2)
add("Remember two things: my locker code is 4 and my bike lock code is 9. Now, if the instrument in this picture is made of brass, "
    "add my bike lock code to the spoken digit; otherwise add my locker code to it.",
    str(9 + d), ["vision", "speech", "flow"], image=p, audio=w)

add("Tickets cost $14 for adults and $9 for children. We bought 3 adult tickets and some children's tickets and paid $78 in total. "
    "Write a function that returns the total cost for a adults and c children, then tell me how many children's tickets we bought.",
    str((78 - 42) // 9), ["maths", "code", "flow"])

o = gout("border")
add(layout("border", 1) + "\nThe number of 8s in the output is my age today. How old will I be exactly three years from today?", str(cnt(o, 8) + 3), ["arc", "maths", "flow"])

w, d = wav(0, "theo", 1)
p, lab = photo("chain saw", 266)
add("Add the spoken digit to the number of letters in the name of the tool in this photo, then tell me whether the result is prime.",
    yn(isprime(d + letters(lab))), ["speech", "vision", "flow"], image=p, audio=w)

o = gout("shiftR")
w, d = wav(7, "nicolas", 3)
add(layout("shiftR", 3) + "\nWork out the output grid. Multiply the number in its bottom-left corner by the spoken digit.",
    str(o[-1][0] * d), ["arc", "speech", "flow"], audio=w)

p, sh = shapes(9)
add("Solve 2x + 3 = 11. How many shapes in the picture are triangles? Multiply x by that number.",
    str(4 * nshape(sh, "triangle")), ["maths", "vision", "flow"], image=p)

add("List rule: [5, 3, 8] -> [8, 5, 3], [1, 9] -> [9, 1], [4, 4, 2, 7] -> [7, 4, 4, 2]. Apply it to the prime numbers between 10 and 30. "
    "What's the third number of the result?",
    str(sorted([n for n in range(10, 31) if isprime(n)], reverse=True)[2]), ["code", "maths", "flow"])

o = gout("crop")
p, lab = photo("garbage truck", 313)
add(layout("crop", 2) + "\nHow many cells does the output have? Add the number of letters in the name of the vehicle in the photo.",
    str(len(o) * len(o[0]) + letters(lab)), ["arc", "vision", "flow"], image=p)

w, d = wav(4, "lucas", 1)
add("Kim has 3 times as many stickers as the number spoken in the recording. Lee has 7 fewer than Kim. "
    "Kim then gives Lee 4 of hers. How many stickers does Lee have now?",
    str(3 * d - 7 + 4), ["speech", "maths", "flow"], audio=w)

p, sh = shapes(20)
add("The pattern is f(1) = 10, f(2) = 20, f(3) = 30. Apply it to the number of letters in the colour of the biggest shape in this picture.",
    str(10 * letters(big_unique(sh)["colour"])), ["vision", "code", "flow"], image=p)

o = gout("fillrow")
add(layout("fillrow", 0) + "\nSolve it. Let r be the number of rows that are completely filled with one non-zero colour in the output. "
    "What is r cubed minus r?", str(sum(1 for row in o if row[0] and len(set(row)) == 1) ** 3
                                    - sum(1 for row in o if row[0] and len(set(row)) == 1)), ["arc", "maths", "flow"])

w, d = wav(8, "theo", 4)
add("I'll tell you some birthdays: Maya on 3 May, Omar on 19 August, Lina on 2 December. Move forward from Omar's birthday by "
    "the spoken number of weeks. What month do you land in?",
    (date(2027, 8, 19) + timedelta(weeks=d)).strftime("%B"), ["speech", "flow", "maths"], audio=w)

p, lab = photo("tench", 351)
add("Learn this rule: 'cat' -> 3, 'house' -> 5, 'a' -> 1. Is the animal in this photo a fish? If yes, apply the rule to 'fish'; "
    "if not, apply it to 'mammal'. Then add 20.", str(4 + 20), ["vision", "code", "flow"], image=p)

o = gout("colfill")
add(layout("colfill", 3) + "\nCount the 6s in the answer. If 6s were worth $1.50 each, what would they all be worth?",
    money(1.5 * cnt(o, 6)), ["arc", "maths"])

w, d = wav(2, "lucas", 3)
p, sh = shapes(17)
add("How many shapes are in the picture? Raise that to the power of the spoken digit.",
    str(len(sh) ** d), ["vision", "speech", "flow"], image=p, audio=w)

o = gout("invert")
add(layout("invert", 2) + "\nWrite the output's first row as a list and apply the rule learned from [0, 1] -> 1, [3, 3, 3] -> 9, [2, 0, 5] -> 7. "
    "What do you get?", str(sum(o[0])), ["arc", "code", "flow"])

add("Three friends split a restaurant bill of $96.60. Then one friend also pays for dessert, $7.50. How much did that friend pay "
    "in total? Round to the cent.", money(96.60 / 3 + 7.5), ["maths", "flow"])

p, lab = photo("English springer", 211)
w, d = wav(6, "theo", 0)
add("Count the legs of the animal in the picture, multiply by the digit spoken in the audio, and add 1.",
    str(4 * d + 1), ["vision", "speech", "flow"], image=p, audio=w)

o = gout("rot180")
w, d = wav(3, "george", 1)
add(layout("rot180", 0) + "\nLet s be the sum of the numbers in the output's top row. Solve x + s = 30, then multiply x by the spoken digit.",
    str((30 - sum(o[0])) * d), ["arc", "speech", "maths"], audio=w)

p, sh = shapes(5)
add("Both shapes here share one colour. Take that colour and apply this rule to it: 'red' -> 'rred', 'pink' -> 'ppink'.",
    sh[0]["colour"][0] + sh[0]["colour"], ["vision", "code", "flow"], image=p)
assert sh[0]["colour"] == sh[1]["colour"]

add("My sister was born on 29 February 2008. How many actual birthdays (on 29 February) has she had up to the end of 2027? "
    "Give the answer in words.", words(sum(1 for y in range(2009, 2028) if y % 4 == 0)), ["maths", "flow"])

o = gout("gleft")
p, lab = photo("gas pump", 312)
add(layout("gleft", 1) + "\nCount the non-zero cells in the left-most column of the output. Multiply that by the number of letters "
    "in the first word of the photo's label.", str(sum(1 for r in o if r[0]) * letters(lab.split()[0])),
    ["arc", "vision", "flow"], image=p)

w, d = wav(9, "yweweler", 2)
add("Write a function from f(10) = 1, f(25) = 7, f(33) = 6, f(8) = 8 and apply it to 100 minus the spoken digit.",
    str(sum(map(int, str(100 - d)))),
    ["speech", "code", "maths"], audio=w)

p, lab = photo("golf ball", 377)
n0 = 30 if lab == "golf ball" else 20
add("If this photo shows something used in golf, I start with 30 of them; otherwise I start with 20. I lose 4 per round. "
    "After how many rounds will I have fewer than 10 left?", str(next(k for k in range(1, 50) if n0 - 4 * k < 10)),
    ["vision", "maths"], image=p)

o = gout("tileD")
add(layout("tileD", 3) + "\nHow many cells are 8 in the output? Write that number as a word and count its letters.",
    str(letters(words(cnt(o, 8)))), ["arc", "flow"])

w, d = wav(1, "george", 4)
p, sh = shapes(13)
add("Here's a rule: f(0) = 5, f(1) = 8, f(2) = 11. Add the spoken digit to the number of purple shapes in the picture and run f on the total.",
    str(3 * (d + ncol(sh, "purple")) + 5), ["speech", "vision", "code", "flow"], audio=w, image=p)

o = gout("scale2b")
w, d = wav(5, "nicolas", 0)
add(layout("scale2b", 2) + "\nCount the 3s in the output. If each one takes the spoken number of minutes to paint, how many hours does "
    "painting them all take?", ["1 hour", "one hour", "60 minutes"] if cnt(o, 3) * d == 60 else [f"{cnt(o, 3) * d / 60:g} hours"], ["arc", "speech", "maths"], audio=w)

p, lab = photo("parachute", 371)
add("Today is Sunday 10 January 2027. If the thing in this picture is used for skydiving, my booking is 3 weeks and 2 days from "
    "today; if not, it's 1 week from today. What date is the booking?", [f"{(date(2027,1,10)+timedelta(days=23)):%-d %B}", f"{(date(2027,1,10)+timedelta(days=23)):%B %-d}"],
    ["vision", "flow"], image=p)
assert wd(date(2027, 1, 10)) == "Sunday"

add("Alice is taller than Bea. Bea is taller than Cal. Dev is shorter than Cal. "
    "Who is the second shortest?", "Cal", ["flow", "maths"])

o = gout("flipH3")
add(layout("flipH3", 0) + "\nSolve it. How many cells in the output are bigger than 1? Is that number prime?",
    yn(isprime(sum(1 for r in o for x in r if x > 1))), ["arc", "maths", "flow"])

w, d = wav(7, "lucas", 3)
add("A recipe needs 250 g of flour for every 2 people. How many grams do I need for as many people as the number in the recording?",
    [str(int(250 * d / 2)) if (250 * d) % 2 == 0 else f"{250 * d / 2:g}", f"{250 * d / 2:g} g"], ["speech", "maths"], audio=w)

p, sh = shapes(3)
add("Rule: [2, 3] -> 5, [10, 1, 1] -> 12, [7] -> 7. Make a list with one number per shape in this picture: 4 for a square, "
    "1 for a circle, 3 for a triangle. What does the rule give?",
    str(sum({"square": 4, "circle": 1, "triangle": 3}[s["shape"]] for s in sh)), ["vision", "code", "flow"], image=p)

o = gout("swap35")
w, d = wav(2, "george", 0)
p, lab = photo("French horn", 287)
add(layout("swap35", 1) + "\nSolve it. Add the number of 5s in the output, the spoken digit, and the number of letters in the "
    "first word of the photo's label.", str(cnt(o, 5) + d + letters(lab.split()[0])),
    ["arc", "speech", "vision", "flow"], audio=w, image=p)

add("A phone plan costs $12 a month plus $0.05 per text. In March I sent 340 texts. In April I sent 20% more. "
    "What was my April bill?", money(12 + 0.05 * 340 * 1.2), ["maths", "flow"])

p, lab = photo("garbage truck", 355)
w, d = wav(4, "theo", 4)
add("If the vehicle in the photo collects rubbish, it makes 45 stops; if it's a fire engine, it makes 3. Each stop takes the "
    "spoken number of minutes, and the first stop starts at 6:00 am. Ignoring driving time, when does it finish?",
    [f"{(6 * 60 + 45 * d) // 60}:{(6 * 60 + 45 * d) % 60:02d}"] + ([f"{(6 * 60 + 45 * d) // 60} am", f"{(6 * 60 + 45 * d) // 60}am"] if (6 * 60 + 45 * d) % 60 == 0 else []), ["vision", "speech", "maths"], image=p, audio=w)

o = gout("transpose2")
add(layout("transpose2", 1) + "\nWrite a function that takes a grid and returns the number of columns, and apply it to the output.",
    str(len(o[0])), ["arc", "code"])

add("My code is built from 3 numbers: the first is the number of sides of a hexagon, the second is half of that, "
    "and the third is the first plus the second. Write the three numbers one after another with no spaces.",
    f"{6}{6 // 2}{6 + 6 // 2}", ["maths", "flow"])

w, d = wav(0, "yweweler", 3)
p, sh = shapes(23)
add("If the spoken digit is zero, tell me how many circles are in the picture. Otherwise tell me how many squares there are.",
    str(nshape(sh, "circle") if d == 0 else nshape(sh, "square")), ["speech", "vision", "flow"], audio=w, image=p)

o = gout("rot90")
add(layout("rot90", 1) + "\nOn the output grid, what's the sum of the left-most column? Then double it and subtract 5.",
    str(2 * sum(r[0] for r in o) - 5), ["arc", "flow"])

w, d = wav(5, "george", 4)
add("Write a function that reverses a string and counts its vowels. Apply it to the spoken digit written out as a word. How many vowels?",
    str(vowels(words(d))), ["speech", "code", "flow"], audio=w)

p, lab = photo("church", 399)
add("On which day of the week do most Christians traditionally go to the building in this photo? How many letters does that day's name have?",
    str(letters("Sunday")), ["vision", "flow"], image=p)

o = gout("gravity")
p, sh = shapes(10)
add(layout("gravity", 1) + "\nWhat's the sum of all the numbers in the output's bottom row? Is it bigger than the number of shapes in "
    "the picture times 5?", yn(sum(o[-1]) > len(sh) * 5), ["arc", "vision", "flow"], image=p)

add("Solve for y: 4(y - 3) = 2y + 10. Then write y in words and give its number of letters.",
    str(letters(words(11))), ["maths", "flow"])

w, d = wav(6, "yweweler", 1)
p, lab = photo("tench", 390)
add("Is the animal in this photo a fish? If so, multiply the spoken digit by 7 and write the answer in words.",
    wordsx(d * 7), ["vision", "speech", "flow"], image=p, audio=w)

add("f(1) = 'a', f(2) = 'bb', f(3) = 'ccc', f(5) = 'eeeee'. What is f(7)?", "ggggggg", ["code", "flow"])

o = gout("flipV2")
w, d = wav(1, "nicolas", 0)
add(layout("flipV2", 0) + "\nIn the output, what's in the top-left cell? Add the spoken digit to it and write the answer as a word.",
    words(o[0][0] + d), ["arc", "speech", "flow"], audio=w)

p, sh = shapes(16)
add("Look at the purple shapes in this picture. If you lined up just those, how many straight sides would they have in total? "
    "Multiply that by the solution of 5x = 35.", str(sum(SIDES[s["shape"]] for s in sh if s["colour"] == "purple") * 7),
    ["vision", "maths", "flow"], image=p)

add("Write a function that keeps only the words containing the letter 'e' and sorts them alphabetically. "
    "Run it on: river, cloud, stone, apple, tiger. What's the last word in the result?",
    sorted(x for x in "river cloud stone apple tiger".split() if "e" in x)[-1], ["flow", "code"])

w, d = wav(3, "jackson", 0)
add("A car travels at 60 km/h. How many kilometres does it travel in the number of hours spoken, plus 45 minutes?",
    [str(int(60 * d + 45)), f"{60 * d + 45} km"], ["speech", "maths"], audio=w)

o = gout("swap35")
add(layout("swap35", 3) + "\nHow many cells in the output are 3? Solve 2x = that number times 4.", f"{cnt(o, 3) * 2:g}",
    ["arc", "maths"])

p, lab = photo("cassette player", 399)
w, d = wav(8, "nicolas", 1)
add("If the device in this photo plays cassette tapes, my tape holds 90 minutes; if it plays CDs, my disc holds 80 minutes. "
    "I've recorded 4-minute songs, as many as the spoken digit. How many minutes are still free?", str(90 - 4 * d), ["vision", "speech", "maths"], image=p, audio=w)

o = gout("colfill")
p, sh = shapes(2)
add(layout("colfill", 0) + "\nLet a be the number of 6s in the output and b the number of shapes in the picture. "
    "Use the rule f(2, 3) = 6, f(4, 5) = 20, f(1, 7) = 7 on (a, b).", str(cnt(o, 6) * len(sh)), ["arc", "vision", "code", "flow"], image=p)

add("Write a function from these pairs: 'Monday' -> 'Tuesday', 'Friday' -> 'Saturday', 'Sunday' -> 'Monday'. "
    "Apply it three times in a row to 'Thursday'.", "Sunday", ["code", "flow"])

w, d = wav(9, "theo", 1)
add("What's the remainder when the spoken digit cubed is divided by 11?", str(d ** 3 % 11), ["speech", "maths"], audio=w)

p, sh = shapes(11)
add("How many triangles are in this picture? Of those, how many are yellow? Give me the second number divided by the first, as a fraction.",
    [f"{Fraction(sum(s['shape'] == 'triangle' and s['colour'] == 'yellow' for s in sh), nshape(sh, 'triangle'))}",
     "one half", "half", "0.5"], ["vision", "maths"], image=p)

o = gout("border")
w, d = wav(2, "yweweler", 0)
add(layout("border", 0) + "\nWhat's the total of all the numbers in the output, excluding the 8s? Multiply by the spoken digit.",
    str(sum(x for r in o for x in r if x != 8) * d), ["arc", "speech", "flow"], audio=w)

add("A bus comes every 12 minutes, starting at 7:04. I get to the stop at 8:05. How long do I wait, in minutes?",
    str(next(7 * 60 + 4 + 12 * k for k in range(20) if 7 * 60 + 4 + 12 * k >= 8 * 60 + 5) - (8 * 60 + 5)), ["maths", "flow"])

p, lab = photo("chain saw", 366)
w, d = wav(8, "jackson", 0)
add("Learn the function: f(2) = 1, f(8) = 4, f(14) = 7. Apply it to the spoken digit, then add the number of letters in the name of "
    "the tool in the picture.", str(d // 2 + letters(lab)), ["speech", "code", "vision", "flow"], audio=w, image=p)

o = gout("mirrorR")
add(layout("mirrorR", 3) + "\nLook at the output. Does it read the same left to right as right to left on every row? Answer yes or no, "
    "then tell me how many columns it has.", str(len(o[0])), ["arc", "flow"])

w, d = wav(4, "jackson", 3)
add("Here's a list: 9, 4, 7, 1, 8, 3. Remove the number spoken in the recording if it's in the list, then tell me the sum of what's left.",
    str(sum(x for x in [9, 4, 7, 1, 8, 3] if x != d)), ["speech", "flow"], audio=w)

p, sh = shapes(19)
add("Give each colour a number: black 1, blue 2, green 3, yellow 4. Add up the numbers for every shape in the picture, then "
    "write a function that checks if a number is even and run it on the total. Is the total even?",
    yn(sum({"black": 1, "blue": 2, "green": 3, "yellow": 4}[s["colour"]] for s in sh) % 2 == 0),
    ["vision", "code", "maths"], image=p)

add("Start on Tuesday 5 January 2027. A meeting happens every 9 days. What weekday is the 4th meeting, if the first is on the start day?",
    wd(date(2027, 1, 5) + timedelta(days=27)), ["maths", "flow"])
assert wd(date(2027, 1, 5)) == "Tuesday"

o = gout("fillrow")
w, d = wav(0, "lucas", 4)
add(layout("fillrow", 2) + "\nHow many 6s are in the output? Add the spoken digit.", str(cnt(o, 6) + d), ["arc", "speech"], audio=w)

p, lab = photo("French horn", 355)
add("Rule: 'piano' -> 'PIANO 5', 'harp' -> 'HARP 4'. Apply it to the last word of the name of the instrument in this photo.",
    f"{lab.split()[-1].upper()} {len(lab.split()[-1])}", ["vision", "code", "flow"], image=p)

add("Sam has $5 more than Tia, and together they have $41. Tia spends a quarter of her money. How much does Tia have left?",
    money((41 - 5) / 2 * 0.75), ["maths", "flow"])

w, d = wav(7, "yweweler", 4)
p, lab = photo("golf ball", 401)
o = gout("rot180")
add(layout("rot180", 3) + "\nThree numbers: the spoken digit, the number of letters in the photo's label, and the count of non-zero cells "
    "in the output. Learn f from [1, 2, 3] -> 3, [8, 2, 5] -> 8, [4, 9, 1] -> 9 and apply it to those three numbers.",
    str(max(d, letters(lab), nz(o))), ["arc", "speech", "vision", "code"], audio=w, image=p)

p, sh = shapes(21)
add("Is the biggest shape in this picture a square? If yes, how many degrees do its four corners add up to? If no, say 180.",
    "360" if big_unique(sh)["shape"] == "square" else "180", ["vision", "maths"], image=p)

add("Learn the rule: 'noon' -> yes, 'level' -> yes, 'tree' -> no, 'abc' -> no. Apply it to 'racecar' and to 'rotor'. "
    "How many yes answers do you get?", "2", ["code", "flow"])

w, d = wav(6, "george", 2)
add("A cinema row has 18 seats. The spoken digit is the number of people in my group. If we sit together starting from seat 5, "
    "what's the last seat we use?", str(5 + d - 1), ["speech", "maths", "flow"], audio=w)

o = gout("crop")
add(layout("crop", 3) + "\nGive the number of 7s in the output, then the number of 6s, and multiply them.",
    str(cnt(o, 7) * cnt(o, 6)), ["arc", "flow"])

p, lab = photo("tench", 420)
w, d = wav(9, "nicolas", 3)
add("Does the animal in this photo breathe through gills? If yes, subtract the spoken digit from 50. If no, add it to 50.",
    str(50 - d), ["vision", "speech", "flow"], image=p, audio=w)

add("What's the smallest number bigger than 100 that is divisible by both 7 and 9? Say it in words.",
    wordsx(next(n for n in range(101, 1000) if n % 63 == 0)), ["maths", "flow"])

p, sh = shapes(9)
o = gout("transpose2")
add(layout("transpose2", 0) + "\nTake the number in the bottom-right corner of the output and add the number of squares in the picture.",
    str(o[-1][-1] + nshape(sh, "square")), ["arc", "vision", "flow"], image=p)

add("Write a function for: 7 -> 'odd', 12 -> 'even', 0 -> 'even', 13 -> 'odd'. Run it on 3 to the power 5 plus 1.",
    "even" if (3 ** 5 + 1) % 2 == 0 else "odd", ["code", "maths"])

w, d = wav(1, "theo", 3)
p, sh = shapes(0)
add("Is the number of orange shapes in the picture the same as the spoken digit? Answer yes or no.",
    yn(ncol(sh, "orange") == d), ["vision", "speech", "flow"], image=p, audio=w)

o = gout("flipH3")
w, d = wav(8, "lucas", 2)
add(layout("flipH3", 2) + "\nWhat number is in the top-right corner of the output? Multiply it by the spoken digit, then find the "
    "remainder when you divide by 5.", str(o[0][-1] * d % 5), ["arc", "speech", "maths"], audio=w)

p, lab = photo("gas pump", 388)
add("A car's tank holds 50 litres and it's a fifth full. If the machine in this picture sells fuel, fuel there costs $1.80 a litre "
    "and I fill the tank; if it sells snacks, I just buy a $2 bar. How much do I spend?", money(40 * 1.8), ["vision", "maths"], image=p)

ages = {"Rosa": 31, "Ike": 27, "Nell": 35, "Omar": 29}
add("Here are my friends' ages: Rosa 31, Ike 27, Nell 35, Omar 29. Who is the second youngest? Write their name backwards.",
    sorted(ages, key=ages.get)[1][::-1].lower(), ["flow", "maths"])

o = gout("invert")
p, sh = shapes(22)
w, d = wav(3, "nicolas", 2)
add(layout("invert", 3) + "\nCount the 0s in the output, add the number of triangles in the picture and subtract the spoken digit.",
    str(cnt(o, 0) + nshape(sh, "triangle") - d), ["arc", "vision", "speech", "flow"], image=p, audio=w)

p, lab = photo("English springer", 351)
add("Is the animal in this photo a dog or a cat? Write a function from 'dog' -> 'puppy', 'cat' -> 'kitten', 'cow' -> 'calf' and "
    "apply it to your answer.", "puppy", ["vision", "code", "flow"], image=p)

w, d = wav(5, "yweweler", 0)
add("How many seconds are in the spoken number of hours?", str(d * 3600), ["speech", "maths"], audio=w)

o = gout("tileD")
add(layout("tileD", 0) + "\nWhat's the sum of the numbers in the output's last row? Solve 4x = that sum.",
    f"{sum(o[-1]) / 4:g}", ["arc", "maths"])

p, sh = shapes(6)
add("Count the yellow shapes in the picture, then the purple ones. Write a function that subtracts the second from the first "
    "and apply it.", str(ncol(sh, "yellow") - ncol(sh, "purple")), ["vision", "code"], image=p)

m1 = date(2027, 4, 1)
assert wd(m1) == "Thursday"
tm = [m1 + timedelta(days=i) for i in range(31) if (m1 + timedelta(days=i)).month == 4 and wd(m1 + timedelta(days=i)) == "Monday"][2]
add("If the 1st of a month is a Thursday, what date is the third Monday of that month?", [f"{tm.day}th", str(tm.day)], ["maths", "flow"])

w, d = wav(2, "jackson", 1)
o = gout("gleft")
add(layout("gleft", 0) + "\nLook at the row of the output whose number is the spoken digit (the top row is row 1). "
    "What's the sum of that row?", str(sum(o[d - 1])), ["arc", "speech", "flow"], audio=w)

p, lab = photo("parachute", 141)
add("Write the name of the object in this photo in capitals, then say how many letters come after 'M' in the alphabet.",
    str(sum(c.upper() > "M" for c in lab if c.isalpha())), ["vision", "flow"], image=p)

add("Learn a function from 2 -> 4, 3 -> 9, 10 -> 100. Sum its outputs for 1, 2, 3, 4 and 5.", str(sum(i * i for i in range(1, 6))),
    ["code", "maths"])


# ==================================================================== self-check
def _check_grids():
    for name, (pairs, test, out) in GT.items():
        for f in LIBRARY:
            try:
                if all(f(a) == b for a, b in pairs):
                    assert f(test) == out, (name, f.__name__)
            except (ValueError, IndexError):
                pass


if __name__ == "__main__":
    import os
    from collections import Counter
    _check_grids()
    ids = [c.id for c in CASES7]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert ids == [f"y{i}" for i in range(1, len(ids) + 1)]
    assert len(CASES7) >= 140, len(CASES7)
    allowed = {"vision", "speech", "maths", "code", "arc", "flow"}
    for c in CASES7:
        assert c.expect and all(e is not None and str(e).strip() for e in c.expect), c.id
        assert len(set(c.mods)) >= 2 and set(c.mods) <= allowed, (c.id, c.mods)
        for pth in (c.image, c.audio):
            assert pth is None or os.path.exists(pth), (c.id, pth)
        if "vision" in c.mods:
            assert c.image, c.id
        if "speech" in c.mods:
            assert c.audio, c.id
    print(len(CASES7), "cases")
    print("per module:", Counter(m for c in CASES7 for m in set(c.mods)))
    print("skills per case:", Counter(len(set(c.mods)) for c in CASES7))
    print("combos:", Counter("+".join(sorted(set(c.mods))) for c in CASES7))
