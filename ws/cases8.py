"""ws-blind-8: blind held-out cross-module cases, written without seeing the workspace code.

Every expected answer is computed here from ground truth only: the Imagenette folder label (plus
hand-written common-knowledge facts about the class), shapes.json, the digit in the recording's
file name, the grid rules defined in this file, and plain Python.
"""
import math, random
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

from ws.cases import (C, words, letters, vowels, photo, shapes, biggest, ncol, nshape, wav,
                      grid_text, gdemo, json_grid, cnt, nz, flipH, flipV, transpose, recolour,
                      AREA, CLASSES, SHAPES)

R = random.Random(80808)
CASES8 = []


def add(text, expect, mods, image=None, audio=None):
    CASES8.append(C(f"z{len(CASES8) + 1}", text, expect, mods, image=image, audio=audio))


# ---------------------------------------------------------------- answer helpers
def wv(n):
    w = words(n)
    return sorted({w, w.replace("-", " "), w.replace(" and ", " "), w.replace(" and ", " ").replace("-", " ")})


def N(n):
    if isinstance(n, float) and n.is_integer():
        n = int(n)
    out = [str(n)]
    if isinstance(n, int):
        if n < 0:
            out += [f"minus {-n}", f"negative {-n}"]
        elif n < 1000:
            out += wv(n)
        if abs(n) >= 1000:
            out.append(f"{n:,}")
    return out


def YN(b):
    return ["yes"] if b else ["no"]


def money(x):
    if abs(x - round(x)) < 1e-9:
        return [str(int(round(x))), f"{int(round(x))}.00"]
    return [f"{x:.2f}", f"{x:g}"]


DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def after(day, n):
    return DAYS[(DAYS.index(day) + n) % 7]


def D(d):
    m, day = d.strftime("%B"), d.day
    suf = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return [f"{m} {day}", f"{day} {m}", f"{m} {day}{suf}", f"{day}{suf} {m}", d.isoformat(), f"{d.strftime('%b')} {day}"]


def roman(n):
    out = ""
    for v, s in [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]:
        while n >= v:
            out, n = out + s, n - v
    return out


CORNERS = {"triangle": 3, "square": 4, "circle": 0}


def smallest(sh):
    return min(sh, key=lambda s: AREA[s["shape"]] * s["size"] ** 2)


def area(s):
    return AREA[s["shape"]] * s["size"] ** 2


def clear_big(sh):
    a = sorted(map(area, sh))
    return a[-1] / a[-2] >= 1.5


def clear_small(sh):
    a = sorted(map(area, sh))
    return a[1] / a[0] >= 1.4


# ---------------------------------------------------------------- fresh photos and recordings
USED = {"tench": {3, 12, 117, 220}, "church": {7, 9, 104}, "parachute": {21, 27, 140, 300},
        "golf ball": {15, 30, 155, 280}, "gas pump": {33, 44, 166}, "French horn": {5, 41, 180},
        "chain saw": {50, 199}, "garbage truck": {61, 240}, "cassette player": {77, 320},
        "English springer": {90, 260}}
_taken = set()


def pic(cls):
    while True:
        k = R.randrange(0, 350)
        if k not in USED[cls] and (cls, k) not in _taken:
            _taken.add((cls, k))
            return photo(cls, k)


SPEAKERS = ["george", "jackson", "lucas", "nicolas", "theo", "yweweler"]
_heard = set()


def say(allowed=range(10)):
    d = R.choice(list(allowed))
    while True:
        s, k = R.choice(SPEAKERS), R.randrange(5)
        if (d, s, k) not in _heard:
            _heard.add((d, s, k))
            return wav(d, s, k)


# ---------------------------------------------------------------- grid rules and layouts
def rot90(g):
    return [list(r) for r in zip(*g[::-1])]


def rot180(g):
    return [list(r[::-1]) for r in g[::-1]]


def gravity(g):
    h, w = len(g), len(g[0])
    cols = []
    for c in range(w):
        vals = [g[r][c] for r in range(h) if g[r][c]]
        cols.append([0] * (h - len(vals)) + vals)
    return [[cols[c][r] for c in range(w)] for r in range(h)]


def mirror_lr(g):
    return [list(r) + list(r[::-1]) for r in g]


def mirror_tb(g):
    return [list(r) for r in g] + [list(r) for r in g[::-1]]


def crop(g):
    rs = [i for i, r in enumerate(g) if any(r)]
    cs = [j for j in range(len(g[0])) if any(g[i][j] for i in range(len(g)))]
    return [list(g[i][cs[0]:cs[-1] + 1]) for i in range(rs[0], rs[-1] + 1)]


def border8(g):
    h, w = len(g), len(g[0])
    return [[8 if i in (0, h - 1) or j in (0, w - 1) else x for j, x in enumerate(r)] for i, r in enumerate(g)]


def swap12(g):
    return [[2 if x == 1 else 1 if x == 2 else x for x in r] for r in g]


def rowfill(g):
    return [[r[0]] * len(r) if r[0] else list(r) for r in g]


def shiftR(g):
    return [[r[-1]] + list(r[:-1]) for r in g]


def scale3(g):
    return [[x for x in r for _ in range(3)] for r in g for _ in range(3)]


def tile2(g):
    return [list(r) + list(r) for r in g] + [list(r) + list(r) for r in g]


def keep3(g):
    return [[x if x == 3 else 0 for x in r] for r in g]


def inc(g):
    return [[x + 1 if x else 0 for x in r] for r in g]


def invert(g):
    c = max(x for r in g for x in r)
    return [[0 if x else c for x in r] for r in g]


def paint_down(g):
    h, w = len(g), len(g[0])
    out = [list(r) for r in g]
    for c in range(w):
        col = 0
        for r in range(h):
            col = g[r][c] or col
            out[r][c] = col
    return out


def scale2(g):
    return [[x for x in r for _ in (0, 1)] for r in g for _ in (0, 1)]


T = {}


def task(name, f, demos, test):
    T[name] = ([(d, f(d)) for d in demos], test, f(test))


task("rot90", rot90, [[[1, 2], [0, 3]], [[1, 0, 0], [2, 3, 0]]], [[4, 0, 1], [0, 2, 0], [3, 0, 0]])
task("rot90b", rot90, [[[5, 0], [0, 0]], [[0, 1, 2], [0, 0, 3]]], [[7, 7, 0], [0, 0, 0], [0, 4, 9]])
task("gravity", gravity, [[[1, 0, 2], [0, 0, 0], [0, 3, 0]], [[0, 4, 0], [4, 0, 0], [0, 4, 0], [0, 0, 5]]],
     [[2, 0, 0, 1], [0, 3, 0, 0], [2, 0, 0, 1], [0, 0, 6, 0]])
task("gravity2", gravity, [[[0, 7], [0, 0], [3, 0]], [[9, 9, 0], [0, 0, 0], [0, 0, 2]]],
     [[4, 0, 4], [0, 4, 0], [0, 0, 0], [1, 0, 0]])
task("mirror_lr", mirror_lr, [[[1, 0], [2, 3]], [[0, 4, 5]]], [[3, 0, 1], [0, 2, 0]])
task("mirror_tb", mirror_tb, [[[1, 2], [0, 3]], [[4, 0, 0]]], [[0, 5, 0], [6, 0, 6], [0, 0, 7]])
task("crop", crop, [[[0, 0, 0, 0, 0], [0, 0, 1, 2, 0], [0, 0, 3, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
                    [[0, 0, 0, 0], [4, 0, 0, 0], [4, 4, 0, 0], [0, 0, 0, 0]]],
     [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 5, 0, 6, 0], [0, 0, 5, 5, 0, 0], [0, 0, 0, 7, 0, 0], [0, 0, 0, 0, 0, 0]])
task("border8", border8, [[[0, 0, 0], [0, 1, 0], [0, 0, 0]], [[0, 2, 0, 0], [0, 0, 0, 0], [3, 0, 0, 0], [0, 0, 0, 1]]],
     [[1, 0, 0, 2, 0], [0, 3, 0, 4, 0], [0, 0, 5, 0, 0], [6, 0, 0, 0, 7]])
task("swap12", swap12, [[[1, 2, 0], [0, 1, 2]], [[2, 2, 3], [1, 0, 3]]], [[1, 1, 2], [3, 2, 0], [1, 0, 1]])
task("rowfill", rowfill, [[[3, 0, 0], [0, 0, 0], [5, 0, 1]], [[0, 2, 0, 0], [4, 0, 0, 0]]],
     [[6, 0, 0, 0], [0, 0, 3, 0], [2, 0, 0, 1], [0, 0, 0, 0]])
task("shiftR", shiftR, [[[1, 0, 0], [0, 2, 0]], [[0, 0, 3], [4, 0, 0]]], [[5, 0, 0, 6], [0, 7, 0, 0], [0, 0, 8, 0]])
task("scale3", scale3, [[[1, 0], [0, 2]], [[3]]], [[4, 0], [5, 5]])
task("tile2", tile2, [[[1, 0], [0, 2]], [[3, 4]]], [[5, 0, 6], [0, 7, 0]])
task("keep3", keep3, [[[3, 1, 0], [2, 3, 3]], [[1, 2], [3, 4]]], [[3, 3, 1], [2, 0, 3], [3, 4, 5]])
task("inc", inc, [[[1, 0, 2], [3, 0, 0]], [[0, 5], [4, 0]]], [[2, 2, 0], [0, 7, 1]])
task("invert", invert, [[[1, 0], [0, 0]], [[0, 4, 4], [4, 0, 0]]], [[6, 6, 0, 0], [0, 6, 0, 6], [0, 0, 0, 6]])
task("paint_down", paint_down, [[[0, 1, 0], [0, 0, 0], [0, 0, 0]], [[2, 0, 0], [0, 0, 3], [0, 0, 0], [0, 0, 0]]],
     [[0, 4, 0, 0], [5, 0, 0, 0], [0, 0, 0, 6], [0, 0, 0, 0], [0, 0, 0, 0]])
task("transpose", transpose, [[[1, 2, 3], [0, 0, 0]], [[4, 0], [5, 6]]], [[7, 0, 1], [0, 2, 0], [3, 0, 0], [0, 0, 8]])
task("flipV", flipV, [[[1, 0], [0, 0], [2, 2]], [[0, 3, 0], [4, 0, 0]]], [[3, 0, 4], [0, 4, 0], [0, 0, 0], [1, 1, 0]])
task("rec69", recolour(6, 9), [[[6, 0, 6], [1, 6, 0]], [[0, 2], [6, 6]]], [[6, 1, 0], [0, 6, 2], [6, 0, 0]])
task("rot180", rot180, [[[1, 2], [0, 0]], [[3, 0, 0], [0, 0, 4]]], [[5, 1, 0], [0, 0, 2], [9, 0, 0]])
task("flipH", flipH, [[[1, 0, 0], [0, 2, 0], [3, 3, 0]], [[0, 0, 4], [5, 0, 0]]], [[7, 0, 0, 0], [7, 7, 0, 2], [0, 0, 4, 4]])
task("scale2", scale2, [[[1, 0]], [[2], [3]]], [[4, 0], [0, 6], [1, 1]])
task("swap34", lambda g: [[4 if x == 3 else 3 if x == 4 else x for x in r] for r in g],
     [[[3, 0, 4], [4, 3, 0]], [[0, 3], [3, 1]]], [[4, 4, 3, 0], [0, 3, 1, 4], [3, 0, 0, 4]])
task("flipV2", flipV, [[[2, 0, 0], [0, 0, 0], [0, 5, 0]], [[1, 1], [0, 3]]], [[0, 8, 0, 0], [6, 0, 0, 6], [0, 0, 7, 0]])
task("inc2", inc, [[[2, 0], [0, 6]], [[1, 1, 0]]], [[0, 3, 3], [5, 0, 0], [0, 0, 8]])
task("mirror_lr2", mirror_lr, [[[2], [0]], [[1, 3], [0, 0]]], [[0, 7], [4, 0], [5, 5]])


def slash(g):
    return " / ".join(" ".join(map(str, r)) for r in g)


def compact(g):
    return "\n".join("".join(map(str, r)) for r in g)


def lay(name, style):
    pairs, test, _ = T[name]
    if style in (0, 1):
        return gdemo(pairs, test, style)
    if style == 2:
        s = [f"{slash(a)}  =>  {slash(b)}" for a, b in pairs]
        s.append(f"Now this one: {slash(test)}")
        return "\n".join(s)
    if style == 3:
        s = [f"Before {i}:\n{compact(a)}\nAfter {i}:\n{compact(b)}" for i, (a, b) in enumerate(pairs, 1)]
        s.append(f"Puzzle:\n{compact(test)}")
        return "\n\n".join(s)
    s = [f"in:\n{grid_text(a)}\nout:\n{grid_text(b)}" for a, b in pairs]
    s.append(f"in:\n{grid_text(test)}\nout: ?")
    return "\n\n".join(s)


def out(name):
    return T[name][2]


def gridans(g):
    return [grid_text(g), json_grid(g), compact(g)]


# ================================================================= 1. plain facts about the pictured thing
FACTS = [
    ("tench", "What kind of animal is this?", ["fish", "tench"]),
    ("tench", "Would you find this creature in fresh water or in the sea?", ["fresh water", "freshwater", "fresh"]),
    ("tench", "Does the animal in this photo breathe through gills or lungs?", ["gills"]),
    ("English springer", "what animal is in this pic?", ["dog", "dogs", "spaniel", "springer"]),
    ("English springer", "How many legs does this animal normally have?", ["4", "four"]),
    ("English springer", "Is this animal a mammal, a bird or a reptile?", ["mammal"]),
    ("cassette player", "What do you put into this gadget to make it play?", ["cassette", "cassettes", "tape", "tapes", "cassette tape", "cassette tapes"]),
    ("cassette player", "Is this device for listening to sound, or for cooking food?", ["listening", "sound", "audio", "music"]),
    ("chain saw", "What is this tool mostly used to cut?", ["wood", "trees", "tree", "logs", "timber", "branches", "lumber"]),
    ("chain saw", "Which worker is most likely to use this: a lumberjack, a baker or a pilot?", ["lumberjack"]),
    ("church", "Which religion mainly uses this kind of building?", ["Christianity", "Christian", "Christians"]),
    ("church", "On which day of the week are most regular services held in a building like this one?", ["Sunday", "Sundays"]),
    ("French horn", "Which section of an orchestra does this instrument belong to: strings, woodwind, brass or percussion?", ["brass"]),
    ("garbage truck", "What does this vehicle go around picking up?", ["garbage", "trash", "rubbish", "waste", "refuse", "bins"]),
    ("gas pump", "What do drivers get from this machine?", ["fuel", "gasoline", "gas", "petrol", "diesel"]),
    ("gas pump", "Where would you usually find one of these: a gas station, a library or a hospital?", ["gas station", "petrol station", "filling station"]),
    ("golf ball", "Which sport is this ball made for?", ["golf"]),
    ("golf ball", "In the sport this ball is used for, how many holes are in a standard full round?", ["18", "eighteen"]),
    ("parachute", "People usually jump out of what when using one of these: an aircraft, a boat or a car?", ["aircraft", "airplane", "aeroplane", "plane", "helicopter"]),
]
for cls, q, ans in FACTS:
    p, _ = pic(cls)
    add(q, ans, ["vision", "flow"], image=p)

# ================================================================= 2. photo label + word skills
p, lab = pic("church")
add("Put the letters of this picture's class name in alphabetical order.", "".join(sorted(lab.lower().replace(" ", ""))), ["vision", "flow"], image=p)
p, lab = pic("tench")
add("what's the 3rd letter of the class name for this photo?", lab[2], ["vision", "flow"], image=p)
p, lab = pic("parachute")
add("How many consonants are there in the class name of the thing shown here?", N(letters(lab) - vowels(lab)), ["vision", "flow"], image=p)
p, lab = pic("garbage truck")
add("The class of this photo is two words. Give me its initials.", ["".join(w[0] for w in lab.split()).upper(), ".".join(w[0] for w in lab.split()).upper() + "."], ["vision", "flow"], image=p)
p, lab = pic("golf ball")
add("Swap the two words of this image's class name around.", " ".join(lab.split()[::-1]), ["vision", "flow"], image=p)
p, lab = pic("French horn")
first = min(["jungle", lab.lower(), "grape"])
add("Of these three, which comes first alphabetically: 'jungle', the class name of this photo, or 'grape'?", [first, first.split()[0]], ["vision", "flow"], image=p)
p, lab = pic("gas pump")
add("How many times does the letter p show up in the class name of this picture?", N(lab.lower().count("p")), ["vision", "flow"], image=p)
p, lab = pic("chain saw")
add("Ignoring spaces, does the class name of this photo have more letters than the name Maximilian?", YN(letters(lab) > letters("Maximilian")), ["vision", "flow"], image=p)
p, lab = pic("cassette player")
add("What's the last letter of the first word of this photo's class name?", lab.split()[0][-1], ["vision", "flow"], image=p)
p, lab = pic("English springer")
add("Take this photo's class name and reverse each word, keeping the words in the same order.", " ".join(w[::-1] for w in lab.lower().split()), ["vision", "flow"], image=p)
p, lab = pic("tench")
assert letters(lab) == letters("trout")
add("Which has more letters, the class name of this photo or the word 'trout'? Or are they tied?", ["same", "tied", "tie", "equal", "neither"], ["vision", "flow"], image=p)
p, lab = pic("church")
add("Where in the alphabet is the first letter of this photo's class name? Give the position, with A as 1.", N(ord(lab.lower()[0]) - 96), ["vision", "flow"], image=p)

# ================================================================= 3. photo-dependent arithmetic
p, _ = pic("garbage truck")
add("If the thing in this photo is a vehicle, renting it costs $18 a day. If it isn't, it costs $11 a day. How much for 5 days?", money(5 * 18), ["vision", "maths", "flow"], image=p)
p, _ = pic("parachute")
add("If this picture shows a musical instrument, add 48 and 27. If it doesn't, multiply them.", N(48 * 27), ["vision", "maths", "flow"], image=p)
p, _ = pic("English springer")
add("If this is an animal, how many legs would 7 of them have altogether? If it's not an animal, just say 0.", N(7 * 4), ["vision", "maths", "flow"], image=p)
p, _ = pic("church")
add("Is this a building? If so, give me 13 squared; if not, 12 squared.", N(13 ** 2), ["vision", "maths", "flow"], image=p)
p, _ = pic("tench")
add("If what's pictured lives in water, work out 2 to the power 7. Otherwise work out 3 to the power 4.", N(2 ** 7), ["vision", "maths", "flow"], image=p)
p, _ = pic("gas pump")
add("If this is something you'd see at a gas station, what's 15% of 80? Otherwise, what's 25% of 80?", N(12), ["vision", "maths", "flow"], image=p)
p, _ = pic("French horn")
add("If this object is used to make music, divide 144 by 12; if not, divide 144 by 16.", N(12), ["vision", "maths", "flow"], image=p)

# ================================================================= 4. shape pictures
p, sh = shapes(3)
add("Say squares cost $5 each and circles cost $2 each. What would all the squares and circles in this picture cost together?",
    money(5 * nshape(sh, "square") + 2 * nshape(sh, "circle")), ["vision", "maths"], image=p)
p, sh = shapes(6)
cc = {c: ncol(sh, c) for c in {s["colour"] for s in sh}}
mc = max(cc, key=cc.get)
assert sorted(cc.values())[-1] > sorted(cc.values())[-2]
add("My car is purple. Is the most common colour among these shapes the same as my car's colour?", YN(mc == "purple"), ["vision", "flow"], image=p)
p, sh = shapes(1)
assert clear_big(sh)
k = CORNERS[biggest(sh)["shape"]]
add("How many corners does the biggest shape in this picture have?", N(k) + (["none", "no corners"] if k == 0 else []), ["vision", "flow"], image=p)
p, sh = shapes(11)
add("Add up the corners of every shape in this image. Circles don't have any.", N(sum(CORNERS[s["shape"]] for s in sh)), ["vision", "maths"], image=p)
p, sh = shapes(4)
fr = Fraction(nshape(sh, "circle"), len(sh))
assert fr == Fraction(4, 7)
add("What fraction of the shapes in this picture are circles? Simplify it if you can.", [str(fr), "four sevenths", "four-sevenths"], ["vision", "maths"], image=p)
p, sh = shapes(16)
assert nshape(sh, "square") != nshape(sh, "circle")
add("Are there more squares or more circles in this picture?", ["squares", "square"] if nshape(sh, "square") > nshape(sh, "circle") else ["circles", "circle"], ["vision", "flow"], image=p)
p, sh = shapes(19)
add("How many of these shapes aren't black? Multiply that by 12.", N((len(sh) - ncol(sh, "black")) * 12), ["vision", "maths"], image=p)
p, sh = shapes(7)
assert clear_big(sh) and clear_small(sh)
add("Is the smallest shape in this image the same colour as the largest one?", YN(smallest(sh)["colour"] == biggest(sh)["colour"]), ["vision", "flow"], image=p)
p, sh = shapes(15)
add("Today is Thursday. Count the shapes in this picture and move that many days forward. What day is it then?", after("Thursday", len(sh)), ["vision", "flow"], image=p)
p, sh = shapes(22)
add("Count the triangles here, multiply by the number of sides a triangle has, then add 10.", N(nshape(sh, "triangle") * 3 + 10), ["vision", "maths"], image=p)
p, sh = shapes(9)
cs = sorted({s["colour"] for s in sh if s["shape"] == "square"})
assert len(cs) == 2
add("Name the colours of the squares in this picture, in alphabetical order.", [", ".join(cs), " and ".join(cs), " ".join(cs)], ["vision", "flow"], image=p)
p, sh = shapes(23)
add("How many shapes here are yellow or orange? If each of those is worth 2.5 points, how many points is that?", N((ncol(sh, "yellow") + ncol(sh, "orange")) * 2.5), ["vision", "maths"], image=p)
p, sh = shapes(21)
assert clear_big(sh)
FRUIT = {"blue": "blueberry", "yellow": "banana", "red": "strawberry"}
add("Look at the biggest shape. Which of these fruits is usually the same colour as it: banana, blueberry or strawberry?", [FRUIT[biggest(sh)["colour"]], {"blueberry": "blueberries", "banana": "bananas", "strawberry": "strawberries"}[FRUIT[biggest(sh)["colour"]]]], ["vision", "flow"], image=p)
p, sh = shapes(12)
add("Count the shapes in this picture, then subtract how many different kinds of shape (circle, square, triangle) there are.", N(len(sh) - len({s['shape'] for s in sh})), ["vision", "maths"], image=p)
p, sh = shapes(18)
assert clear_big(sh)
add("I lost count. How many shapes in this image have the same colour as the largest one, counting the largest one too?", N(ncol(sh, biggest(sh)["colour"])), ["vision", "flow"], image=p)
p, sh = shapes(2)
assert clear_big(sh)
add("Describe the largest shape here in two words: its colour, then its shape.", f"{biggest(sh)['colour']} {biggest(sh)['shape']}", ["vision", "flow"], image=p)
p, sh = shapes(5)
assert clear_big(sh)
add("Which takes up more space in this picture, the circle or the triangle?", biggest(sh)["shape"], ["vision", "flow"], image=p)
p, sh = shapes(10)
add("Take the number of red shapes, subtract the number of yellow ones, then add the number of circles.", N(ncol(sh, "red") - ncol(sh, "yellow") + nshape(sh, "circle")), ["vision", "maths"], image=p)
p, sh = shapes(0)
add("How many shapes in this image are blue? Write the count as a Roman numeral.", roman(ncol(sh, "blue")), ["vision", "flow"], image=p)
p, sh = shapes(14)
assert clear_small(sh)
add("What colour is the smallest shape? Give me that colour word with its letters sorted alphabetically.", "".join(sorted(smallest(sh)["colour"])), ["vision", "flow"], image=p)
p, sh = shapes(20)
pct = 100 * ncol(sh, "green") // len(sh)
add("What percentage of the shapes in this picture are green?", [f"{pct}%", f"{pct} percent", f"{pct} per cent", str(pct)] + (["half"] if pct == 50 else []), ["vision", "maths"], image=p)
p, sh = shapes(8)
add("Circles are worth 3 points and squares are worth 5. What's this picture's score?", N(3 * nshape(sh, "circle") + 5 * nshape(sh, "square")), ["vision", "maths"], image=p)
p, sh = shapes(17)
add("Of the colours in this picture, which one comes last alphabetically?", max(s["colour"] for s in sh), ["vision", "flow"], image=p)

# ================================================================= 5. speech + maths
w, d = say(range(1, 10))
add("Cinema tickets are $9 each. The recording says how many I need. What's the total?", money(9 * d), ["speech", "maths"], audio=w)
w, d = say()
add("Add 4 to the number you hear, then tell me the remainder when 100 is divided by the result.", N(100 % (d + 4)), ["speech", "maths"], audio=w)
w, d = say([0, 3, 6, 9])
add("Let n be the digit in the clip. Solve 3x - 2 = n + 10 for x.", N((d + 12) // 3), ["speech", "maths"], audio=w)
w, d = say(range(1, 10))
add("The number in this recording is how many friends are coming over. Each eats 3 slices of pizza and a pizza has 8 slices. How many pizzas should I order?", N(math.ceil(3 * d / 8)), ["speech", "maths"], audio=w)
w, d = say()
add("Is the digit in this audio clip a prime number?", YN(d in (2, 3, 5, 7)), ["speech", "maths"], audio=w)
w, d = say(range(0, 8))
add("What's the factorial of the number spoken here?", N(math.factorial(d)), ["speech", "maths"], audio=w)
w, d = say()
add("Multiply the spoken number by 37 and add up the digits of the answer.", N(sum(map(int, str(37 * d)))), ["speech", "maths"], audio=w)
w, d = say(range(1, 10))
add("A square's sides are as many metres long as the number in this recording. What's its area in square metres plus its perimeter in metres?", N(d * d + 4 * d), ["speech", "maths"], audio=w)

# ================================================================= 6. speech + language
w, d = say(range(1, 10))
add("It's Saturday today. What day will it be in five times as many days as the number said in this clip?", after("Saturday", 5 * d), ["speech", "maths", "flow"], audio=w)
SHOP = ["milk", "eggs", "bread", "butter", "cheese", "apples", "rice", "beans", "tea"]
w, d = say(range(1, 10))
add("Here's my shopping list: milk, eggs, bread, butter, cheese, apples, rice, beans, tea. Which item is at the position given by the number in the recording?", SHOP[d - 1], ["speech", "flow"], audio=w)
w, d = say()
add("My PIN is 582. Swap its middle digit for the one you hear in this clip. What's the new PIN?", [f"5{d}2", f"5 {d} 2"], ["speech", "flow"], audio=w)
w, d = say()
add("Write the spoken number as a word. Which of its letters comes earliest in the alphabet?", min(words(d)), ["speech", "flow"], audio=w)
w, d = say(range(1, 10))
add("Which month of the year has the number said in this recording? January is 1.", date(2027, d, 1).strftime("%B"), ["speech", "flow"], audio=w)
w, d = say(range(1, 10))
add("Start at the letter A and step forward through the alphabet as many places as the number in the audio. Which letter do you land on?", chr(65 + d), ["speech", "flow"], audio=w)
w, d = say([0, 1, 2, 3, 4, 6, 7, 8, 9])
add("Is the number in this recording bigger than the number of letters in the word 'seven'?", YN(d > 5), ["speech", "flow"], audio=w)
PLANETS = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
w, d = say(range(1, 9))
add("Counting outward from the Sun, which planet is at the position said in this clip?", PLANETS[d - 1], ["speech", "flow"], audio=w)

# ================================================================= 7. speech + code
w, d = say()
add("f(1) = 4, f(2) = 7, f(5) = 16. Work out f and apply it to the digit you hear.", N(3 * d + 1), ["speech", "code"], audio=w)
w, d = say()
add("Here's a function's behaviour: [2, 5] -> 7, [10, 1, 1] -> 12, [3] -> 3. Run it on a list made of the spoken digit, 8 and 4.", N(d + 12), ["speech", "code"], audio=w)
w, d = say()
add("'dog' becomes 'dogdog' and 'ab' becomes 'abab'. Code that up and run it on the spoken number written as an English word.", words(d) * 2, ["speech", "code"], audio=w)
w, d = say()
add("g(0) = 1, g(1) = 2, g(3) = 8, g(4) = 16. What is g of the number in the recording?", N(2 ** d), ["speech", "code"], audio=w)
w, d = say()
add("A program gives 7 -> 'odd', 10 -> 'even', 3 -> 'odd', 4 -> 'even'. What does it print for three times the spoken digit?", "even" if 3 * d % 2 == 0 else "odd", ["speech", "code", "maths"], audio=w)
w, d = say()
add("h(2) = 5, h(3) = 10, h(4) = 17, h(6) = 37. Write h, then evaluate it at the number said in the clip.", N(d * d + 1), ["speech", "code"], audio=w)

# ================================================================= 8. speech + grids
o = out("flipH")
vals = sorted({x for r in o for x in r if x})
w, d = say(vals)
add(lay("flipH", 0) + "\nApply the same change to the test grid. How many cells of the result hold the digit spoken in the recording?", N(cnt(o, d)), ["arc", "speech"], audio=w)
o = out("gravity")
w, d = say(range(1, 10))
add(lay("gravity", 2) + "\nFigure out the rule and apply it to the last grid. Multiply the sum of its bottom row by the number in the clip.", N(sum(o[-1]) * d), ["arc", "speech", "maths"], audio=w)
o = out("rot90")
w, d = say()
add("Grid puzzle:\n" + lay("rot90", 4) + "\nWhat number ends up in the top-left corner of the answer? Add the spoken digit to it.", N(o[0][0] + d), ["arc", "speech"], audio=w)
o = out("inc")
w, d = say([x for x in range(10) if x != nz(o)])
add(lay("inc", 3) + "\n\nSolve the puzzle. Does the output have more non-zero cells than the number spoken in the audio?", YN(nz(o) > d), ["arc", "speech", "flow"], audio=w)

# ================================================================= 9. speech + pictures
p, lab = pic("golf ball")
w, d = say()
add("Multiply the spoken digit by the number of words in this photo's class name.", N(d * len(lab.split())), ["speech", "vision", "maths"], image=p, audio=w)
p, sh = shapes(13)
w, d = say([len(sh)])
add("Does the number you hear match the number of shapes in the picture?", YN(d == len(sh)), ["speech", "vision"], image=p, audio=w)
p, sh = shapes(9)
w, d = say()
tot = d + len(sh)
add("Add the spoken digit to the number of shapes here. Is the total a prime number?", YN(tot > 1 and all(tot % q for q in range(2, tot))), ["speech", "vision", "maths"], image=p, audio=w)
p, lab = pic("cassette player")
w, d = say()
add("If the photo shows an animal, add 10 to the spoken digit. If not, subtract the spoken digit from 10.", N(10 - d), ["speech", "vision", "maths"], image=p, audio=w)
p, sh = shapes(22)
w, d = say(range(1, 10))
add("Each triangle in the picture scores as many points as the number in the recording. How many points do the triangles score in total?", N(nshape(sh, "triangle") * d), ["speech", "vision", "maths"], image=p, audio=w)
p, lab = pic("parachute")
w, d = say(range(1, 10))
add("Use the spoken digit to pick a letter from this photo's class name, where 1 means the first letter. Which letter do you get?", lab[d - 1], ["speech", "vision", "flow"], image=p, audio=w)

# ================================================================= 10. maths + language
add("A train leaves at 9:40 and the trip takes 2 hours 35 minutes. What time does it get in?", ["12:15", "12.15", "12:15 pm"], ["maths", "flow"])
add("Alice is three times as old as Ben. In 10 years she'll be twice his age. How old is Alice now? Answer in words.", wv(30), ["maths", "flow"])
ps = sum(q for q in range(2, 20) if all(q % r for r in range(2, q)))
add("Add up all the prime numbers below 20. What day of the week is that many days after a Monday?", after("Monday", ps), ["maths", "flow"])
mult = [m for m in range(51, 200) if m % 7 == 0]
add("List the multiples of 7 that are bigger than 50, smallest first. What's the third one on the list?", N(mult[2]), ["maths", "flow"])
nums = [14, 3, 27, 8, 19]
med = sorted(nums)[2]
add("Remember these numbers: 14, 3, 27, 8, 19. Find their median and square it.", N(med ** 2), ["maths", "flow"])
add("A recipe needs 250 g of flour for 10 cookies. How many grams do I need for 36 cookies? Give the number in words.", wv(250 * 36 // 10), ["maths", "flow"])
dd = (date(2027, 4, 17) - date(2027, 3, 3)).days
add("Counting from March 3 to April 17 this year (don't count March 3 itself), how many days is that? Is it more than six weeks?", YN(dd > 42), ["maths", "flow"])
add("Solve x^2 - 5x - 14 = 0 and spell out the positive root.", ["seven"], ["maths", "flow"])
add("What's 17 times 23? Reverse the digits of that result and subtract the original from it.", N(int(str(17 * 23)[::-1]) - 17 * 23), ["maths", "flow"])
weeks = math.ceil(200 / 15)
add("Sam puts $15 in a jar every Monday, starting Monday, January 4, 2027. On what date does the jar first hold at least $200?", D(date(2027, 1, 4) + timedelta(weeks=weeks - 1)), ["maths", "flow"])
add("Which is bigger, 2^20 or 10^6, and by how much?", N(2 ** 20 - 10 ** 6), ["maths", "flow"])
m35 = sum(1 for i in range(1, 51) if i % 3 == 0 or i % 5 == 0)
add("How many whole numbers from 1 to 50 are multiples of 3 or 5? Is that count a prime number?", YN(all(m35 % q for q in range(2, m35))), ["maths", "flow"])
add("A rectangle is three times as long as it is wide and its perimeter is 64 cm. What's its area in square centimetres, written in words?", wv(8 * 24), ["maths", "flow"])
add("Kate, Leo and Mia split $84 in the ratio 2:3:2. Which of them ends up with $36?", "Leo", ["maths", "flow"])
fib = [1, 1]
while len(fib) < 10:
    fib.append(fib[-1] + fib[-2])
add("The sequence 1, 1, 2, 3, 5, ... goes on with each number the sum of the two before it. Is the 10th number divisible by 5?", YN(fib[9] % 5 == 0), ["maths", "flow"])
add("Half of a number plus 7 is 19. Is that number a perfect square?", YN(math.isqrt(24) ** 2 == 24), ["maths", "flow"])
add("Ann is 34, Bo is 29 and Cy is 41. How old will the youngest be when the oldest turns 50?", N(29 + 50 - 41), ["maths", "flow"])

# ================================================================= 11. code + language
s = "".join(c for c in "education" if c not in "aeiou")
add("'banana' -> 'bnn', 'apple' -> 'ppl', 'sky' -> 'sky'. Write that as a function and use it on 'education'. How many letters does the result have?", N(len(s)), ["code", "flow"])
r = [x for x in [12, 7, 10, 3, 4] if x % 2 == 0]
add("[3, 8, 1, 6] -> [8, 6], [5, 2, 4] -> [2, 4], [7, 9] -> []. Turn this into code and run it on [12, 7, 10, 3, 4]. What's the last number in the output?", N(r[-1]), ["code", "flow"])
add("f('cat') = 'c', f('hello world') = 'hw', f('big red bus') = 'brb'. What is f('see you later alligator')?", "syla", ["code", "flow"])
sh1 = "".join(chr((ord(c) - 97 + 1) % 26 + 97) for c in "cold")
add("in: 'abc' out: 'bcd'\nin: 'xyz' out: 'yza'\nin: 'hal' out: 'ibm'\nWhat comes out for 'cold'?", sh1, ["code", "flow"])
add("Check which of these the rule accepts: 'level' -> true, 'hello' -> false, 'noon' -> true, 'abca' -> false. Now try 'racecar', 'rotator' and 'rotten'. How many of the three come out true?", N(sum(x == x[::-1] for x in ["racecar", "rotator", "rotten"])), ["code", "flow"])
dd7 = list(dict.fromkeys([7, 2, 7, 9, 2, 8]))
add("[3, 1, 3, 2, 1] -> [3, 1, 2], [5, 5, 5] -> [5], [4, 6] -> [4, 6]. Run the same thing on [7, 2, 7, 9, 2, 8]. How many numbers come out?", N(len(dd7)), ["code", "flow"])
add("f('2027-01-01') = 'Friday', f('2027-01-04') = 'Monday', f('2027-03-01') = 'Monday'. What is f('2027-02-14')?", date(2027, 2, 14).strftime("%A"), ["code", "flow"])
add("('apple', 2) -> 'p', ('banana', 1) -> 'b', ('cherry', 6) -> 'y'. What does ('strawberry', 7) give?", "strawberry"[6], ["code", "flow"])
add("'the cat sat' -> 3, 'hi' -> 1, 'a b c d' -> 4. Run this on 'I think therefore I am' and write the result as a word.", wv(5), ["code", "flow"])
add("Learn the rule: 'sun' -> 'uns', 'mat' -> 'atm', 'house' -> 'ouseh'. Apply it to 'planet', then reverse what you get.", ("lanet" + "p")[::-1], ["code", "flow"])

# ================================================================= 12. code + maths
add("f(1) = 1, f(2) = 3, f(3) = 6, f(4) = 10. Write f and compute f(20).", N(20 * 21 // 2), ["code", "maths"])
add("First solve 4x + 9 = 41. Then, given f(2) = 11, f(5) = 26 and f(0) = 1, find f and evaluate it at x.", N(5 * 8 + 1), ["code", "maths"])
add("p(12) = [2, 2, 3], p(9) = [3, 3], p(7) = [7], p(20) = [2, 2, 5]. Run p on 360. What's the largest number in the output?", N(5), ["code", "maths"])
add("A farmer has 4 pens with 13 sheep in each and sells 9 sheep. Feed the number of sheep left into this function: f(10) = 4, f(25) = 1, f(13) = 1, f(30) = 0, f(8) = 2.", N((4 * 13 - 9) % 6), ["code", "maths"])
add("f(1) = 2, f(2) = 6, f(3) = 12, f(4) = 20. What's f(10) minus the least common multiple of 12 and 18?", N(10 * 11 - 36), ["code", "maths"])
add("s([2, 3]) = 13, s([1, 1, 1]) = 3, s([4]) = 16, s([0, 5]) = 25. Apply s to the list of all positive divisors of 10.", N(sum(x * x for x in [1, 2, 5, 10])), ["code", "maths"])
add("Given f(3) = 10, f(6) = 19 and f(10) = 31, what is f(f(2))?", N(3 * (3 * 2 + 1) + 1), ["code", "maths"])

# ================================================================= 13. grids + language
o = out("rot90")
add(lay("rot90", 0) + "\nWork out the output grid. Read its top row left to right as a three-digit number. Is that number bigger than 300?", YN(int("".join(map(str, o[0]))) > 300), ["arc", "flow"])
o = out("crop")
h, wd_ = len(o), len(o[0])
add(lay("crop", 3) + "\n\nOnce you've applied the rule, how big is the result? Rows by columns.", [f"{h}x{wd_}", f"{h} x {wd_}", f"{h} by {wd_}", f"{words(h)} by {words(wd_)}", f"{h}×{wd_}"], ["arc", "flow"])
o = out("mirror_lr")
add("Look at these before/after pairs:\n" + lay("mirror_lr", 2) + "\nAfter applying the rule, does each row of the result read the same backwards as forwards?", YN(all(r == r[::-1] for r in o)), ["arc", "flow"])
o = out("swap12")
cc = {v: cnt(o, v) for v in range(10)}
top = max(cc, key=cc.get)
assert sorted(cc.values())[-1] > sorted(cc.values())[-2]
add(lay("swap12", 4) + "\n\nWhich number appears most often in the output?", N(top), ["arc", "flow"])
o = out("rowfill")
add(lay("rowfill", 1) + "\nHow many rows of the output are completely filled with a single non-zero number?", N(sum(1 for r in o if r[0] and len(set(r)) == 1)), ["arc", "flow"])
o = out("keep3")
colc = [sum(o[i][j] == 3 for i in range(len(o))) for j in range(len(o[0]))]
bc = colc.index(max(colc)) + 1
assert sorted(colc)[-1] > sorted(colc)[-2]
add(lay("keep3", 0) + "\nWhich column of the output has the most 3s? Count columns from 1 on the left.", [str(bc), f"column {bc}", words(bc)], ["arc", "flow"])
o = out("border8")
add(lay("border8", 2) + "\nAfter applying the rule, what's in row 2, column 4 of the result? Rows and columns start at 1.", N(o[1][3]), ["arc", "flow"])
o = out("paint_down")
cc = {v: cnt(o, v) for v in range(1, 10)}
top = max(cc, key=cc.get)
assert sorted(cc.values())[-1] > sorted(cc.values())[-2]
add("Figure out the pattern.\n\n" + lay("paint_down", 3) + "\n\nIgnoring zeros, which number fills the most cells of the output?", N(top), ["arc", "flow"])
o = out("tile2")
add(lay("tile2", 4) + "\n\nFill in the missing output. What is its bottom row?", [" ".join(map(str, o[-1])), "[" + ", ".join(map(str, o[-1])) + "]", "".join(map(str, o[-1]))], ["arc", "flow"])
o = out("invert")
rc = [r.count(6) for r in o]
assert sorted(rc)[-1] > sorted(rc)[-2]
br = rc.index(max(rc)) + 1
add(lay("invert", 0) + "\nIn the output, which row has the most 6s? Top row is row 1.", [str(br), f"row {br}", words(br), "bottom"] if br == len(o) else [str(br), f"row {br}", words(br)], ["arc", "flow"])
o = out("flipV2")
add(lay("flipV2", 1) + "\nSolve it. Is the 8 in the top half or the bottom half of the output?", ["bottom"] if [i for i, r in enumerate(o) if 8 in r][0] >= len(o) / 2 else ["top"], ["arc", "flow"])

# ================================================================= 14. grids + maths
o = out("gravity2")
fr = Fraction(sum(map(sum, o)), nz(o))
add(lay("gravity2", 1) + "\nTake the output grid. Divide the sum of all its numbers by how many non-zero cells it has. Give the exact answer.", [str(fr), f"{float(fr):g}"] if fr.denominator != 1 else N(int(fr)), ["arc", "maths"])
o = out("scale3")
p5 = 100 * cnt(o, 5) / (len(o) * len(o[0]))
add(lay("scale3", 0) + "\nWhat percentage of the output grid's cells are 5s?", [f"{p5:g}%", f"{p5:g} percent", f"{p5:g}"] + (["half"] if p5 == 50 else []), ["arc", "maths"])
o = out("shiftR")
add(lay("shiftR", 3) + "\n\nMultiply together all the non-zero numbers in the solved output.", N(math.prod(x for r in o for x in r if x)), ["arc", "maths"])
o = out("mirror_tb")
add(lay("mirror_tb", 4) + "\n\nAdd up each column of the output. What's the largest column total?", N(max(sum(c) for c in zip(*o))), ["arc", "maths"])
o = out("rot180")
add(lay("rot180", 2) + "\nRead each row of the answer as a three-digit number (leading zeros are fine) and add the three numbers.", N(sum(int("".join(map(str, r))) for r in o)), ["arc", "maths"])
o = out("swap34")
add(lay("swap34", 0) + "\nSolve the test. Then work out (number of 4s in the output) squared minus (number of 3s).", N(cnt(o, 4) ** 2 - cnt(o, 3)), ["arc", "maths"])

# ================================================================= 15. grids + code
o = out("rec69")
add(lay("rec69", 0) + "\nCount the 9s in the output, then run this function on that count: f(1) = 3, f(2) = 5, f(4) = 9.", N(2 * cnt(o, 9) + 1), ["arc", "code"])
o = out("transpose")
add(lay("transpose", 1) + "\nTake the first row of the output as a list and apply the rule [1, 2] -> [2, 4], [0, 5] -> [0, 10], [3] -> [6]. What do the numbers in the result add up to?", N(2 * sum(o[0])), ["arc", "code"])
o = out("flipV")
add(lay("flipV", 2) + "\nSomeone wrote a function where [3, 0, 4] -> 7, [1, 1] -> 2 and [0] -> 0. Run it on the bottom row of the output.", N(sum(o[-1])), ["arc", "code"])
o = out("scale2")
add(lay("scale2", 3) + "\n\ng(2) = 4, g(3) = 9, g(5) = 25. Apply g to the number of rows in the solved output.", N(len(o) ** 2), ["arc", "code"])

# ================================================================= 16. grids + pictures
o = out("flipH")
p, sh = shapes(0)
add(lay("flipH", 1) + "\nAdd the number of circles in the attached picture to the number of non-zero cells in the output.", N(nshape(sh, "circle") + nz(o)), ["arc", "vision", "maths"], image=p)
o = out("rot90b")
p, lab = pic("French horn")
add(lay("rot90b", 0) + "\nIf the photo shows a musical instrument, how many 7s are in the output? If not, how many 0s?", N(cnt(o, 7)), ["arc", "vision"], image=p)
o = out("inc2")
p, sh = shapes(14)
add(lay("inc2", 4) + "\n\nHow many cells in the output equal the number of shapes in the picture?", N(cnt(o, len(sh))) + (["none"] if cnt(o, len(sh)) == 0 else []), ["arc", "vision"], image=p)
o = out("mirror_lr2")
p, lab = pic("golf ball")
add(lay("mirror_lr2", 2) + "\nMultiply the width of the output grid by the number of words in the photo's class name.", N(len(o[0]) * len(lab.split())), ["arc", "vision", "maths"], image=p)

# ================================================================= 17. three skills
p, lab = pic("tench")
add("Examples: 'sun' -> 'uns', 'mat' -> 'atm', 'house' -> 'ouseh'. Write the function and apply it to the class name of this photo.", lab[1:] + lab[0], ["vision", "code"], image=p)
p, lab = pic("parachute")
add("Count the letters in this photo's class name, then feed that count into f, where f(1) = 7, f(2) = 10 and f(3) = 13.", N(3 * letters(lab) + 4), ["vision", "code", "flow"], image=p)
p, sh = shapes(16)
add("f(2) = 1, f(5) = 4, f(9) = 8. Apply f to the number of shapes in this picture.", N(len(sh) - 1), ["vision", "code"], image=p)
w, d = say(range(2, 10))
add("I have as many dozen eggs as the number in this recording, and I use 17 of them. How many are left? Write the answer in words.", wv(12 * d - 17), ["speech", "maths", "flow"], audio=w)
w, d = say(range(1, 10))
add("A club meets every N days, where N is the number in the clip. The first meeting is on Monday, March 1, 2027. On which weekday is the fourth meeting?", (date(2027, 3, 1) + timedelta(days=3 * d)).strftime("%A"), ["speech", "maths", "flow"], audio=w)
o = out("mirror_tb")
w, d = say(range(1, 10))
add(lay("mirror_tb", 0) + "\nSolve it, count the 6s in the output, multiply by the spoken digit and subtract 1.", N(cnt(o, 6) * d - 1), ["arc", "speech", "maths"], audio=w)
add("Solve 2x + 3 = 17. Then, if f(1) = 'a', f(2) = 'b' and f(26) = 'z', what is f(x)?", chr(96 + 7), ["maths", "code"])
o = out("crop")
mid = o[len(o) // 2]
add(lay("crop", 0) + "\n[4, 0, 2] -> 2, [1, 1, 0, 0] -> 2, [0, 0] -> 0, [5] -> 1. Run that function on the middle row of the output. Is the result even?", YN(sum(x != 0 for x in mid) % 2 == 0), ["arc", "code", "flow"])
p, lab = pic("tench")
w, d = say([letters(lab)])
add("Is the number spoken in the clip equal to the number of letters in this photo's class name?", YN(d == letters(lab)), ["speech", "vision", "flow"], image=p, audio=w)
o = out("rowfill")
p, sh = shapes(3)
add(lay("rowfill", 2) + "\nMultiply the number of completely filled rows in the output by the number of circles in the picture.", N(sum(1 for r in o if r[0] and len(set(r)) == 1) * nshape(sh, "circle")), ["arc", "vision", "maths"], image=p)
add("Work out 3^4. The rule 12 -> 3, 405 -> 9, 7 -> 7, 1000 -> 1 turns it into another number. Is that number odd or even?", "odd" if sum(map(int, str(81))) % 2 else "even", ["maths", "code", "flow"])
w, d = say()
add("'one' -> 'eno', 'two' -> 'owt', 'four' -> 'ruof'. What does the same rule give for the spoken number written as a word?", words(d)[::-1], ["speech", "code", "flow"], audio=w)
p, sh = shapes(7)
w, d = say(range(1, 10))
add("Every blue shape in this picture is worth as many dollars as the number in the recording. What are all the blue shapes worth together?", money(ncol(sh, "blue") * d), ["speech", "vision", "maths"], image=p, audio=w)
o = out("swap34")
w, d = say()
add(lay("swap34", 3) + "\n\nAfter you solve it, does the spoken digit appear anywhere in the output?", YN(any(d in r for r in o)), ["arc", "speech", "flow"], audio=w)
p, lab = pic("golf ball")
add("I played 3 full rounds of the sport this ball is used for. How many holes is that altogether?", N(3 * 18), ["vision", "maths", "flow"], image=p)
p, lab = pic("English springer")
add("I take 3 of these animals for a walk. How many legs are there between them and me?", N(3 * 4 + 2), ["vision", "maths", "flow"], image=p)
p, lab = pic("church")
add("Think about the day of the week when the main services in a building like this take place. If today is Wednesday, how many days until the next one?", N(4), ["vision", "maths", "flow"], image=p)
o = out("flipH")
add(lay("flipH", 4) + "\n\nWhat's the sum of the output's first column? Write the number as a word.", wv(sum(r[0] for r in o)), ["arc", "maths", "flow"])
add("g([3, 1, 2]) = 3, g([10, 4]) = 10, g([7]) = 7. Run g on the list of how many days January, February, March and April have in 2027.", N(31), ["code", "flow"])
p, sh = shapes(23)
A, B = nshape(sh, "circle"), nshape(sh, "square")
add("Call the number of circles in this picture A and the number of squares B. What's A times B plus A?", N(A * B + A), ["vision", "maths"], image=p)
w, d = say()
add("Let x solve 2x = 4n, where n is the spoken digit. Given f(1) = 0, f(2) = 3, f(3) = 8, what is f(x)?", N((2 * d) ** 2 - 1), ["speech", "maths", "code"], audio=w)
o = out("crop")
p, sh = shapes(4)
add(lay("crop", 1) + "\nDoes the solved output have more cells than there are shapes in the picture?", YN(len(o) * len(o[0]) > len(sh)), ["arc", "vision", "flow"], image=p)
add("The numbers 5, 12, 8, 20 and 15 are in a bag. Pick out the ones that are multiples of 4, write a function that doubles each number in a list, and run it on your picks. What's the total?", N(2 * (12 + 8 + 20)), ["code", "maths", "flow"])
p, lab = pic("chain saw")
w, d = say(range(1, 10))
add("If this tool is used for cutting wood, multiply the spoken digit by 11. If not, multiply it by 13.", N(11 * d), ["vision", "speech", "maths"], image=p, audio=w)
p, lab = pic("garbage truck")
add("Remember the class name of this photo. Now, which is longer in letters: that name, or 'wheelbarrow'?", ["wheelbarrow"] if letters("wheelbarrow") > letters(lab) else [lab], ["vision", "flow"], image=p)
o = out("paint_down")
add(lay("paint_down", 1) + "\nThere's a function with f(1) = 1, f(2) = 4, f(3) = 9. Apply it to how many 6s are in the output, then say if the result is even.", YN(cnt(o, 6) ** 2 % 2 == 0), ["arc", "code", "flow"])
w, d = say(range(1, 10))
add("Bread costs $2.40 a loaf. I buy as many loaves as the number in this recording and pay with a $50 note. How much change should I get?", money(50 - 2.4 * d), ["speech", "maths"], audio=w)
p, sh = shapes(12)
add("Write a function from these examples: 'red' -> 3, 'green' -> 5, 'purple' -> 6. Apply it to the colour of the biggest shape in this picture.", N(len(biggest(sh)["colour"])), ["vision", "code"], image=p)
p, sh = shapes(10)
w, d = say()
add("Remember this list: 4, 9, 2. Append the number of circles in the picture and the spoken digit to it. What's the sum of the list now?", N(4 + 9 + 2 + nshape(sh, "circle") + d), ["vision", "speech", "flow"], image=p, audio=w)
add("A jacket is $80 and goes on sale for 25% off. Then there's 10% tax on the sale price. What's the final price? Is it under $70?", YN(80 * 0.75 * 1.1 < 70), ["maths", "flow"])
o = out("tile2")
add(lay("tile2", 0) + "\nSolve it. Then solve 2y = the number of 7s in the output. What's y?", N(cnt(o, 7) // 2) if cnt(o, 7) % 2 == 0 else [f"{cnt(o, 7) / 2:g}"], ["arc", "maths"])
p, lab = pic("gas pump")
add("What does this machine give out? Of the words 'fuel', 'water' and 'bread', count the letters of the one that matches best and multiply by 6.", N(4 * 6), ["vision", "maths", "flow"], image=p)
w, d = say(range(1, 10))
add("Today is Tuesday, March 16, 2027. My parcel arrives in twice as many days as the number in this clip. On what date does it arrive?", D(date(2027, 3, 16) + timedelta(days=2 * d)), ["speech", "maths", "flow"], audio=w)
o = out("gravity2")
add("Here's a grid puzzle in JSON form.\n" + lay("gravity2", 1) + "\nWrite a function from f([1, 0, 1]) = 2, f([4, 4]) = 8, f([0]) = 0 and run it on the bottom row of the output.", N(sum(o[-1])), ["arc", "code"])
p, sh = shapes(19)
add("Each square in this picture is a box holding 6 apples and each circle a bag holding 4. How many apples in all? Say the answer in words.", wv(6 * nshape(sh, "square") + 4 * nshape(sh, "circle")), ["vision", "maths", "flow"], image=p)
add("Three friends have 12, 7 and 15 marbles. The one with the most gives 4 to the one with the fewest. Who has the most now, and how many? Give the number.", N(max(12, 7 + 4, 15 - 4)), ["maths", "flow"])
p, lab = pic("parachute")
add("Is this something you'd use for skydiving? If yes, compute 7 * 8 - 6; if no, compute 7 * 8 + 6.", N(50), ["vision", "maths", "flow"], image=p)
w, d = say()
add("Write a function that turns [1, 2, 3] into [3, 2, 1] and [5, 9] into [9, 5]. Run it on [the spoken digit, 0, 7] and read the result as a three-digit number.", N(int(f"70{d}")), ["speech", "code", "flow"], audio=w)
o = out("rot180")
p, sh = shapes(8)
add(lay("rot180", 3) + "\n\nIs the largest number in the output bigger than the number of shapes in the picture times 3?", YN(max(max(r) for r in o) > 3 * len(sh)), ["arc", "vision", "maths"], image=p)

# ================================================================= 18. four skills
p, lab = pic("tench")
w, d = say()
add("f(1) = 2, f(2) = 4, f(5) = 10. Run f on the spoken digit plus the number of letters in this photo's class name, then take away 3.", N(2 * (d + letters(lab)) - 3), ["speech", "vision", "code", "maths"], image=p, audio=w)
o = out("rec69")
w, d = say(range(1, 10))
n9 = cnt(o, 9) * d
add(lay("rec69", 2) + "\nSolve the grid. Multiply the number of 9s in the output by the spoken digit. What weekday is that many days after a Tuesday?", after("Tuesday", n9), ["arc", "speech", "maths", "flow"], audio=w)
p, sh = shapes(1)
x = (8 + ncol(sh, "green")) // 2
assert (8 + ncol(sh, "green")) % 2 == 0
add("Let n be the number of green shapes in this picture. Solve 5x - n = 3x + 8, then put x into the function with f(2) = 5, f(4) = 9, f(6) = 13. Write the answer as a word.", wv(2 * x + 1), ["vision", "maths", "code", "flow"], image=p)
o = out("shiftR")
p, sh = shapes(15)
w, d = say(range(1, 10))
add(lay("shiftR", 0) + "\nCount the 7s in the output, add the number of triangles in the picture, and multiply by the spoken digit.", N((cnt(o, 7) + nshape(sh, "triangle")) * d), ["arc", "vision", "speech", "maths"], image=p, audio=w)
w, d = say()
add("Today is Friday, January 1, 2027. With f(1) = 3, f(2) = 5, f(3) = 7, move forward f(n) days, where n is the spoken digit. What's the date then?", D(date(2027, 1, 1) + timedelta(days=2 * d + 1)), ["speech", "code", "flow", "maths"], audio=w)
o = out("keep3")
add(lay("keep3", 2) + "\nLet k be the number of 3s in the output. Solve 2y + k = 20, then use f(1) = 1, f(2) = 8, f(3) = 27 to get f(y) if y is a whole number; otherwise answer 'none'.", N(((20 - cnt(o, 3)) // 2) ** 3) if (20 - cnt(o, 3)) % 2 == 0 else ["none"], ["arc", "maths", "code", "flow"])
p, lab = pic("golf ball")
w, d = say(range(1, 10))
add("I played as many full rounds of this ball's sport as the number in the recording. How many holes did I play?", N(18 * d), ["speech", "vision", "maths", "flow"], image=p, audio=w)
o = out("inc2")
p, lab = pic("church")
w, d = say()
add(lay("inc2", 1) + "\nThe class name of the photo has some number of letters. Add that to the sum of the output's numbers, then subtract the spoken digit.", N(letters(lab) + sum(map(sum, o)) - d), ["arc", "vision", "speech", "maths"], image=p, audio=w)

# ================================================================= 19. more mixes to balance the skills
w, d = say(range(1, 10))
add("My phone number ends in 4, 7, 1. Which position (1st, 2nd or 3rd) holds the largest of those digits? Multiply that position by the spoken digit.", N(2 * d), ["speech", "flow", "maths"], audio=w)
w, d = say()
add("f(0) = 5, f(1) = 4, f(4) = 1, f(5) = 0. What's f of the digit in the recording? Could be negative.", N(5 - d), ["speech", "code"], audio=w)
o = out("transpose")
w, d = say(range(1, 10))
add(lay("transpose", 3) + "\n\nHow many rows does the output have? Multiply that by the number in the clip.", N(len(o) * d), ["arc", "speech", "maths"], audio=w)
o = out("scale3")
add(lay("scale3", 2) + "\nHow many cells does the output grid have in total? Is that a square number?", YN(math.isqrt(len(o) * len(o[0])) ** 2 == len(o) * len(o[0])), ["arc", "maths"])
o = out("rot90b")
add(lay("rot90b", 3) + "\n\nGive me the output grid.", gridans(o), ["arc", "flow"])
o = out("flipV2")
add("Before writing anything, solve this puzzle:\n" + lay("flipV2", 4) + "\n\nThen write a function that turns 'ab' into 'ba' and 'xyz' into 'zyx', and run it on the top row of the output read as a string of digits.", "".join(map(str, o[0]))[::-1], ["arc", "code", "flow"])
add("Learn from these pairs: 2 -> 'two', 5 -> 'five', 9 -> 'nine'. Now give the output for 4 + 3.", "seven", ["code", "maths", "flow"])
add("These pairs follow one rule: (3, 4) -> 5, (6, 8) -> 10, (5, 12) -> 13. What does (9, 12) give? Is it odd?", YN(15 % 2 == 1), ["code", "maths", "flow"])
w, d = say(range(1, 10))
add("A car travels 60 km every hour. How far does it go in a number of hours equal to the spoken digit, in metres?", N(60000 * d), ["speech", "maths"], audio=w)
p, sh = shapes(20)
w, d = say()
add("f(1) = 4, f(2) = 5, f(10) = 13. Apply f to the number of shapes in the picture, then add the spoken digit.", N(len(sh) + 3 + d), ["vision", "speech", "code"], image=p, audio=w)
p, lab = pic("cassette player")
add("What kind of tape does this device play? Does the name of that kind of tape start with a vowel?", ["no"], ["vision", "flow"], image=p)
add("Maria was born on February 29, 2024. How many real February 29ths will she have had by the end of 2036, counting the day she was born?", N(sum(1 for y in range(2024, 2037) if y % 4 == 0 and (y % 100 or y % 400 == 0))), ["maths", "flow"])
add("Write a function from these examples: [1, 2, 3, 4] -> [2, 4], [10, 15, 20] -> [10, 20], [1, 3] -> []. Apply it to [the gcd of 12 and 18, 9, 14]. How many numbers are in the result?", N(len([x for x in [6, 9, 14] if x % 2 == 0])), ["code", "maths", "flow"])
o = out("swap12")
p, sh = shapes(2)
add(lay("swap12", 0) + "\nHow many cells of the output hold the number of shapes in this picture?", N(cnt(o, len(sh))), ["arc", "vision"], image=p)
o = out("border8")
w, d = say(range(1, 10))
add(lay("border8", 4) + "\n\nHow many 8s are in the output? Divide that by the spoken digit and give the remainder.", N(cnt(o, 8) % d), ["arc", "speech", "maths"], audio=w)
p, lab = pic("French horn")
w, d = say(range(1, 10))
add("Which section of the orchestra (strings, woodwind, brass or percussion) does this instrument belong to? Count the letters in that section's name and multiply by the spoken digit.", N(5 * d), ["vision", "speech", "maths", "flow"], image=p, audio=w)
o = out("mirror_lr2")
add(lay("mirror_lr2", 0) + "\nYou have f(1) = 10, f(2) = 20, f(3) = 30. Apply f to the number of 5s in the output.", N(10 * cnt(o, 5)), ["arc", "code"])
o = out("invert")
add(lay("invert", 2) + "\nf([0, 6]) = [6, 0] and f([6, 6, 0]) = [0, 6, 6]. Apply f to the output's first row and read it as one number.", N(int("".join(map(str, o[0][::-1])))), ["arc", "code"])
add("Nina has $120. She spends a third on books and a quarter of the rest on lunch. How much does she have left? Then say which of these she can still buy: a $55 bag, a $65 coat, or a $95 lamp.", ["bag", "$55 bag", "55 bag"], ["maths", "flow"])
add("Solve the system x + y = 11, x - y = 3. Write a function from f(2) = 6, f(3) = 9, f(10) = 30 and run it on x times y.", N(3 * 7 * 4), ["maths", "code"])

# ================================================================= 20. extra three-skill mixes
o = out("rot90b")
anti = sum(o[i][len(o) - 1 - i] for i in range(len(o)))
add(lay("rot90b", 2) + "\nAdd up the diagonal of the output that runs from the top-right corner to the bottom-left. Then apply f, where f(2) = 4, f(3) = 9, f(10) = 100.", N(anti ** 2), ["arc", "code", "maths"])
o = out("scale2")
w, d = say(range(1, 10))
add(lay("scale2", 1) + "\ng(1) = 3, g(2) = 4, g(7) = 9. Apply g to the number of 4s in the output multiplied by the spoken digit.", N(cnt(o, 4) * d + 2), ["arc", "speech", "code", "maths"], audio=w)
w, d = say()
add("f(10) = 1, f(23) = 5, f(99) = 18, f(4) = 4. Apply f to 7 times the number in the recording, plus 40.", N(sum(map(int, str(7 * d + 40)))), ["speech", "code", "maths"], audio=w)
o = out("rowfill")
w, d = say([6, 3, 2])
add(lay("rowfill", 0) + "\nGoing from the top, which row of the output (top row = 1) is the first to contain the digit spoken in the clip?", N([i for i, r in enumerate(o, 1) if d in r][0]), ["arc", "speech", "flow"], audio=w)
p, sh = shapes(22)
assert clear_small(sh)
add("'red' -> 'der', 'green' -> 'eegnr', 'pink' -> 'iknp'. Apply the same rule to the colour of the smallest shape in this picture.", "".join(sorted(smallest(sh)["colour"])), ["vision", "code", "flow"], image=p)
p, lab = pic("garbage truck")
add("f('cat') = 3, f('house') = 5, f('a') = 1. Apply f to each word of this photo's class name and multiply the results.", N(math.prod(len(x) for x in lab.split())), ["vision", "code", "maths"], image=p)
w, d = say()
x = 12 + d
add("Solve x - n = 12, where n is the spoken digit. Then with f(10) = 5, f(20) = 10, f(7) = 3.5, what is f(x)?", N(x // 2) if x % 2 == 0 else [f"{x / 2:g}"], ["speech", "maths", "code"], audio=w)
o = out("shiftR")
add(lay("shiftR", 4) + "\n\nCount the non-zero cells in the output. A library book is due that many weeks after Monday, January 11, 2027. What's the due date?", D(date(2027, 1, 11) + timedelta(weeks=nz(o))), ["arc", "maths", "flow"])
w, d = say()
add("'cat' -> 'c', 'dog' -> 'd', 'eel' -> 'e'. Apply this to the number in the recording spelled out as an English word.", words(d)[0], ["speech", "code", "flow"], audio=w)
o = out("rec69")
p, sh = shapes(5)
fibs = [0, 1]
while len(fibs) < 20:
    fibs.append(fibs[-1] + fibs[-2])
add(lay("rec69", 4) + "\n\nf(1) = 1, f(2) = 1, f(3) = 2, f(4) = 3, f(5) = 5. Apply f to the number of non-zero cells in the output plus the number of shapes in the picture.", N(fibs[nz(o) + len(sh)]), ["arc", "vision", "code"], image=p)
add("f(1) = 0.5, f(2) = 1.0, f(10) = 5.0. Apply f to the number of weekdays (Monday to Friday) in three full weeks.", ["7.5", "7.50"], ["code", "maths", "flow"])
o = out("tile2")
w, d = say()
add(lay("tile2", 2) + "\nDoes the top row of the output start with the digit spoken in the recording?", YN(o[0][0] == d), ["arc", "speech", "flow"], audio=w)


if __name__ == "__main__":
    from collections import Counter
    ids = [c.id for c in CASES8]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert len(CASES8) >= 180, len(CASES8)
    for c in CASES8:
        assert c.expect and all(e is not None and str(e).strip() for e in c.expect), c.id
        assert all(isinstance(e, str) for e in c.expect), c.id
        assert len(set(c.mods)) >= 2, c.id
        for f in (c.image, c.audio):
            assert f is None or Path(f).exists(), (c.id, f)
    print(len(CASES8), "cases")
    print("skills per case:", sorted(Counter(len(set(c.mods)) for c in CASES8).items()))
    print("per skill:", sorted(Counter(m for c in CASES8 for m in set(c.mods)).items()))
    for k, v in sorted(Counter(tuple(sorted(set(c.mods))) for c in CASES8).items(), key=lambda kv: -kv[1]):
        print(f"  {v:3d}  {'+'.join(k)}")
