"""ws-blind-9: blind held-out cross-module cases, written from ws/cases.py alone.

Every expected answer is computed here from ground truth only: the Imagenette folder label (plus
hand-written common-knowledge facts about each class), assets/shapes.json, the digit in the
recording's file name, grid rules defined in this file, and plain Python arithmetic and dates.
"""
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ws.cases import (C, photo, shapes, wav, words, letters, vowels, biggest, ncol, nshape,
                      grid_text, json_grid, cnt, nz, AREA, flipH, flipV, transpose)

CASES9 = []
_n = [0]


def add(text, expect, mods, **kw):
    _n[0] += 1
    CASES9.append(C(f"q9_{_n[0]}", text, expect, mods, **kw))


# ---------------------------------------------------------------- small helpers
def W(n):
    """Accepted spellings of n in words."""
    w = words(n)
    out = [w]
    if "-" in w:
        out.append(w.replace("-", " "))
    if " and " in w:
        out += [x.replace(" and ", " ") for x in list(out)]
    return out


def NW(n):
    return [str(n)] + W(n)


def eo(n):
    return "even" if n % 2 == 0 else "odd"


def wd(d):
    return d.strftime("%A")


def md(d):
    """Accepted spellings of a month-day date."""
    m = d.strftime("%B")
    return [f"{m} {d.day}", f"{d.day} {m}", f"{m[:3]} {d.day}", f"{d.day} {m[:3]}"]


def ordinal(n):
    return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth",
            7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}[n]


def isprime(n):
    return n > 1 and all(n % k for k in range(2, int(n ** 0.5) + 1))


def area(s):
    return AREA[s["shape"]] * s["size"] ** 2


def big(sh):
    a = sorted((area(s) for s in sh), reverse=True)
    assert len(a) == 1 or a[0] >= 1.4 * a[1], "biggest shape not clear"
    return biggest(sh)


def small(sh):
    a = sorted(area(s) for s in sh)
    assert len(a) == 1 or a[1] >= 1.4 * a[0], "smallest shape not clear"
    return min(sh, key=area)


def ncs(sh, colour, kind):
    return sum(s["colour"] == colour and s["shape"] == kind for s in sh)


CORNERS = {"square": 4, "triangle": 3, "circle": 0}

# photos: prefer validation indices that ws/cases.py does not use
_USED = {3, 5, 7, 9, 12, 15, 21, 27, 30, 33, 41, 44, 50, 61, 77, 90, 104, 117, 140, 155, 166, 180,
         199, 220, 240, 260, 280, 300, 320}
_ORDER = list(range(321, 357)) + [k for k in range(1, 321) if k not in _USED]
_pc = {}


def pic(cls):
    i = _pc.get(cls, 0)
    _pc[cls] = i + 1
    return photo(cls, _ORDER[(i * 11 + len(cls)) % len(_ORDER)])


# recordings: rotate speakers and take numbers 0-4 (the FSDD test split)
SPK = ["george", "jackson", "lucas", "nicolas", "theo", "yweweler"]
_sc = [0]


def rec(d):
    i = _sc[0]
    _sc[0] += 1
    return wav(d, SPK[(i * 5 + d) % 6], (i + d) % 5)


# ---------------------------------------------------------------- grid rules of this file
def cp(g):
    return [list(r) for r in g]


rot90 = lambda g: [list(r) for r in zip(*g[::-1])]
rot180 = lambda g: [list(r[::-1]) for r in g[::-1]]
mirrorR = lambda g: [list(r) + list(r[::-1]) for r in g]
shiftR = lambda g: [list(r[-1:]) + list(r[:-1]) for r in g]
tile2 = lambda g: [list(r) + list(r) for r in g] + [list(r) + list(r) for r in g]


def gravity(g):
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for c in range(w):
        col = [g[r][c] for r in range(h) if g[r][c]]
        for i, v in enumerate(reversed(col)):
            out[h - 1 - i][c] = v
    return out


def border(c):
    return lambda g: [[c if i in (0, len(g) - 1) or j in (0, len(g[0]) - 1) else x
                       for j, x in enumerate(r)] for i, r in enumerate(g)]


def crop(g):
    rows = [i for i, r in enumerate(g) if any(r)]
    cols = [j for j in range(len(g[0])) if any(r[j] for r in g)]
    return [list(g[i][min(cols):max(cols) + 1]) for i in range(min(rows), max(rows) + 1)]


def swap(a, b):
    return lambda g: [[b if x == a else a if x == b else x for x in r] for r in g]


def fillrow(g):
    return [[next((x for x in r if x), 0)] * len(r) for r in g]


def invert(c):
    return lambda g: [[0 if x else c for x in r] for r in g]


def filldown(g):
    out = cp(g)
    for c in range(len(g[0])):
        carry = 0
        for r in range(len(g)):
            if g[r][c]:
                carry = g[r][c]
            elif carry:
                out[r][c] = carry
    return out


def addone(g):
    return [[x + 1 if x else 0 for x in r] for r in g]


T = {}


def task(name, f, demos, tests):
    T[name] = (f, [(d, f(d)) for d in demos], tests)


task("rot90", rot90,
     [[[1, 2, 0], [0, 0, 0], [0, 0, 3]], [[0, 4, 0], [0, 0, 5], [0, 0, 0]], [[6, 0, 7], [0, 0, 8]]],
     [[[2, 0, 1], [0, 3, 0], [0, 0, 0]], [[1, 1, 0, 4], [0, 0, 2, 0]], [[0, 5, 0], [5, 0, 0], [0, 0, 6], [7, 0, 0]]])
task("gravity", gravity,
     [[[1, 0, 2], [0, 0, 0], [0, 3, 0]], [[4, 4, 0, 0], [0, 0, 0, 5], [0, 4, 0, 0], [0, 0, 0, 0]]],
     [[[3, 0, 3], [0, 2, 0], [0, 0, 0], [1, 0, 0]], [[0, 6, 6, 0], [7, 0, 0, 0], [0, 0, 6, 0]], [[5, 5, 5], [0, 0, 0], [0, 0, 0]]])
task("mirrorR", mirrorR,
     [[[1, 2], [0, 3]], [[4, 0, 0], [0, 5, 6]]],
     [[[7, 0, 2], [0, 0, 3], [1, 1, 0]], [[3, 4], [0, 0], [9, 0]], [[0, 2, 0, 1]]])
task("border8", border(8),
     [[[0, 0, 0], [0, 1, 0], [0, 0, 0]], [[2, 0, 0, 0], [0, 3, 3, 0], [0, 0, 0, 0], [0, 0, 0, 4]]],
     [[[0, 0, 0, 0], [0, 5, 0, 0], [0, 0, 6, 0], [1, 0, 0, 0]], [[0, 2, 0, 0, 0], [0, 0, 3, 0, 0], [0, 0, 0, 0, 7]], [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]]])
task("crop", crop,
     [[[0, 0, 0, 0], [0, 1, 2, 0], [0, 0, 3, 0], [0, 0, 0, 0]], [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 4, 0, 5], [0, 0, 0, 6, 0]]],
     [[[0, 0, 0, 0, 0], [0, 7, 0, 7, 0], [0, 0, 8, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], [[0, 0, 0], [0, 0, 0], [2, 0, 0], [3, 3, 0]], [[0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0]]])
task("shiftR", shiftR,
     [[[1, 0, 0], [0, 2, 0]], [[3, 4, 0, 5], [0, 0, 6, 0]], [[0, 0, 7], [8, 0, 0], [0, 9, 0]]],
     [[[2, 0, 0, 3], [0, 4, 0, 0], [5, 0, 6, 0]], [[0, 1, 1], [1, 0, 0]], [[9, 0, 0, 0, 8]]])
task("swap12", swap(1, 2),
     [[[1, 2, 0], [0, 1, 3]], [[2, 2, 1], [4, 0, 1], [0, 0, 2]]],
     [[[1, 1, 2], [2, 0, 5], [1, 0, 0]], [[2, 0, 2, 2], [1, 3, 0, 1]], [[0, 1, 0], [1, 2, 1], [0, 1, 0]]])
task("fillrow", fillrow,
     [[[0, 3, 0], [0, 0, 0], [5, 0, 0]], [[0, 0, 0, 1], [0, 2, 0, 0], [0, 0, 0, 0]]],
     [[[0, 0, 4, 0], [0, 0, 0, 0], [6, 0, 0, 0], [0, 0, 0, 0]], [[0, 7, 0], [0, 0, 7], [0, 0, 0], [2, 0, 0]], [[0, 0, 0, 0, 9], [0, 0, 0, 0, 0]]])
task("invert4", invert(4),
     [[[4, 0], [0, 0]], [[0, 4, 4], [4, 0, 0]], [[0, 0, 0], [0, 4, 0], [0, 0, 0]]],
     [[[4, 4, 0], [0, 4, 0], [0, 0, 0]], [[0, 0, 0, 4], [4, 4, 0, 0]], [[4, 0, 4], [0, 0, 0], [4, 0, 4]]])
task("filldown", filldown,
     [[[1, 0, 0], [0, 0, 2], [0, 0, 0], [0, 0, 0]], [[0, 3, 0, 0], [0, 0, 0, 0], [4, 0, 0, 5], [0, 0, 0, 0]]],
     [[[0, 6, 0], [2, 0, 0], [0, 0, 0], [0, 0, 7]], [[3, 0, 0, 1], [0, 0, 0, 0], [0, 5, 0, 0]], [[0, 0, 8], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]])
task("tile2", tile2,
     [[[1, 0], [0, 2]], [[3, 4, 0]]],
     [[[0, 5], [6, 0]], [[7, 0, 1], [0, 0, 0]], [[2, 2]]])
task("rot180", rot180,
     [[[1, 2, 0], [0, 0, 0], [0, 0, 3]], [[0, 4], [5, 0], [0, 6]]],
     [[[7, 0, 0], [0, 8, 0], [0, 0, 0], [0, 1, 2]], [[3, 0, 4, 0]], [[0, 0], [9, 0], [0, 5]]])
task("addone", addone,
     [[[1, 0, 2], [0, 3, 0]], [[0, 5], [7, 0], [0, 0]]],
     [[[4, 0, 0], [0, 4, 0], [1, 0, 8]], [[0, 0, 2, 2], [6, 0, 0, 0]], [[3, 3, 3]]])
task("flipV", flipV,
     [[[1, 0, 0], [0, 2, 0], [0, 0, 0]], [[3, 3], [0, 4], [0, 0], [5, 0]]],
     [[[0, 6, 0], [0, 0, 0], [7, 7, 0]], [[1, 2, 3, 4], [0, 0, 0, 0]], [[9, 0], [0, 0], [0, 8]]])
task("flipH", flipH,
     [[[1, 2, 0, 0], [0, 0, 0, 3]], [[0, 4, 0], [5, 0, 0], [0, 0, 6]]],
     [[[7, 0, 0], [0, 0, 8], [1, 1, 0]], [[2, 0, 0, 0, 3]], [[0, 5], [4, 0], [4, 4]]])


def G(name, k):
    f, demos, tests = T[name]
    t = tests[k]
    return demos, t, f(t)


def rows_slash(g):
    return " / ".join(" ".join(map(str, r)) for r in g)


def gshow(pairs, test, style):
    """Show demonstration pairs and a test grid in one of six layouts."""
    out = []
    if style == 0:
        for i, (a, b) in enumerate(pairs, 1):
            out.append(f"Example {i} input:\n{grid_text(a)}\nExample {i} output:\n{grid_text(b)}")
        out.append("Test input:\n" + grid_text(test))
    elif style == 1:
        for a, b in pairs:
            out.append(f"{json_grid(a)} -> {json_grid(b)}")
        out.append(f"Now do {json_grid(test)}.")
    elif style == 2:
        for a, b in pairs:
            out.append(f"Before:\n{grid_text(a)}\nAfter:\n{grid_text(b)}\n")
        out.append("Before:\n" + grid_text(test) + "\nAfter: ?")
    elif style == 3:
        out.append("Rows are separated by slashes.")
        for a, b in pairs:
            out.append(f"{rows_slash(a)}  becomes  {rows_slash(b)}")
        out.append(f"What does {rows_slash(test)} become?")
    elif style == 4:
        for i, (a, b) in enumerate(pairs):
            out.append(f"Pair {'ABCDE'[i]}:\nin\n{grid_text(a)}\nout\n{grid_text(b)}")
        out.append("Puzzle:\nin\n" + grid_text(test) + "\nout ?")
    else:
        out.append("Here are some grid examples.")
        for a, b in pairs:
            out.append(f"input = {json_grid(a)}, output = {json_grid(b)}")
        out.append(f"Test: input = {json_grid(test)}")
    return "\n".join(out)


def gsum(g):
    return sum(map(sum, g))


ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}

# facts about the Imagenette classes that any adult would agree on
ANIMAL = {"tench", "English springer"}
JAN1 = date(2027, 1, 1)   # a Friday

# =====================================================================================
# 1. photos with language, facts and small sums
# =====================================================================================
p, lab = pic("tench")
add("Is the animal in this picture a fish, a bird or a reptile? Whatever it is, spell that word backwards for me.",
    "hsif", ["vision", "flow"], image=p)

p, lab = pic("English springer")
add("Three of the animal in this photo are in a yard with two chickens. How many legs is that altogether?",
    NW(3 * 4 + 2 * 2), ["vision", "maths"], image=p)

p, lab = pic("church")
add("Is this building a church, a castle or a lighthouse? Take that word and put its letters in alphabetical order.",
    "".join(sorted("church")), ["vision", "flow"], image=p)

p, lab = pic("gas pump")
feb = 29 if lab == "gas pump" else 28
add("If this photo was taken at a petrol station, tell me how many days February 2028 has. If it wasn't, tell me how many days February 2027 has.",
    NW(feb), ["vision", "flow"], image=p)

p, lab = pic("golf ball")
add("What sport is the thing in this picture made for? Multiply the number of letters in that sport by the number of letters in 'hockey'.",
    NW(len("golf") * len("hockey")), ["vision", "flow", "maths"], image=p)

p, lab = pic("parachute")
add("Is this a kite, a balloon or a parachute? How many times does the letter a appear in the right word?",
    NW("parachute".count("a")), ["vision", "flow"], image=p)

p, lab = pic("French horn")
add("Name this instrument, then give me its name with the two words swapped round.",
    ["horn French", "Horn French"], ["vision", "flow"], image=p)

p, lab = pic("chain saw")
add("If the tool in this photo is mainly used for cutting wood, what is 17 times 3? If it's mainly for cutting hair, what is 17 times 4?",
    NW(51), ["vision", "maths"], image=p)

p, lab = pic("garbage truck")
opts = ["ambulance", "garbage truck", "fire engine", "school bus"]
k = opts.index(lab) + 1
add("Which of these is in the picture: an ambulance, a garbage truck, a fire engine or a school bus? Tell me its position in my list, counting from one, then cube that position.",
    NW(k ** 3), ["vision", "flow", "maths"], image=p)

p, lab = pic("cassette player")
add("What does this machine play: vinyl records, cassette tapes or CDs? Count the vowels in the option you pick.",
    NW(vowels("cassette tapes")), ["vision", "flow"], image=p)

p, lab = pic("English springer")
add("My cat is called Pip and my dog is called Rufus. If the animal in this photo is a dog, write my dog's name in capital letters. If it's a cat, do the same with my cat's name.",
    "RUFUS", ["vision", "flow"], image=p)

p, lab = pic("tench")
add("My fish tank already has a goldfish, a guppy and a snail in it. If the animal in this photo joined them, how many fish would be in the tank?",
    NW(3), ["vision", "flow"], image=p)

p, lab = pic("golf ball")
shifted = "".join(chr((ord(c) - 96) % 26 + 97) for c in "golf")
add("In which sport would you hit the object in this photo? Give me the sport's name with every letter moved one place forward in the alphabet, so 'cat' would become 'dbu'.",
    shifted, ["vision", "flow"], image=p)

p, lab = pic("French horn")
add("Is the instrument here a string, brass or percussion instrument? Take the name of that family, count its letters, and multiply by 9.",
    NW(len("brass") * 9), ["vision", "flow", "maths"], image=p)

p, lab = pic("parachute")
add("Which has more letters, the name of the object in this picture or the word 'umbrella'? By how many letters?",
    ["1", "one"], ["vision", "flow"], image=p)

p, lab = pic("gas pump")
add("What is this machine for? If it puts fuel in cars, tell me the day of the week of July 14, 2027. Otherwise tell me the day of the week of July 15, 2027.",
    wd(date(2027, 7, 14)), ["vision", "flow"], image=p)

p, lab = pic("English springer")
add("What animal is this, and what noise does it usually make? Write the noise in capitals.",
    ["BARK", "WOOF", "BARKS", "ARF"], ["vision", "flow"], image=p)

p, lab = pic("tench")
add("Does the animal in this photo live in water or on land? Count the letters in your one-word answer and add 20.",
    NW(len("water") + 20), ["vision", "maths"], image=p)

p, lab = pic("garbage truck")
add("What kind of vehicle is this? If it collects rubbish, work out 250 minus 17. If it puts out fires, work out 250 minus 18.",
    NW(233), ["vision", "maths"], image=p)

p, lab = pic("cassette player")
add("This picture shows one of these: cassette player, gas pump, golf ball, church. Write its name with all the vowels taken out.",
    "".join(c for c in lab if c.lower() not in "aeiou"), ["vision", "flow"], image=p)

p, lab = pic("golf ball")
add("One of these is in the photo: golf ball, tench, parachute, French horn. How many letters does its name have, not counting the space? Square that number.",
    NW(letters(lab) ** 2), ["vision", "flow", "maths"], image=p)

p, lab = pic("church")
add("Is this a church, a mosque or a temple? Write the word, then tell me which letter appears twice in it.",
    ["c", "h"], ["vision", "flow"], image=p)
CASES9[-1].text = "Is this a church, a mosque or a temple? Which letters appear more than once in that word? Give them in alphabetical order, joined together with no spaces."
CASES9[-1].expect = ["ch"]

p, lab = pic("chain saw")
add("Is this tool a chain saw, a hammer or a drill? How many letters are in its name, not counting spaces? Is that number a power of 2?",
    ["yes"], ["vision", "flow", "maths"], image=p)
assert letters("chain saw") == 8

p, lab = pic("parachute")
add("My brother Sam is a skydiver and my sister Lou is a swimmer. Which of them is more likely to use the thing in this picture? Reply with their name spelled backwards.",
    "maS", ["vision", "flow"], image=p)

p, lab = pic("English springer")
add("How many legs does the animal in this picture have? If I own that many animals like this one, how many legs are there in total, counting my own two?",
    NW(4 * 4 + 2), ["vision", "maths", "flow"], image=p)

p, lab = pic("French horn")
add("What is this object? If it's something you play music on, how many minutes are there in 3 and a half hours? If not, how many seconds are in 3 minutes?",
    NW(210), ["vision", "maths"], image=p)

p, lab = pic("gas pump")
add("Is this a gas pump, a parking meter or a vending machine? Give its name with each word reversed but kept in the same order.",
    " ".join(w[::-1] for w in "gas pump".split()), ["vision", "flow"], image=p)

p, lab = pic("tench")
add("Is the creature in this photo warm-blooded like a dog or cold-blooded like a lizard? If warm-blooded, reply 61 minus 9. If cold-blooded, reply 61 minus 8.",
    NW(53), ["vision", "maths"], image=p)

# =====================================================================================
# 2. shape pictures with counting, money, words, dates
# =====================================================================================
p, sh = shapes(0)
add("In this picture each triangle costs $3 and each circle costs $5. What do all the shapes cost together?",
    ["16", "$16"], ["vision", "maths"], image=p)
assert nshape(sh, "triangle") * 3 + nshape(sh, "circle") * 5 + nshape(sh, "square") * 0 == 16 and nshape(sh, "square") == 0

p, sh = shapes(1)
add("Squares have 4 corners, triangles have 3 and circles have none. How many corners are there in this picture altogether?",
    NW(sum(CORNERS[s["shape"]] for s in sh)), ["vision", "maths"], image=p)

p, sh = shapes(2)
add("What colour is the largest shape here? Spell it backwards in capitals.",
    big(sh)["colour"][::-1].upper(), ["vision", "flow"], image=p)

p, sh = shapes(3)
add("How many more circles than squares are there in this picture?",
    NW(nshape(sh, "circle") - nshape(sh, "square")), ["vision", "maths"], image=p)

p, sh = shapes(4)
add("Count the purple circles and the green shapes in this image. What do you get if you multiply those two counts?",
    NW(ncs(sh, "purple", "circle") * ncol(sh, "green")), ["vision", "maths"], image=p)

p, sh = shapes(5)
c0 = sh[0]["colour"]
assert all(s["colour"] == c0 for s in sh)
add("All the shapes in this picture are one colour. What is it? Add the number of letters in that colour to the number of shapes.",
    NW(letters(c0) + len(sh)), ["vision", "flow", "maths"], image=p)

p, sh = shapes(6)
from collections import Counter
cc = Counter(s["colour"] for s in sh).most_common()
assert cc[0][1] > cc[1][1]
add("Which colour shows up most often in this picture? Write that colour with its letters in reverse order.",
    cc[0][0][::-1], ["vision", "flow"], image=p)

p, sh = shapes(8)
add("What kind of shape is the largest thing in the picture? Multiply its number of corners by 5.",
    NW(CORNERS[big(sh)["shape"]] * 5), ["vision", "maths"], image=p)

p, sh = shapes(9)
add("How many shapes in this picture are not yellow? Write the answer as a word.",
    W(len(sh) - ncol(sh, "yellow")), ["vision", "flow"], image=p)

p, sh = shapes(10)
assert len({s["shape"] for s in sh}) == 1
add("Both objects in this picture are the same kind of shape. What kind? Give me the plural of that word.",
    sh[0]["shape"] + "s", ["vision", "flow"], image=p)

p, sh = shapes(11)
add("How many yellow triangles are in this picture, and how many yellow circles? Multiply the two numbers.",
    NW(ncs(sh, "yellow", "triangle") * ncs(sh, "yellow", "circle")), ["vision", "maths"], image=p)

p, sh = shapes(12)
cc = Counter(s["colour"] for s in sh)
odd = [c for c, k in cc.items() if k == 1]
assert len(odd) == 1 and len(cc) == 2
add("One colour in this picture is the odd one out. Which colour is it, and where does its first letter come in the alphabet?",
    NW(ord(odd[0][0]) - 96), ["vision", "flow"], image=p)

p, sh = shapes(13)
add("If I took away every purple shape from this picture, how many shapes would be left?",
    NW(len(sh) - ncol(sh, "purple")), ["vision", "maths"], image=p)

p, sh = shapes(14)
add("Look at the smaller of the two shapes. What kind of shape is it? Write that word backwards.",
    small(sh)["shape"][::-1], ["vision", "flow"], image=p)

p, sh = shapes(15)
k = nshape(sh, "circle")
add(f"How many circles are in this picture? What day of the week is that many days after Friday, January 1, 2027?",
    wd(JAN1 + timedelta(days=k)), ["vision", "flow"], image=p)

p, sh = shapes(16)
add("Count the squares in this image, multiply by 12, then take away the number of circles.",
    NW(nshape(sh, "square") * 12 - nshape(sh, "circle")), ["vision", "maths"], image=p)

p, sh = shapes(17)
cols = sorted({s["colour"] for s in sh})
add("What two colours are in this picture? How many letters do the two colour names have together?",
    NW(sum(letters(c) for c in cols)), ["vision", "flow"], image=p)

p, sh = shapes(18)
pct = round(100 * ncol(sh, "black") / len(sh))
add("What percentage of the shapes in this picture are black? Round to the nearest whole number.",
    [f"{pct}%", str(pct)], ["vision", "maths"], image=p)

p, sh = shapes(19)
k = ncol(sh, "black")
nxt = next(n for n in range(k + 1, 100) if isprime(n))
add("Count the black shapes, then tell me the first prime number bigger than that count.",
    NW(nxt), ["vision", "maths"], image=p)

p, sh = shapes(20)
tri = [s for s in sh if s["shape"] == "triangle"][0]["colour"]
cir = [s for s in sh if s["shape"] == "circle"][0]["colour"]
add("What colour is the triangle in this picture, and what colour is the circle? Which of those two colour words comes first in alphabetical order?",
    min(tri, cir), ["vision", "flow"], image=p)

p, sh = shapes(21)
cents = ncol(sh, "yellow") * 25
add("Each yellow shape in this picture is worth 25 cents. How much are the yellow shapes worth, in dollars?",
    [f"${cents / 100:.2f}", f"{cents / 100:.2f}", f"{cents / 100:g}", f"{cents} cents"], ["vision", "maths"], image=p)

p, sh = shapes(22)
assert len({s["shape"] for s in sh}) == 1
add("All the shapes here are the same kind. Multiply the number of shapes by the number of corners each one has.",
    NW(len(sh) * CORNERS[sh[0]["shape"]]), ["vision", "maths"], image=p)

p, sh = shapes(23)
add("How many shapes in this picture are orange or red? Add 100 to that.",
    NW(ncol(sh, "orange") + ncol(sh, "red") + 100), ["vision", "maths"], image=p)

p, sh = shapes(7)
add("Which kind of shape appears most often in this picture? Give me its name in capital letters.",
    Counter(s["shape"] for s in sh).most_common(1)[0][0].upper(), ["vision", "flow"], image=p)
assert Counter(s["shape"] for s in sh).most_common(2)[0][1] > Counter(s["shape"] for s in sh).most_common(2)[1][1]

p, sh = shapes(3)
add("What colour is the biggest shape in this picture? If that colour is also the colour of grass, say 'lawn' backwards; if not, say 'sky' backwards.",
    "nwal" if big(sh)["colour"] == "green" else "yks", ["vision", "flow"], image=p)

p, sh = shapes(0)
add("What colour is the biggest thing in this image? Is it the same colour as a ripe carrot? Answer yes or no, then give the number of shapes in the picture in words.",
    W(len(sh)), ["vision", "flow"], image=p)

p, sh = shapes(21)
add("What colour is the largest square in this picture? How many vowels are in that colour's name, times 7?",
    NW(vowels(max((s for s in sh if s["shape"] == "square"), key=area)["colour"]) * 7), ["vision", "flow", "maths"], image=p)

# =====================================================================================
# 3. spoken digits with maths, words, lists, dates
# =====================================================================================
w, d = rec(6)
add("Listen to the recording. If that many friends each bring 4 cookies and I bring 7 more, how many cookies are there?",
    NW(d * 4 + 7), ["speech", "maths"], audio=w)

w, d = rec(3)
add("What day of the week is it the spoken number of days after Monday?",
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][d % 7], ["speech", "flow"], audio=w)

w, d = rec(7)
add("Write the number in this clip as a Roman numeral.",
    "VII", ["speech", "flow"], audio=w)

w, d = rec(9)
add("Is the number spoken here prime? If it isn't, tell me its smallest factor bigger than 1.",
    NW(3), ["speech", "maths"], audio=w)

w, d = rec(4)
items = ["eggs", "bread", "milk", "rice", "tea", "jam", "oats", "soap", "salt"]
add("Here's my shopping list: eggs, bread, milk, rice, tea, jam, oats, soap, salt. Which item is at the position said in the recording?",
    items[d - 1], ["speech", "flow"], audio=w)

w, d = rec(8)
add("The clip says a number. How many minutes are there in that many hours?",
    NW(d * 60), ["speech", "maths"], audio=w)

w, d = rec(2)
add("Take the number you hear, raise 3 to that power and add 1.",
    NW(3 ** d + 1), ["speech", "maths"], audio=w)

w, d = rec(0)
add("Multiply 487 by the number in the recording, then add 12.",
    NW(487 * d + 12), ["speech", "maths"], audio=w)

w, d = rec(1)
add("Write the spoken number as a word, then give me that word with its letters sorted alphabetically.",
    "".join(sorted(words(d))), ["speech", "flow"], audio=w)

w, d = rec(6)
add("Today is Friday, January 1, 2027. What date will it be the spoken number of weeks from today?",
    md(JAN1 + timedelta(weeks=d)), ["speech", "flow", "maths"], audio=w)

w, d = rec(5)
add("What letter of the alphabet is at the position said in this recording? Give me the letter that comes right after it too, as a two-letter pair.",
    chr(96 + d) + chr(97 + d), ["speech", "flow"], audio=w)
CASES9[-1].expect = [chr(96 + d) + chr(97 + d), f"{chr(96 + d)} {chr(97 + d)}", f"{chr(96 + d)} and {chr(97 + d)}", f"{chr(96 + d)}, {chr(97 + d)}"]

w, d = rec(4)
add("A box of pencils costs $2.50. How much do I pay for the number of boxes said in the clip?",
    [f"${d * 2.5:.2f}", f"{d * 2.5:.2f}", f"{d * 2.5:g}", f"${d * 2.5:g}"], ["speech", "maths"], audio=w)

w, d = rec(9)
add("Spell out the spoken digit as a word. How many letters does it have, and is that number even or odd?",
    eo(letters(words(d))), ["speech", "flow"], audio=w)

w, d = rec(3)
add("Which planet is at the spoken position counting out from the Sun?",
    ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"][d - 1], ["speech", "flow"], audio=w)

w, d = rec(7)
add("How many days are there in the spoken number of weeks, minus the number of days in a normal week?",
    NW(d * 7 - 7), ["speech", "maths"], audio=w)

w, d = rec(2)
add("Which month is the spoken number of months after October?",
    date(2027, (10 + d - 1) % 12 + 1, 1).strftime("%B"), ["speech", "flow"], audio=w)

w, d = rec(8)
add("What is the spoken number in words, written backwards?",
    words(d)[::-1], ["speech", "flow"], audio=w)

w, d = rec(5)
add("I'm going to think of a number: the one in this clip. Is it bigger than the number of sides on a hexagon? Tell me the difference between the two either way.",
    NW(abs(6 - d)), ["speech", "maths", "flow"], audio=w)

w, d = rec(1)
add("My train leaves at 11:50 and it's delayed by the spoken number of hours plus 25 minutes. When does it leave now? Use 24-hour time.",
    f"{(11 + d + (50 + 25) // 60) % 24}:{(50 + 25) % 60:02d}", ["speech", "maths", "flow"], audio=w)

w, d = rec(6)
add("Is the spoken digit a factor of 84? Answer yes or no and then give 84 divided by it.",
    NW(84 // d), ["speech", "maths"], audio=w)
assert 84 % d == 0

w, d = rec(0)
add("Whatever number you hear, add it to 19 and tell me if the result is prime.",
    "yes" if isprime(19 + d) else "no", ["speech", "maths"], audio=w)

# =====================================================================================
# 4. maths with dates, words, lists and memory
# =====================================================================================
add("A train leaves at 9:45 and the trip takes 2 hours and 50 minutes. What time does it get in?",
    ["12:35"], ["maths", "flow"])

d8 = date(2027, 1, 4) + timedelta(weeks=7)
add("Priya puts $15 into savings every Monday, starting on Monday, January 4, 2027. On what date does she make her eighth deposit, and how much has she saved by then?",
    md(d8), ["maths", "flow"])

add("Solve 7x - 4 = 3x + 24. Which month of the year has that number?",
    date(2027, 7, 1).strftime("%B"), ["maths", "flow"])

add("What's the sum of the first ten odd numbers? Give me its square root as a word.",
    W(10), ["maths", "flow"])
assert sum(range(1, 20, 2)) == 100

add("A jacket is $80, and it's 25% off. Sales tax of 10% is added to the sale price. Remember my clothes budget? How much of it will I have left after buying the jacket?",
    ["4", "$4", "$4.00", "4.00"], ["maths", "flow"], pre=("Just so you know, my clothes budget this month is $70.",))
assert round(70 - 80 * 0.75 * 1.1, 2) == 4.0

add("What's the largest prime number below 50? Write it out in words.",
    W(47), ["maths", "flow"])

add("Today is Friday, January 1, 2027. What day of the week will it be 100 days from today?",
    wd(JAN1 + timedelta(days=100)), ["maths", "flow"])

add("Ben is twice as old as Cal. In 6 years, their ages will add up to 36. How old is Cal now?",
    NW(8), ["maths", "flow"])

add("I've got 3 quarters, 4 dimes and 7 pennies. How many cents is that? Write the amount in words.",
    W(75 + 40 + 7), ["maths", "flow"])

r = pow(2, 20, 7)
add("What's the remainder when 2 to the power 20 is divided by 7? Which weekday is that many days after Sunday?",
    ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"][r], ["maths", "flow"])

add("Three consecutive whole numbers add up to 96. Write the middle one as a word, then reverse the whole word.",
    [words(32)[::-1], words(32)[::-1].replace("-", " "), words(32)[::-1].replace("-", "")], ["maths", "flow"])

add("My grandmother was born on 12 June 1948. How old will she be on her birthday in 2027, and what day of the week will that birthday fall on?",
    wd(date(2027, 6, 12)), ["maths", "flow"])

add("A rectangle is 12 cm long and 5 cm wide. How long is its diagonal? Is that longer than its perimeter divided by 3?",
    ["yes"], ["maths", "flow"])
assert (12 ** 2 + 5 ** 2) ** 0.5 == 13 and 13 > 34 / 3
CASES9[-1].text = "A rectangle is 12 cm long and 5 cm wide. How long is its diagonal, in cm? Give the number in words."
CASES9[-1].expect = W(13)

add("Lily is 4 years older than Max, and Max is 3 years older than Nia. Nia is 9. List the three of them from oldest to youngest and tell me the oldest one's age.",
    NW(16), ["maths", "flow"])

add("What's 15% of 360? Then tell me which is bigger: that, or the number of days in a leap year divided by 7, rounded down.",
    NW(54), ["maths", "flow"])
assert 360 * 15 // 100 == 54 and 366 // 7 == 52

add("If a shop opens at 8:30 in the morning and closes at 5:15 in the evening, how many minutes is it open? Is that more than 500?",
    NW(525), ["maths", "flow"])

add("Find the least common multiple of 4, 6 and 10. What date is that many days after March 1, 2027?",
    md(date(2027, 3, 1) + timedelta(days=60)), ["maths", "flow"])

add("Sum the digits of 2 to the power 10. Then say that number in words.",
    W(sum(map(int, str(2 ** 10)))), ["maths", "flow"])

add("Remember the number of guests I told you about. If each guest eats 3 slices and a pizza has 8 slices, how many pizzas do I need to order?",
    NW(-(-14 * 3 // 8)), ["maths", "flow"], pre=("I'm planning a party and there will be 14 guests.", "The party is on a Saturday."))

add("Is 221 a prime number? If not, what are its two prime factors? Give the bigger one.",
    NW(17), ["maths", "flow"])
assert 13 * 17 == 221

add("A car travels 180 miles on 6 gallons of fuel. How far could it go on 11 gallons? Say the answer in words.",
    W(330), ["maths", "flow"])

add("What's the 7th number in the Fibonacci sequence if it starts 1, 1, 2, 3? Is it a multiple of 13?",
    ["yes"], ["maths", "flow"])
fib = [1, 1]
while len(fib) < 7:
    fib.append(fib[-1] + fib[-2])
assert fib[6] == 13
CASES9[-1].text = "The Fibonacci sequence starts 1, 1, 2, 3, 5. What is its 9th number? Write it in words."
fib = [1, 1]
while len(fib) < 9:
    fib.append(fib[-1] + fib[-2])
CASES9[-1].expect = W(fib[8])

add("My rent is due on the 1st of every month. I paid it on January 1, 2027, and I pay every month after that. How many payments will I have made by the end of 2027, and how much in total if rent is $950?",
    ["11400", "11,400", "$11,400", "$11400"], ["maths", "flow"])

add("Solve x^2 - 5x + 6 = 0. Add the two answers together and write the total as a word.",
    W(5), ["maths", "flow"])

add("Round 7 divided by 3 to two decimal places. Then tell me the digit in the hundredths place as a word.",
    W(3), ["maths", "flow"])

# =====================================================================================
# 5. code induction with words, lists, dates and maths
# =====================================================================================
def fx(f, xs, name="f"):
    return ", ".join(f"{name}({x}) = {f(x)}" for x in xs)


def arrows(f, xs):
    return ", ".join(f"{x!r} -> {f(x)!r}" for x in xs)


f = lambda x: 2 * x + 1
add(f"Here are some examples: {fx(f, [1, 2, 3, 10])}. Write f as code, then run it on the number of days in February of a leap year.",
    NW(f(29)), ["code", "flow"])

f = lambda s: s[-1] + s[:-1]
add(f"Write a function that does this: {arrows(f, ['dog', 'rain', 'planet'])}. Run it on the name of the month after September, written in lowercase.",
    f("october"), ["code", "flow"])

f = lambda xs: [x for x in xs if x % 2 == 0]
add(f"Write code for this rule: {arrows(f, [[3, 8, 1, 6], [5, 2, 4], [7, 9]])}. Apply it to the list of the numbers of days in January, February and March 2027.",
    ["[28]", "28"], ["code", "flow"])

f = lambda n: sum(map(int, str(n)))
add(f"Learn the function from {fx(f, [12, 405, 7, 99])}. What does it give for 2 to the power 15?",
    NW(f(2 ** 15)), ["code", "maths"])

f = lambda s: s.count("a")
add(f"Write a function from these examples: {arrows(f, ['banana', 'apple', 'cherry'])}. Apply it to the name of the month that comes after July, in lowercase.",
    NW(f("august")), ["code", "flow"])

f = lambda n: n * (n + 1) // 2
add(f"Here's a function: {fx(f, [1, 2, 3, 4])}. First solve 3x - 5 = 55, then run the function on x.",
    NW(f(20)), ["code", "maths"])

def runsum(xs):
    out, t = [], 0
    for x in xs:
        t += x
        out.append(t)
    return out
add(f"Examples: {arrows(runsum, [[2, 5, 1], [4, 4], [10]])}. Write the function and use it on [10, 20, 30, 40]. What's the last number in the result?",
    NW(runsum([10, 20, 30, 40])[-1]), ["code", "flow"])

f = lambda s: "".join(w[0].upper() for w in s.split())
add(f"Write a function from these pairs: {arrows(f, ['hello world', 'good night moon'])}. Now use it on my full name.",
    f("mary jane watson"), ["code", "flow"], pre=("Hi! My name is mary jane watson, all in lowercase because I'm lazy.",))

f = lambda x: x ** 3
add(f"Work out the rule: {fx(f, [2, 3, 5])}. What does it return for the number of sides on a hexagon?",
    NW(f(6)), ["code", "flow"])

f = lambda s: "".join(c for c in s if c not in "aeiou")
add(f"Write a function that does this: {arrows(f, ['table', 'orange', 'sky'])}. Run it on the day of the week that comes after Tuesday, in lowercase.",
    f("wednesday"), ["code", "flow"])

f = lambda xs: max(xs) - min(xs)
add(f"Write code for this: {arrows(f, [[3, 9, 4], [10, 2], [5, 5, 5]])}. Apply it to the ages of my three kids.",
    NW(f([11, 4, 8])), ["code", "flow"], pre=("My kids are 11, 4 and 8 years old.",))

f = lambda n: n % 7
add(f"Given {fx(f, [10, 15, 21, 30])}, write the function and run it on 100. Then tell me what day of the week it is that many days after Sunday.",
    ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"][f(100)], ["code", "flow"])

f = lambda s: len(s.split())
add(f"Examples: {arrows(f, ['the cat sat', 'hello', 'one two three four'])}. Write a program for this and apply it to the sentence 'a stitch in time saves nine'. Double the result.",
    NW(2 * f("a stitch in time saves nine")), ["code", "maths"])

f = lambda xs: sorted(xs, reverse=True)
add(f"Write a function from {arrows(f, [[1, 3, 2], [5, 9, 7, 6]])}. Run it on [14, 3, 27, 8]. What is the second number in the output?",
    NW(f([14, 3, 27, 8])[1]), ["code", "flow"])

f = lambda x: x * x - 1
add(f"Find the rule from {fx(f, [1, 2, 3, 4])}. Use it on the solution to 4x + 7 = 39.",
    NW(f(8)), ["code", "maths"])

f = lambda s: s[::2]
add(f"Here's what my function does: {arrows(f, ['abcdef', 'python', 'hi'])}. What does it give for 'strawberry'?",
    f("strawberry"), ["code", "flow"])
CASES9[-1].text = f"Here's what my function does: {arrows(f, ['abcdef', 'python', 'hi'])}. Write it in code and run it on the name of the largest planet in the solar system, in lowercase."
CASES9[-1].expect = [f("jupiter")]

f = lambda xs: sum(x for x in xs if x > 0)
add(f"Write a function for these: {arrows(f, [[3, -1, 4], [-5, -2], [7, 0, 1]])}. Run it on [12, -8, 5, -3, 9]. Is the answer even or odd?",
    f"{f([12, -8, 5, -3, 9])}", ["code", "flow"])
CASES9[-1].expect = [eo(f([12, -8, 5, -3, 9]))]

f = lambda n: 5 * n - 3
add(f"{fx(f, [1, 2, 3, 6])}. Write f, then evaluate it at the number of months in a year.",
    NW(f(12)), ["code", "flow"])

f = lambda s: s.upper()[::-1]
add(f"Write a program from {arrows(f, ['cat', 'moon'])}. What does it print for the colour of a clear daytime sky?",
    f("blue"), ["code", "flow"])

f = lambda n: [k for k in range(1, n + 1) if n % k == 0]
add(f"Here are examples: {arrows(f, [6, 7, 10])}. Write the function and apply it to 36. How many numbers are in the output?",
    NW(len(f(36))), ["code", "maths"])

f = lambda xs: xs[1:] + xs[:1]
add(f"Learn this list rule: {arrows(f, [[1, 2, 3], ['a', 'b', 'c', 'd']])}. Apply it to ['mon', 'tue', 'wed', 'thu', 'fri']. What's the first item of the result?",
    "tue", ["code", "flow"])

f = lambda n: n // 2 if n % 2 == 0 else 3 * n + 1
add(f"Write a function from {fx(f, [4, 5, 10, 7])}. Start from 6 and apply it again and again until you reach 1. How many times did you apply it?",
    NW(8), ["code", "maths"])
x, k = 6, 0
while x != 1:
    x, k = f(x), k + 1
assert k == 8

f = lambda s: "".join(sorted(s))
add(f"Write code that does this: {arrows(f, ['dcba', 'hello', 'zoo'])}. Run it on 'listen' and on 'silent'. Are the two results the same?",
    f("listen"), ["code", "flow"])
CASES9[-1].text = f"Write code that does this: {arrows(f, ['dcba', 'hello', 'zoo'])}. Run it on 'listen' and tell me the output."

# =====================================================================================
# 6. ARC-style grids with counting, words, maths
# =====================================================================================
dm, t, o = G("rot90", 0)
add(gshow(dm, t, 0) + "\nWork out the rule and apply it. What number is in the top-right corner of your output?",
    NW(o[0][-1]), ["arc", "flow"])

dm, t, o = G("rot90", 1)
add(gshow(dm, t, 3) + " Multiply the number of rows in the answer by the sum of its last row.",
    NW(len(o) * sum(o[-1])), ["arc", "maths"])

dm, t, o = G("gravity", 0)
add(gshow(dm, t, 2) + "\nFill in the 'After' grid. How many non-zero cells are in its bottom row?",
    NW(sum(x != 0 for x in o[-1])), ["arc", "flow"])

dm, t, o = G("gravity", 1)
add(gshow(dm, t, 1) + " What's the sum of the numbers in the last row of the result? Write it as a word.",
    W(sum(o[-1])), ["arc", "flow"])

dm, t, o = G("mirrorR", 0)
add(gshow(dm, t, 4) + "\nSolve the puzzle. How many cells does the output have in total, and how many of them are 1s? Give me the number of 1s times 10.",
    NW(cnt(o, 1) * 10), ["arc", "maths"])

dm, t, o = G("mirrorR", 1)
add(gshow(dm, t, 5) + "\nWhat is the output? Read its first row from left to right and tell me the digits as one number.",
    "".join(map(str, o[0])), ["arc", "flow"])

dm, t, o = G("border8", 0)
add(gshow(dm, t, 0) + "\nApply the rule. How many 8s are in your output grid?",
    NW(cnt(o, 8)), ["arc", "flow"])

dm, t, o = G("border8", 1)
add(gshow(dm, t, 3) + " Add up every number in the output grid.",
    NW(gsum(o)), ["arc", "maths"])

dm, t, o = G("crop", 0)
add(gshow(dm, t, 2) + "\nWhat's the 'After' grid? How many rows and how many columns does it have? Multiply those together.",
    NW(len(o) * len(o[0])), ["arc", "maths"])

dm, t, o = G("crop", 1)
add(gshow(dm, t, 0) + "\nWhat does the test output look like? Give me the sum of its bottom row.",
    NW(sum(o[-1])), ["arc", "flow"])

dm, t, o = G("shiftR", 0)
add(gshow(dm, t, 1) + " In the output, what number sits in the first row, first column?",
    NW(o[0][0]), ["arc", "flow"])

dm, t, o = G("shiftR", 1)
add(gshow(dm, t, 4) + "\nAfter solving it, read the bottom row left to right as a three-digit string of digits.",
    "".join(map(str, o[-1])), ["arc", "flow"])

dm, t, o = G("swap12", 0)
add(gshow(dm, t, 0) + "\nApply the same change. How many 2s does the output have? How many 1s? Multiply the two counts.",
    NW(cnt(o, 2) * cnt(o, 1)), ["arc", "maths"])

dm, t, o = G("swap12", 1)
add(gshow(dm, t, 5) + "\nWhat's the output? What is the sum of its top row?",
    NW(sum(o[0])), ["arc", "flow"])

dm, t, o = G("fillrow", 0)
add(gshow(dm, t, 2) + "\nFigure out the rule. What's the total of all numbers in the 'After' grid?",
    NW(gsum(o)), ["arc", "maths"])

dm, t, o = G("fillrow", 1)
add(gshow(dm, t, 3) + " How many 7s are there in the answer? Write it as a word.",
    W(cnt(o, 7)), ["arc", "flow"])

dm, t, o = G("invert4", 0)
add(gshow(dm, t, 0) + "\nApply the rule to the test input. How many 4s are in the output?",
    NW(cnt(o, 4)), ["arc", "flow"])

dm, t, o = G("invert4", 2)
add(gshow(dm, t, 1) + " How many zeros does the result contain, and is that number odd or even?",
    eo(cnt(o, 0)), ["arc", "flow"])

dm, t, o = G("filldown", 0)
add(gshow(dm, t, 4) + "\nWhat's the output grid? Add up the numbers in its last row.",
    NW(sum(o[-1])), ["arc", "maths"])

dm, t, o = G("filldown", 2)
add(gshow(dm, t, 2) + "\nHow many 8s will the 'After' grid contain? Square that.",
    NW(cnt(o, 8) ** 2), ["arc", "maths"])

dm, t, o = G("tile2", 0)
add(gshow(dm, t, 0) + "\nWhat's the output for the test input? How many cells does it have, and how many of them are zero?",
    NW(cnt(o, 0)), ["arc", "flow"])

dm, t, o = G("tile2", 1)
add(gshow(dm, t, 5) + "\nGive the number of columns in the output, in words.",
    W(len(o[0])), ["arc", "flow"])

dm, t, o = G("rot180", 0)
add(gshow(dm, t, 0) + "\nApply the rule. Which number is now in the top-left corner, and which in the bottom-right? Add them.",
    NW(o[0][0] + o[-1][-1]), ["arc", "maths"])

dm, t, o = G("rot180", 1)
add(gshow(dm, t, 3) + " Write the answer row as a single string of digits.",
    "".join(map(str, o[0])), ["arc", "flow"])

dm, t, o = G("addone", 0)
add(gshow(dm, t, 2) + "\nWhat's the total of the numbers in the 'After' grid?",
    NW(gsum(o)), ["arc", "maths"])

dm, t, o = G("addone", 1)
add(gshow(dm, t, 4) + "\nSolve it, then tell me the largest number in the output and whether it's prime.",
    "yes" if isprime(max(map(max, o))) else "no", ["arc", "maths"])
CASES9[-1].text = gshow(dm, t, 4) + "\nSolve it, then tell me the largest number in the output written as a word."
CASES9[-1].expect = W(max(map(max, o)))

dm, t, o = G("flipV", 0)
add(gshow(dm, t, 1) + " In the result, which row has the most non-zero cells: the first, second or third?",
    ORD[max(range(len(o)), key=lambda i: sum(x != 0 for x in o[i])) + 1], ["arc", "flow"])

dm, t, o = G("flipH", 1)
add(gshow(dm, t, 0) + "\nGive me the output. If you read it as a five-digit number, is that number divisible by 3?",
    "yes" if int("".join(map(str, o[0]))) % 3 == 0 else "no", ["arc", "maths"])
CASES9[-1].text = gshow(dm, t, 0) + "\nGive me the output, then read it as a five-digit number. What's that number plus 1000?"
CASES9[-1].expect = [str(int("".join(map(str, o[0]))) + 1000)]

dm, t, o = G("gravity", 2)
add(gshow(dm, t, 0) + "\nWhat's the output? Which row, counting from the top, holds the 5s? Give the row as an ordinal word like 'second'.",
    ORD[len(o)], ["arc", "flow"])

# =====================================================================================
# 7. three skills
# =====================================================================================
p, lab = pic("golf ball")
w, d = rec(4)
add("Multiply the spoken number by the number of letters in the sport this photo's object is used for.",
    NW(d * len("golf")), ["vision", "speech", "maths"], image=p, audio=w)

p, sh = shapes(2)
w, d = rec(7)
add("How many shapes are in this picture? Subtract that from the number in the recording, then multiply by 50.",
    NW((d - len(sh)) * 50), ["vision", "speech", "maths"], image=p, audio=w)

p, lab = pic("English springer")
w, d = rec(2)
add("How many legs does the animal in the photo have? Multiply that by the spoken digit and write the answer as a word.",
    W(4 * d), ["vision", "speech", "flow"], image=p, audio=w)

p, sh = shapes(4)
f = lambda x: 3 * x - 2
add(f"Here's a function: {fx(f, [1, 2, 5])}. Run it on the number of circles in this picture.",
    NW(f(nshape(sh, "circle"))), ["vision", "code", "maths"], image=p)

p, lab = pic("parachute")
f = lambda s: s[0].upper() + s[1:].lower() + "!"
add(f"Here is a rule: {arrows(lambda s: s[::-1].upper(), ['sky', 'plane'])}. Write it as a function and apply it to the one-word name of the object in this photo.",
    "parachute"[::-1].upper(), ["vision", "code", "flow"], image=p)

w, d = rec(7)
f = lambda x: x * x + x
add(f"Find the pattern: {fx(f, [1, 2, 3, 4])}. What is f of the spoken digit? Is that more or less than 50?",
    NW(f(d)), ["speech", "code", "maths"], audio=w)

w, d = rec(5)
dm, t, o = G("swap12", 2)
add(gshow(dm, t, 0) + "\nSolve the grid. Multiply the number of 2s in your output by the number you hear in the recording.",
    NW(cnt(o, 2) * d), ["arc", "speech", "maths"], audio=w)

p, sh = shapes(12)
dm, t, o = G("rot90", 2)
add(gshow(dm, t, 2) + "\nAfter solving the grid, count its non-zero cells. Add the number of yellow shapes in the picture.",
    NW(nz(o) + ncol(sh, "yellow")), ["arc", "vision", "maths"], image=p)

p, lab = pic("church")
add("Is this building a church, a stadium or a hospital? Count the letters in the word, then tell me what day of the week it is that many days after Friday, January 1, 2027.",
    wd(JAN1 + timedelta(days=letters("church"))), ["vision", "flow", "maths"], image=p)

w, d = rec(8)
add("Solve 2x + 5 = 21. Is x equal to the number in the recording? Then tell me their sum.",
    NW(8 + d), ["maths", "speech", "flow"], audio=w)

f = lambda xs: [x * 3 for x in xs]
dm, t, o = G("border8", 2)
add(gshow(dm, t, 1) + f" Then take this list rule: {arrows(f, [[1, 2], [5, 0, 4]])}. Apply it to the list [number of 8s in the output, number of 1s in the output]. What do you get?",
    [str(f([cnt(o, 8), cnt(o, 1)])), ", ".join(map(str, f([cnt(o, 8), cnt(o, 1)])))], ["arc", "code", "flow"])

p, sh = shapes(13)
w, d = rec(9)
add("Count the squares in this picture and add the spoken number. What weekday is that many days after Wednesday?",
    ["Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Monday", "Tuesday"][(nshape(sh, "square") + d) % 7], ["vision", "speech", "flow"], image=p, audio=w)

p, lab = pic("garbage truck")
w, d = rec(6)
add("If the vehicle in this photo collects rubbish on the spoken number of streets, with 25 bins on each street, how many bins does it empty?",
    NW(25 * d), ["vision", "speech", "maths"], image=p, audio=w)
CASES9[-1].text = "This vehicle empties 25 bins on every street it visits. If it's the kind of truck that collects rubbish, how many bins does it empty on the spoken number of streets? If it isn't, say zero."

add("Leo had $120. He spent a quarter of it on Monday and a third of what was left on Tuesday. Write a function from f(2) = 6, f(5) = 15, f(10) = 30 and run it on the amount Leo has left.",
    NW(3 * 60), ["maths", "code", "flow"])
assert 120 - 30 - 30 == 60

dm, t, o = G("fillrow", 2)
add(gshow(dm, t, 0) + "\nSolve the grid. Then solve 5y = 45. Is y the same as the largest number in your output? Give me y plus the number of non-zero cells in the output.",
    NW(9 + nz(o)), ["arc", "maths", "flow"])

p, sh = shapes(16)
add(f"Here's a function: {arrows(lambda s: s + s[::-1], ['ab', 'cat'])}. Apply it to the colour of the largest triangle in this picture.",
    (lambda s: s + s[::-1])([s for s in sh if s["shape"] == "triangle"][0]["colour"]), ["vision", "code", "flow"], image=p)
assert nshape(sh, "triangle") == 1

w, d = rec(4)
dm, t, o = G("tile2", 2)
add(gshow(dm, t, 3) + " How many cells does the answer have? Multiply by the spoken number, then write the result in words.",
    W(len(o) * len(o[0]) * d), ["arc", "speech", "flow"], audio=w)

p, lab = pic("French horn")
w, d = rec(3)
add("Tickets to hear the instrument in this picture played in a concert cost $18 each. How much do the spoken number of tickets cost? Also, what's the instrument called?",
    [f"${18 * d}", str(18 * d)], ["vision", "speech", "maths"], image=p, audio=w)
CASES9[-1].text = "Concert tickets cost $18 each. How much do the spoken number of tickets cost? Add 1 dollar for every letter in the name of the instrument in this photo, not counting the space."
CASES9[-1].expect = [f"${18 * d + letters(lab)}", str(18 * d + letters(lab))]

add("My birthday is on the 3rd Saturday of May 2027. Write a function from f(1) = 10, f(2) = 20, f(3) = 30 and run it on the date of the month of my birthday.",
    NW(10 * 15), ["flow", "code", "maths"])
assert date(2027, 5, 15).weekday() == 5 and date(2027, 5, 1).weekday() == 5

p, sh = shapes(19)
dm, t, o = G("addone", 2)
add(gshow(dm, t, 5) + f"\nAfter you solve the grid, add up all its numbers. Then subtract the number of squares in the picture.",
    NW(gsum(o) - nshape(sh, "square")), ["arc", "vision", "maths"], image=p)

w, d = rec(1)
add("Here's a list of names: Ava, Ben, Cleo, Dev, Eli. Take the name at the spoken position and the name two after it. Which one is longer?",
    "Cleo", ["speech", "flow", "maths"], audio=w)
assert d == 1

p, lab = pic("tench")
f = lambda s: len(set(s))
add(f"Write a function from these examples: {arrows(f, ['aab', 'hello', 'zzz'])}. Apply it to the one-word name of the kind of animal in this picture, in lowercase.",
    NW(f("fish")), ["vision", "code", "flow"], image=p)

w, d = rec(2)
add("I'm going to Rome on the spoken number of days after Saturday, October 30, 2027. What's the date of my trip?",
    md(date(2027, 10, 30) + timedelta(days=d)), ["speech", "flow", "maths"], audio=w)

p, sh = shapes(14)
dm, t, o = G("rot180", 2)
add(gshow(dm, t, 1) + " What's the number in the top row of the answer? Multiply it by the number of shapes in the picture.",
    NW(max(o[0]) * len(sh)), ["arc", "vision", "maths"], image=p)

add("Alice gets a text every 45 minutes starting at 7:00 am. What time is her 6th text? Write a function from f(1) = 7, f(2) = 14, f(3) = 21 and run it on the hour of that text.",
    NW(7 * 10), ["maths", "code", "flow"])
assert (7 * 60 + 45 * 5) // 60 == 10

p, lab = pic("golf ball")
w, d = rec(5)
add("A golfer loses the spoken number of the things in this picture every round. If they play 12 rounds, how many do they lose? Answer in words.",
    W(12 * d), ["vision", "speech", "flow"], image=p, audio=w)
CASES9[-1].text = "If the thing in this photo is a golf ball, a golfer loses the spoken number of them every round. How many do they lose in 12 rounds? Answer in words."

dm, t, o = G("crop", 2)
w, d = rec(4)
add(gshow(dm, t, 4) + "\nSolve the grid. How many cells does the output contain? Is that more than the spoken digit? Give the difference.",
    NW(abs(len(o) * len(o[0]) - d)), ["arc", "speech", "maths"], audio=w)

p, sh = shapes(1)
f = lambda x: x * 2 + 3
add(f"Learn the rule from {fx(f, [0, 1, 4])}. Apply it to the number of green shapes in the picture, then give me the answer as a word.",
    W(f(ncol(sh, "green"))), ["vision", "code", "flow"], image=p)

add("My meetings are on Tuesdays. Write a function from these pairs: 'mon' -> 'MONDAY', 'fri' -> 'FRIDAY', 'sun' -> 'SUNDAY'. What does it give for the day two after my meeting day?",
    "THURSDAY", ["code", "flow", "maths"])
CASES9[-1].mods = ("code", "flow")

p, lab = pic("chain saw")
w, d = rec(8)
add("What is this tool? A logger cuts 6 trees an hour with it. How many trees do they cut in the spoken number of hours? If the tool isn't used for cutting trees, say zero.",
    NW(6 * d), ["vision", "speech", "maths"], image=p, audio=w)

dm, t, o = G("mirrorR", 2)
add(gshow(dm, t, 0) + "\nSolve it. Then write a function from these examples: [1, 2] -> 3, [4, 4, 4] -> 12, [] -> 0. Apply it to the output row.",
    NW(sum(o[0])), ["arc", "code", "flow"])

p, sh = shapes(23)
w, d = rec(2)
add("How many squares are in the picture, and how many circles? Multiply those numbers, then subtract the number you hear.",
    NW(nshape(sh, "square") * nshape(sh, "circle") - d), ["vision", "speech", "maths"], image=p, audio=w)

p, lab = pic("cassette player")
add("My dad has 40 tapes for the machine in this photo and gives away 15% of them. How many does he keep? If this machine doesn't play tapes, say none.",
    NW(34), ["vision", "maths", "flow"], image=p)

w, d = rec(3)
f = lambda s: s * 2
add(f"Write a function from {arrows(f, ['ab', 'hi', 'xyz'])}. Apply it to the spoken number written as a word.",
    f(words(d)), ["speech", "code", "flow"], audio=w)

dm, t, o = G("gravity", 0)
add(gshow(dm, t, 3) + " Count the 3s in the output. What's the date that many days after December 30, 2027?",
    md(date(2027, 12, 30) + timedelta(days=cnt(o, 3))), ["arc", "flow", "maths"])

p, sh = shapes(9)
add("Each triangle in this picture is worth $7 and each square is worth $4. If I sell them all and pay a $5 fee, how much do I take home? Write a function from f(10) = 20, f(3) = 6 and run it on that amount.",
    NW(2 * (7 * nshape(sh, "triangle") + 4 * nshape(sh, "square") - 5)), ["vision", "maths", "code"], image=p)

w, d = rec(0)
dm, t, o = G("shiftR", 2)
add(gshow(dm, t, 1) + " Add the spoken digit to every number in your output and give me the total.",
    NW(gsum(o) + d * len(o) * len(o[0])), ["arc", "speech", "maths"], audio=w)

p, lab = pic("parachute")
add("Think of the one-word name of what's in this picture. How many letters come after the first 'a'? Then add the number of days in September.",
    NW(len("parachute") - "parachute".index("a") - 1 + 30), ["vision", "flow", "maths"], image=p)

w, d = rec(4)
p, lab = pic("garbage truck")
add("Is this vehicle a garbage truck, a taxi or a tractor? Take the last letter of its name and the spoken number: which letter is that many places later in the alphabet?",
    chr(ord(lab[-1]) + d), ["vision", "speech", "flow"], image=p, audio=w)

f = lambda xs: [x for x in xs if isprime(x)]
add(f"Here's a rule: {arrows(f, [[2, 4, 5, 9], [10, 11, 12, 13]])}. Apply it to the list of whole numbers from 20 to 30. How many numbers are left? Write it as a word.",
    W(len(f(list(range(20, 31))))), ["code", "maths", "flow"])

p, sh = shapes(6)
dm, t, o = G("fillrow", 1)
add(gshow(dm, t, 2) + f"\nSolve it. How many 2s are in the 'After' grid? Multiply that by the number of yellow shapes in the picture.",
    NW(cnt(o, 2) * ncol(sh, "yellow")), ["arc", "vision", "maths"], image=p)

w, d = rec(5)
add("A baker makes the spoken number of trays of 12 rolls. She sells 80% of the rolls. How many does she have left?",
    NW(d * 12 - d * 12 * 8 // 10), ["speech", "maths", "flow"], audio=w)
assert d * 12 * 8 % 10 == 0

p, lab = pic("tench")
w, d = rec(7)
add("Is the animal in this photo a fish? If it is, tell me the spoken number times 13. If not, tell me the spoken number times 12. Then reverse the digits.",
    str(d * 13)[::-1], ["vision", "speech", "maths"], image=p, audio=w)

dm, t, o = G("flipH", 2)
p, sh = shapes(18)
add(gshow(dm, t, 5) + "\nSolve it, then count the 4s in your output. Subtract the number of black shapes in the picture.",
    NW(cnt(o, 4) - ncol(sh, "black")), ["arc", "vision", "maths"], image=p)

add("Write a function from these pairs: 3 -> 'odd', 8 -> 'even', 11 -> 'odd'. Then use it on the number of days in a week plus the number of months in a year.",
    "odd", ["code", "flow", "maths"])

p, lab = pic("English springer")
w, d = rec(9)
add("What animal is in this photo? If it's a dog, I walk it for the spoken number of kilometres each day. How many kilometres is that in a week?",
    NW(d * 7), ["vision", "speech", "maths"], image=p, audio=w)

dm, t, o = G("invert4", 1)
add(gshow(dm, t, 4) + "\nSolve it. Then write a function from these examples: 'abc' -> 3, 'hello' -> 5. Use it on the word you get by spelling the number of 4s in the output.",
    NW(len(words(cnt(o, 4)))), ["arc", "code", "flow"])

p, sh = shapes(5)
add("How many shapes are in this picture? Solve 3x + 4 = 19 and multiply x by that number. Is it a multiple of 5?",
    NW(5 * len(sh)), ["vision", "maths", "flow"], image=p)

w, d = rec(2)
add("I told you my PIN code earlier. Replace its first digit with the number I say in this clip. What's the new code?",
    str(d) + "731", ["speech", "flow"], audio=w, pre=("Please remember my locker PIN: 5731.",))

p, lab = pic("church")
add("What kind of building is this: a church, a bank or a library? Bells ring there 3 times a day. How many times do they ring in the whole of February 2027?",
    NW(3 * 28), ["vision", "maths", "flow"], image=p)
CASES9[-1].text = "Is this building a church, a bank or a library? If it's a church, its bells ring 3 times a day; if not, there are no bells. How many times do they ring in the whole of February 2027?"

dm, t, o = G("filldown", 1)
w, d = rec(6)
add(gshow(dm, t, 0) + "\nSolve the grid. Is the number of non-zero cells in the output bigger than the spoken number? Give me the bigger of the two.",
    NW(max(nz(o), d)), ["arc", "speech", "flow"], audio=w)

f = lambda s: s.replace(" ", "_")
add(f"Examples: {arrows(f, ['a b', 'red hot chili'])}. Apply the function to the name of the ocean between Europe and America, in lowercase, with the word 'ocean' included.",
    "atlantic_ocean", ["code", "flow"])

p, sh = shapes(10)
w, d = rec(1)
add("What colour is the bigger circle in this picture? Pick the letter at the spoken position in that colour's name.",
    big(sh)["colour"][d - 1], ["vision", "speech", "flow"], image=p, audio=w)
CASES9[-1].expect = [big(sh)["colour"][d - 1].upper(), big(sh)["colour"][d - 1]]

add("Jack is taller than Kate. Kate is taller than Liam. Liam is taller than Mia. Who is the second shortest? Then find the rule in 'Jack' -> 4, 'Kate' -> 4, 'Li' -> 2 and apply it to that name.",
    NW(len("Liam")), ["flow", "code"])

dm, t, o = G("rot90", 0)
p, lab = pic("golf ball")
add(gshow(dm, t, 1) + " Solve the grid, then add its non-zero numbers. Multiply by the number of letters in the sport the thing in the photo is used for.",
    NW(gsum(o) * 4), ["arc", "vision", "maths"], image=p)

w, d = rec(8)
add("A phone plan costs $12 a month plus $3 for every gigabyte over the limit. This month I went over by the spoken number of gigabytes. What's my bill? Is it more than $30?",
    [f"${12 + 3 * d}", str(12 + 3 * d)], ["speech", "maths", "flow"], audio=w)

p, sh = shapes(15)
add("What colour is the square in this picture? Write a function from 'cat' -> 'c', 'dog' -> 'd', 'owl' -> 'o' and apply it to that colour.",
    [s for s in sh if s["shape"] == "square"][0]["colour"][0], ["vision", "code", "flow"], image=p)
CASES9[-1].expect = [CASES9[-1].expect[0], CASES9[-1].expect[0].upper()]

w, d = rec(9)
dm, t, o = G("addone", 0)
add(gshow(dm, t, 3) + " What's the biggest number in the answer? Is it the same as the spoken number? Tell me their product.",
    NW(max(map(max, o)) * d), ["arc", "speech", "maths"], audio=w)

add("Tom started a 21-day challenge on Saturday, January 16, 2027. On what day of the week does it end, counting the start day as day 1? Then write the name of that weekday backwards.",
    wd(date(2027, 1, 16) + timedelta(days=20))[::-1], ["maths", "flow"])

p, lab = pic("gas pump")
w, d = rec(3)
add("If this machine sells fuel at $4 a gallon and I buy the spoken number of gallons plus 7 more, what do I pay? If it doesn't sell fuel, say zero.",
    [f"${4 * (d + 7)}", str(4 * (d + 7))], ["vision", "speech", "maths"], image=p, audio=w)

dm, t, o = G("shiftR", 0)
f = lambda xs: xs[::-1]
add(gshow(dm, t, 0) + f"\nSolve the grid. Then reverse the list of numbers in the output's first row. What's the reversed row?",
    [str(o[0][::-1]), " ".join(map(str, o[0][::-1])), ", ".join(map(str, o[0][::-1]))], ["arc", "flow", "code"])
CASES9[-1].mods = ("arc", "flow")

p, sh = shapes(2)
add("What shape is the smallest object here, and what colour? Write a rule from 'a' -> 'aa', 'xy' -> 'xxyy' and apply it to the colour.",
    "".join(c * 2 for c in small(sh)["colour"]), ["vision", "code", "flow"], image=p)

w, d = rec(4)
add("What is the spoken number times 25? Write that amount as a number of hours and minutes if it's minutes.",
    [f"1 hour 40 minutes", "1 hour and 40 minutes", "1h 40m", "1:40"], ["speech", "maths", "flow"], audio=w)
assert d * 25 == 100
CASES9[-1].text = "Multiply the spoken number by 25 and treat the answer as a number of minutes. How many hours and minutes is that?"

# =====================================================================================
# 8. longer messages: facts first, questions later
# =====================================================================================
add("Here's my week. Monday I run 5 km, Tuesday I rest, Wednesday I run 8 km, Thursday I swim, Friday I run 6 km, and the weekend is for cycling 30 km a day. How far do I run in the week? And on which day do I run the furthest?",
    ["Wednesday"], ["flow", "maths"])

add("Anna lives in Lisbon, Ben lives in Oslo, and Carla lives in Lima. Anna is 29, Ben is 35 and Carla is 31. Who lives in the capital of Peru, and how old will they be in three years?",
    NW(34), ["flow", "maths"])

add("I parked on level 3, row F, space 27. My friend parked two levels higher and ten spaces further along the same row. What level and space did my friend park in? Give the space number.",
    NW(37), ["flow", "maths"])

add("The library opened in 1998. The museum opened 14 years after the library, and the park opened 6 years before the museum. Which opened first, the library or the park? How many years apart?",
    NW(8), ["flow", "maths"])

add("Dinner plan: Mum cooks on Mondays and Thursdays, Dad on Tuesdays and Fridays, and I cook on the other days. Who cooks on March 17, 2027?",
    "me" if date(2027, 3, 17).weekday() in (2, 5, 6) else ("Mum" if date(2027, 3, 17).weekday() in (0, 3) else "Dad"),
    ["flow", "maths"])
assert date(2027, 3, 17).weekday() == 2
CASES9[-1].expect = ["you", "me", "I do", "I cook"]

add("Remember the flight number I gave you? Add up its digits and tell me if the total is prime.",
    "yes" if isprime(sum(map(int, "4173"))) else "no", ["flow", "maths"], pre=("My flight tomorrow is BA4173.", "It leaves at 6:40 in the morning."))

add("What time did I say my flight leaves? If I need to be at the airport two and a half hours before, what time should I arrive?",
    ["4:10", "04:10"], ["flow", "maths"], pre=("My flight tomorrow is BA4173.", "It leaves at 6:40 in the morning."))

add("What's the name of the person I said was born in 1990? How many letters are in that name, times the number of years between 1990 and 2027?",
    NW(len("Priscilla") * 37), ["flow", "maths"], pre=("My aunt Priscilla was born in 1990, and my uncle Tom in 1985.",))

p, lab = pic("parachute")
add("First fact: my cousin works at an airfield. Second fact: she packs 14 of the things in this picture each day, six days a week. If the picture shows parachutes, how many does she pack in four weeks?",
    NW(14 * 6 * 4), ["vision", "flow", "maths"], image=p)

add("These are the scores: Zoe 71, Yusuf 88, Xia 79, Will 88, Val 64. Who scored the lowest, and what's the average of all five scores?",
    ["78"], ["flow", "maths"])
assert (71 + 88 + 79 + 88 + 64) / 5 == 78

w, d = rec(6)
add("My three cats are called Milo, Luna and Oscar. Milo is 2, Luna is 5 and Oscar is the spoken number of years old. Which cat is the oldest? Spell its name backwards.",
    "racsO", ["speech", "flow"], audio=w)
assert d > 5

add("Write a function from these examples: f('Monday') = 'Tuesday', f('Saturday') = 'Sunday', f('Sunday') = 'Monday'. Apply it three times to the day of the week of Christmas Day 2027.",
    wd(date(2027, 12, 25) + timedelta(days=3)), ["code", "flow"])

# =====================================================================================
# 9. four skills
# =====================================================================================
p, lab = pic("English springer")
w, d = rec(3)
f = lambda x: x * 10 + 1
add(f"Here's a function: {fx(f, [1, 2, 7])}. Run it on the number of legs of the animal in this photo times the spoken number. Is the result prime?",
    NW(f(4 * d)), ["vision", "speech", "code", "maths"], image=p, audio=w)

p, sh = shapes(11)
w, d = rec(2)
dm, t, o = G("flipV", 1)
add(gshow(dm, t, 2) + "\nSolve the grid and add up the numbers in its first row. Then add the number of triangles in the picture and the spoken digit.",
    NW(sum(o[0]) + nshape(sh, "triangle") + d), ["arc", "vision", "speech", "maths"], image=p, audio=w)

p, lab = pic("French horn")
w, d = rec(5)
add("What instrument is this? Count the letters in its name, not counting the space. Multiply by the spoken number. What weekday is that many days after Friday, January 1, 2027?",
    wd(JAN1 + timedelta(days=letters(lab) * d)), ["vision", "speech", "maths", "flow"], image=p, audio=w)

w, d = rec(4)
dm, t, o = G("crop", 0)
f = lambda x: x * x
add(gshow(dm, t, 0) + f"\nSolve the grid. Take the number of cells in the output, add the spoken number, and run the function from {fx(f, [2, 3, 5])} on the total. Write the answer in words.",
    W(f(len(o) * len(o[0]) + d)), ["arc", "speech", "code", "flow"], audio=w)

p, sh = shapes(3)
w, d = rec(7)
add("How many circles are in this picture? Multiply by the spoken digit, then find the remainder when you divide by 5. Write a function from f(0) = 'A', f(1) = 'B', f(2) = 'C' and apply it to that remainder.",
    "ABCDE"[nshape(sh, "circle") * d % 5], ["vision", "speech", "maths", "code"], image=p, audio=w)

p, lab = pic("golf ball")
dm, t, o = G("swap12", 1)
add(gshow(dm, t, 1) + " Count the 1s in the output. Multiply by the number of holes on a standard full round of the sport the object in this photo is used for.",
    NW(cnt(o, 1) * 18), ["arc", "vision", "maths", "flow"], image=p)

w, d = rec(8)
p, sh = shapes(17)
add("Write a function from these examples: 'red' -> 3, 'blue' -> 4, 'green' -> 5. Run it on the colour of the circle in this picture, then add the spoken number. Is the total odd or even?",
    eo(len([s for s in sh if s["shape"] == "circle"][0]["colour"]) + d), ["vision", "speech", "code", "flow"], image=p, audio=w)

p, lab = pic("garbage truck")
w, d = rec(9)
dm, t, o = G("filldown", 0)
add(gshow(dm, t, 4) + "\nSolve the grid and count its 6s. If the photo shows a garbage truck, multiply that count by the spoken number; if not, add them. What do you get?",
    NW(cnt(o, 6) * d), ["arc", "vision", "speech", "maths"], image=p, audio=w)

# =====================================================================================
# 10. more pairs to balance the skills
# =====================================================================================
w, d = rec(1)
add("If the spoken number is the position of a month, which month is it, and how many days does it have in 2027?",
    NW(31), ["speech", "flow"], audio=w)

w, d = rec(9)
add("What's the spoken number squared, minus the spoken number?",
    NW(d * d - d), ["speech", "maths"], audio=w)

w, d = rec(5)
add("Count down from 20 in steps of the spoken number. What's the last positive number you say?",
    NW(20 - 5 * 3), ["speech", "maths"], audio=w)
assert d == 5

w, d = rec(2)
add("Which is the spoken-numbered word in this sentence: 'every good boy deserves fudge'? Write it in capitals.",
    "every good boy deserves fudge".split()[d - 1].upper(), ["speech", "flow"], audio=w)

w, d = rec(6)
add("How many sides does a shape with the spoken number of corners have? Name the shape.",
    ["hexagon"], ["speech", "flow"], audio=w)

w, d = rec(3)
add("Write the numbers from 1 up to the spoken digit, then multiply them all together. What do you get?",
    NW(math_fact := 1 * 2 * 3), ["speech", "maths"], audio=w)

w, d = rec(7)
add("What time will it be the spoken number of hours after 10 pm? Use a 12-hour clock with am or pm.",
    [f"{(22 + d) % 12 or 12}:00 am", f"{(22 + d) % 12 or 12} am", f"{(22 + d) % 12 or 12}am", f"{(22 + d) % 12 or 12}:00am"], ["speech", "flow", "maths"], audio=w)

w, d = rec(4)
f = lambda x: 100 - x
add(f"Learn the rule from {fx(f, [1, 30, 75])}. What does it give for the spoken number?",
    NW(f(d)), ["speech", "code"], audio=w)

w, d = rec(8)
f = lambda n: "x" * n
add(f"Write a function from {arrows(f, [1, 3, 5])}. Run it on the spoken number. How many characters does the output have, in words?",
    W(d), ["speech", "code", "flow"], audio=w)

w, d = rec(0)
f = lambda x: x + 9
add(f"Given {fx(f, [1, 5, 11])}, write f and run it on the spoken digit.",
    NW(f(d)), ["speech", "code"], audio=w)

w, d = rec(6)
add("I read the spoken number of pages on Monday and twice as many every day after that until Thursday. How many pages in total from Monday to Thursday?",
    NW(d + 2 * d * 3), ["speech", "maths", "flow"], audio=w)
CASES9[-1].text = "I read the spoken number of pages on Monday, and each day after that I read twice as many as the day before. How many pages do I read in total from Monday to Thursday?"
CASES9[-1].expect = NW(d * (1 + 2 + 4 + 8))

dm, t, o = G("rot90", 1)
add(gshow(dm, t, 0) + "\nWhat's the output grid? How many 1s does it have, and in which row, counting from the top, is the 4?",
    ORD[[i for i, r in enumerate(o) if 4 in r][0] + 1], ["arc", "flow"])
CASES9[-1].text = gshow(dm, t, 0) + "\nWhat's the output grid? In which row, counting from the top, is the 4? Answer with an ordinal word like 'third'."

dm, t, o = G("gravity", 1)
add(gshow(dm, t, 4) + "\nWhat does the output look like? How many 6s end up in the bottom row?",
    NW(o[-1].count(6)), ["arc", "flow"])

dm, t, o = G("border8", 1)
add(gshow(dm, t, 2) + "\nFill in the 'After' grid. What's the number in its middle row, third column?",
    NW(o[1][2]), ["arc", "flow"])

dm, t, o = G("tile2", 0)
add(gshow(dm, t, 4) + "\nSolve it. What is the sum of the numbers in the output, in words?",
    W(gsum(o)), ["arc", "flow", "maths"])

dm, t, o = G("flipV", 2)
add(gshow(dm, t, 5) + "\nWhat's the output? Give me the top row's numbers added together, doubled.",
    NW(2 * sum(o[0])), ["arc", "maths"])

dm, t, o = G("flipH", 0)
add(gshow(dm, t, 3) + " How many non-zero cells are in the answer's last row? Multiply by 11.",
    NW(11 * sum(x != 0 for x in o[-1])), ["arc", "maths"])

f = lambda s: s[0] + str(len(s) - 2) + s[-1]
add(f"Write a function from these: {arrows(f, ['international', 'localization', 'kubernetes'])}. What does it return for 'accessibility'?",
    f("accessibility"), ["code", "flow"])

f = lambda xs: [xs[i] + xs[i + 1] for i in range(len(xs) - 1)]
add(f"Find the rule: {arrows(f, [[1, 2, 3], [5, 5], [0, 4, 1, 3]])}. Apply it to [3, 1, 4, 1, 5]. Sum the output.",
    NW(sum(f([3, 1, 4, 1, 5]))), ["code", "maths"])

f = lambda n: bin(n)[2:]
add(f"Write code from these pairs: {arrows(f, [2, 5, 8])}. What does it give for the number of weeks in a year?",
    f(52), ["code", "flow"])

f = lambda s: sum(1 for c in s if c.isupper())
add(f"Write a function from {arrows(f, ['Hello World', 'abc', 'NASA'])}. Run it on the sentence 'My Cat Likes New York'. Is the answer more than the number of words in that sentence?",
    "no", ["code", "flow"])
CASES9[-1].text = f"Write a function from {arrows(f, ['Hello World', 'abc', 'NASA'])}. Run it on 'I Met Ana In NYC'. Write the answer as a word."
CASES9[-1].expect = W(f("I Met Ana In NYC"))

f = lambda x: (x * 9) // 5 + 32
add(f"Here are some examples: {fx(f, [0, 100, 25])}. Write the function, then run it on 40. What kind of conversion is this? Just give me the number.",
    NW(f(40)), ["code", "maths"])

f = lambda s: s.count(" ") + 1
add(f"Examples: {arrows(lambda s: len(s), ['sun', 'moon', 'planets'])}. Write the function and run it on the name of the month with the fewest days.",
    NW(len("february")), ["code", "flow"])

f = lambda xs: xs[len(xs) // 2]
add(f"Here's a rule: {arrows(f, [[1, 2, 3], [9, 8, 7, 6, 5], [4]])}. Apply it to the list of weekdays from Monday to Sunday. Which day comes out?",
    "Thursday", ["code", "flow"])

add("Maya buys 3 notebooks at $4.50 each and pays with a $20 note. How much change does she get? Give the change in cents, in words.",
    W(2000 - 1350), ["maths", "flow"])

add("Kai's plant was 12 cm tall on Sunday, March 7, 2027, and grows 1.5 cm every day. On what date will it first be at least 30 cm tall?",
    md(date(2027, 3, 7) + timedelta(days=12)), ["maths", "flow"])
assert 12 + 1.5 * 12 == 30

add("A bag has 5 red, 3 blue and 2 green marbles. If I pick one at random, which colour am I most likely to get, and what's the chance of getting blue as a percentage?",
    ["30%", "30 percent", "30 per cent"], ["maths", "flow"])

add("Write the number 2027 in Roman numerals. How many letters is that?",
    NW(len("MMXXVII")), ["maths", "flow"])

add("Emma walks 4 km at 5 km per hour, then cycles 12 km at 16 km per hour. She leaves at 8:00. What time does she arrive?",
    ["9:33"], ["maths", "flow"])
assert 4 / 5 * 60 + 12 / 16 * 60 == 93

add("How many minutes are there between 11:40 pm on Tuesday and 2:15 am on Wednesday? Write the answer in words.",
    W(155), ["maths", "flow"])

add("Solve the system x + y = 14 and x - y = 4. Which of x and y is bigger, and what's x times y?",
    NW(45), ["maths", "flow"])

add("A book has 320 pages. I read 18 pages a day starting on Monday, February 1, 2027. On what day of the week do I finish it?",
    wd(date(2027, 2, 1) + timedelta(days=-(-320 // 18) - 1)), ["maths", "flow"])

add("My three kids are Ivy, Jude and Kit. Ivy is 3 years older than Jude, and Kit is half Ivy's age. Jude is 7. Who is the youngest, and how old are they?",
    ["Kit"], ["flow", "maths"])
assert (7 + 3) / 2 < 7

add("The word 'level' reads the same backwards. How many of these read the same backwards: radar, rotor, river, refer, robot, racecar? Square that number.",
    NW(sum(w == w[::-1] for w in "radar rotor river refer robot racecar".split()) ** 2), ["flow", "maths"])

add("Alphabetise these names and tell me who comes third: Olivia, Noah, Emma, Liam, Ava, Mason.",
    sorted("Olivia Noah Emma Liam Ava Mason".split())[2], ["flow", "code"])
CASES9[-1].mods = ("flow", "maths")
CASES9[-1].text = "Put these names in alphabetical order: Olivia, Noah, Emma, Liam, Ava, Mason. Who comes third, and how many letters do the first and last names in your list have together?"
_s = sorted("Olivia Noah Emma Liam Ava Mason".split())
CASES9[-1].expect = NW(len(_s[0]) + len(_s[-1]))

p, sh = shapes(20)
add("How many shapes in this picture have corners? Multiply that by 13.",
    NW(13 * sum(CORNERS[s["shape"]] > 0 for s in sh)), ["vision", "maths"], image=p)

p, sh = shapes(22)
add("List the colours of the triangles in this picture from largest to smallest. What's the middle one? Write it backwards.",
    sorted(sh, key=area, reverse=True)[1]["colour"][::-1], ["vision", "flow"], image=p)
_a = sorted((area(s) for s in sh), reverse=True)
assert _a[0] > 1.25 * _a[1] and _a[1] > 1.25 * _a[2]

p, sh = shapes(7)
add("How many blue shapes are in this picture, and how many orange? What's the blue count to the power of the orange count?",
    NW(ncol(sh, "blue") ** ncol(sh, "orange")), ["vision", "maths"], image=p)

p, lab = pic("cassette player")
add("Which of these is in the picture: a cassette player, a microwave, or a toaster? Give me the first letter of each word in its name, in capitals.",
    "CP", ["vision", "flow"], image=p)

p, lab = pic("church")
add("If this is a place of worship, write the number of days in a fortnight; if it's a shop, write the number of days in a week. Then add the number of letters in the word for this kind of building.",
    NW(14 + letters("church")), ["vision", "maths", "flow"], image=p)


# =====================================================================================
if __name__ == "__main__":
    import os
    from collections import Counter as _C
    ids = [c.id for c in CASES9]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert ids == [f"q9_{i}" for i in range(1, len(ids) + 1)]
    assert len(CASES9) >= 200, len(CASES9)
    for c in CASES9:
        assert c.expect and all(e is not None and str(e) != "" for e in c.expect), c.id
        assert len(set(c.mods)) >= 2, c.id
        if c.image:
            assert os.path.exists(c.image), (c.id, c.image)
        if c.audio:
            assert os.path.exists(c.audio), (c.id, c.audio)
    print(len(CASES9), "cases")
    print("skills per case:", dict(sorted(_C(len(set(c.mods)) for c in CASES9).items())))
    print("cases per skill:", dict(_C(m for c in CASES9 for m in set(c.mods))))
    print("combinations:")
    for k, v in sorted(_C(tuple(sorted(set(c.mods))) for c in CASES9).items(), key=lambda kv: -kv[1]):
        print(f"  {v:3d}  {'+'.join(k)}")
    print("with image:", sum(bool(c.image) for c in CASES9), "with audio:", sum(bool(c.audio) for c in CASES9),
          "with earlier turns:", sum(bool(c.pre) for c in CASES9))
