"""Blind held-out set 5: cross-skill questions written without seeing the workspace code.

Every case needs two or more skills: vision (Imagenette photos with simple common knowledge
about the pictured class, or the synthetic shape pictures), speech (spoken digit), maths, code
(infer a function from examples and run it), ARC-style grids, and general language skills
("flow": memory, word and letter operations, lists, dates, logic, comparisons).

Expected answers are computed here from ground truth only: the photo's folder label (plus
hand-written common facts per class), shapes.json, the digit in the recording's file name,
the grid rules defined in this file, and plain Python.
"""
import math
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from ws.cases import (C, photo, shapes, wav, words, letters, vowels, ncol, nshape, cnt, nz,
                      grid_text, json_grid, AREA)

# ---------------------------------------------------------------- helpers
CASES5 = []


def add(mods, text, expect, image=None, audio=None):
    CASES5.append(C(f"w{len(CASES5) + 1}", text, expect, mods, image=image, audio=audio))


# photo indices already used in cases.py; avoid them
_USED = {"church": {7, 104, 9}, "tench": {12, 117, 220, 3}, "parachute": {21, 140, 300, 27},
         "golf ball": {30, 155, 280, 15}, "gas pump": {44, 166, 33}, "French horn": {5, 180, 41},
         "chain saw": {50, 199}, "garbage truck": {61, 240}, "cassette player": {77, 320},
         "English springer": {90, 260}}


def ph(cls, k):
    assert k not in _USED[cls], (cls, k)
    return photo(cls, k)


# hand-written common knowledge per class
ANIMAL = {"tench": True, "English springer": True}
LEGS = {"English springer": 4}
KIND = {"tench": "fish", "English springer": "dog", "French horn": "musical instrument",
        "garbage truck": "vehicle", "church": "building"}


def area(s):
    return AREA[s["shape"]] * s["size"] ** 2


def clear_big(sh):
    s = sorted(sh, key=area, reverse=True)
    assert area(s[0]) >= 1.3 * area(s[1])
    return s[0]


def clear_small(sh):
    s = sorted(sh, key=area)
    assert area(s[1]) >= 1.3 * area(s[0])
    return s[0]


def num(n):
    out = [str(n)]
    if isinstance(n, int) and 0 <= n < 1000:
        out.append(words(n))
    return out


def money(x):
    out = [f"{x:.2f}"]
    if abs(x - round(x)) < 1e-9:
        out.append(str(int(round(x))))
    return out


def lv(lst):
    return [str(list(lst)), ", ".join(map(str, lst)), " ".join(map(str, lst))]


def rowv(r):
    return [" ".join(map(str, r)), "".join(map(str, r)), str(list(r))]


def wday(d):
    return d.strftime("%A")


def is_prime(n):
    return n > 1 and all(n % k for k in range(2, int(n ** 0.5) + 1))


def eo(n):
    return "even" if n % 2 == 0 else "odd"


# ---------------------------------------------------------------- grid rules
def gravity(g):
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for c in range(w):
        col = [g[r][c] for r in range(h) if g[r][c]]
        for i, v in enumerate(col):
            out[h - len(col) + i][c] = v
    return out


def fillrow(g):
    return [[r[0]] * len(r) if r[0] and r[0] == r[-1] else list(r) for r in g]


def mirrorwide(g):
    return [list(r) + list(r[::-1]) for r in g]


def droplines(g):
    h, w = len(g), len(g[0])
    out = [list(r) for r in g]
    for c in range(w):
        v = 0
        for r in range(h):
            if g[r][c]:
                v = g[r][c]
            elif v:
                out[r][c] = v
    return out


def rot90cw(g):
    return [list(r) for r in zip(*g[::-1])]


def rot180(g):
    return [list(r[::-1]) for r in g[::-1]]


def crop(g):
    rows = [i for i, r in enumerate(g) if any(r)]
    cols = [j for j in range(len(g[0])) if any(r[j] for r in g)]
    return [list(g[i][cols[0]:cols[-1] + 1]) for i in range(rows[0], rows[-1] + 1)]


def swap12(g):
    return [[{1: 2, 2: 1}.get(x, x) for x in r] for r in g]


def tile2(g):
    return [list(r) + list(r) for r in g + g]


def shiftwrap(g):
    return [[r[-1]] + list(r[:-1]) for r in g]


def _nb(g, r, c):
    h, w = len(g), len(g[0])
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if 0 <= r + dr < h and 0 <= c + dc < w:
            yield r + dr, c + dc


def denoise(g):
    return [[x if x and any(g[a][b] for a, b in _nb(g, r, c)) else 0 for c, x in enumerate(row)]
            for r, row in enumerate(g)]


def comps(g):
    seen, out = set(), []
    for r, row in enumerate(g):
        for c, x in enumerate(row):
            if x and (r, c) not in seen:
                stack, comp = [(r, c)], []
                seen.add((r, c))
                while stack:
                    p = stack.pop()
                    comp.append(p)
                    for q in _nb(g, *p):
                        if g[q[0]][q[1]] and q not in seen:
                            seen.add(q)
                            stack.append(q)
                out.append(comp)
    return out


def sizecolour(g):
    out = [[0] * len(g[0]) for _ in g]
    for comp in comps(g):
        for r, c in comp:
            out[r][c] = len(comp)
    return out


def keeplargest(g):
    cs = sorted(comps(g), key=len, reverse=True)
    assert len(cs[0]) > len(cs[1])
    keep = set(cs[0])
    return [[x if (r, c) in keep else 0 for c, x in enumerate(row)] for r, row in enumerate(g)]


def xorhalves(g):
    return [[3 if (r[i] != 0) != (r[i + 4] != 0) else 0 for i in range(3)] for r in g]


def diag(g):
    h, w = len(g), len(g[0])
    out = [list(r) for r in g]
    for r in range(h):
        for c in range(w):
            if g[r][c]:
                k = 1
                while r + k < h and c + k < w:
                    out[r + k][c + k] = g[r][c]
                    k += 1
    return out


def scale3(g):
    return [[x for x in r for _ in range(3)] for r in g for _ in range(3)]


def frame8(g):
    w = len(g[0]) + 2
    return [[8] * w] + [[8] + list(r) + [8] for r in g] + [[8] * w]


def cross(g):
    (r0, c0), = [(r, c) for r, row in enumerate(g) for c, x in enumerate(row) if x]
    v = g[r0][c0]
    return [[v if r == r0 or c == c0 else 0 for c in range(len(g[0]))] for r in range(len(g))]


def fmt(g, how):
    if how == "sp":
        return grid_text(g)
    if how == "cm":
        return "\n".join("".join(map(str, r)) for r in g)
    if how == "sl":
        return "/".join("".join(map(str, r)) for r in g)
    if how == "js":
        return json_grid(g)
    if how == "dot":
        return "\n".join("".join(str(x) if x else "." for x in r) for r in g)
    raise ValueError(how)


def puzzle(f, demos, test, style):
    """Return (text, output) for an ARC-style task; the layout varies with style."""
    pairs = [(d, f(d)) for d in demos]
    out = f(test)
    if style == "A":
        s = "Here are some grid examples.\n\n"
        for a, b in pairs:
            s += f"input\n{fmt(a, 'sp')}\noutput\n{fmt(b, 'sp')}\n\n"
        s += f"New input:\n{fmt(test, 'sp')}\n"
    elif style == "B":
        s = "Each line turns the grid on the left into the grid on the right (rows separated by slashes).\n"
        for a, b in pairs:
            s += f"{fmt(a, 'sl')}  =>  {fmt(b, 'sl')}\n"
        s += f"Now apply the same change to {fmt(test, 'sl')}.\n"
    elif style == "C":
        s = ""
        for a, b in pairs:
            s += f"When the input is {fmt(a, 'js')}, the output is {fmt(b, 'js')}. "
        s += f"What happens to {fmt(test, 'js')}?\n"
    elif style == "D":
        s = "In these grids a dot means an empty cell.\n\n"
        for i, (a, b) in enumerate(pairs, 1):
            s += f"Pair {i}, before:\n{fmt(a, 'dot')}\nPair {i}, after:\n{fmt(b, 'dot')}\n\n"
        s += f"Puzzle:\n{fmt(test, 'dot')}\n"
    elif style == "E":
        s = ""
        for a, b in pairs:
            s += f"Before:\n{fmt(a, 'cm')}\nAfter:\n{fmt(b, 'cm')}\n---\n"
        s += f"Before:\n{fmt(test, 'cm')}\nAfter: ?\n"
    else:
        raise ValueError(style)
    return s, out


# ---------------------------------------------------------------- grid tasks (demos, test)
T = {
    "gravity": (gravity, [[[0, 2, 0], [3, 0, 0], [0, 0, 1], [0, 0, 0]],
                          [[4, 0, 6], [0, 0, 0], [4, 5, 0], [0, 0, 0]]],
                [[1, 0, 2, 0], [0, 3, 0, 0], [1, 0, 0, 4], [0, 0, 2, 0], [0, 0, 0, 0]]),
    "gravity2": (gravity, [[[7, 0], [0, 0], [0, 8]], [[0, 3, 3], [2, 0, 0], [0, 0, 0]]],
                 [[0, 5, 0, 6], [9, 0, 0, 0], [0, 5, 0, 0], [0, 0, 0, 6], [0, 0, 0, 0]]),
    "fillrow": (fillrow, [[[3, 0, 0, 3], [0, 0, 0, 0], [2, 0, 0, 1]],
                          [[0, 0, 0, 0], [5, 0, 0, 5], [5, 0, 0, 0]],
                          [[7, 0, 0, 7], [6, 0, 0, 6], [0, 0, 0, 0]]],
                [[4, 0, 0, 0, 4], [1, 0, 0, 0, 2], [0, 0, 0, 0, 0], [6, 0, 0, 0, 6]]),
    "mirror": (mirrorwide, [[[1, 2], [0, 3]], [[4, 0, 0], [5, 5, 0]]], [[0, 7, 1], [2, 0, 0], [3, 3, 6]]),
    "mirror2": (mirrorwide, [[[1, 0], [2, 2]], [[0, 3, 4]]], [[5, 0, 0, 9], [0, 6, 0, 0]]),
    "drop": (droplines, [[[0, 3, 0], [0, 0, 0], [0, 0, 0]],
                         [[2, 0, 0, 0], [0, 0, 4, 0], [0, 0, 0, 0], [0, 0, 0, 0]]],
             [[0, 6, 0, 0, 1], [0, 0, 0, 0, 0], [0, 0, 8, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
    "rot90": (rot90cw, [[[1, 2], [3, 4]], [[5, 0, 0], [0, 6, 0]]],
              [[1, 0, 2], [0, 3, 0], [4, 0, 0], [0, 0, 5]]),
    "rot180": (rot180, [[[1, 2, 0], [0, 0, 3]], [[4, 0], [0, 0], [0, 5]]],
               [[1, 0, 0, 2], [0, 3, 0, 0], [0, 0, 0, 4]]),
    "crop": (crop, [[[0, 0, 0, 0], [0, 1, 2, 0], [0, 0, 3, 0], [0, 0, 0, 0]],
                    [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 4, 0, 4, 0], [0, 0, 0, 0, 0]]],
             [[0, 0, 0, 0, 0, 0], [0, 0, 5, 0, 0, 0], [0, 0, 0, 6, 6, 0], [0, 0, 7, 0, 0, 0], [0, 0, 0, 0, 0, 0]]),
    "crop2": (crop, [[[0, 0, 0], [0, 9, 0], [0, 0, 0]], [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 2, 0]]],
              [[0, 0, 0, 0, 0], [0, 3, 0, 3, 0], [0, 0, 0, 0, 0], [0, 3, 3, 3, 0], [0, 0, 0, 0, 0]]),
    "swap": (swap12, [[[1, 2, 0], [2, 2, 1]], [[0, 1], [3, 2]]], [[1, 1, 2, 0], [0, 2, 3, 1], [2, 0, 0, 1]]),
    "tile": (tile2, [[[1, 0], [0, 2]], [[3, 4, 0]]], [[5, 0, 1], [0, 6, 0]]),
    "shift": (shiftwrap, [[[1, 0, 0], [0, 2, 0]], [[0, 0, 3], [4, 0, 5]]], [[1, 2, 0, 0], [0, 0, 3, 4], [5, 0, 0, 6]]),
    "denoise": (denoise, [[[1, 1, 0, 0], [0, 0, 0, 2], [3, 0, 0, 0], [3, 0, 4, 0]],
                          [[0, 5, 0], [0, 0, 0], [6, 6, 0], [0, 0, 7]]],
                [[2, 2, 0, 0, 8], [0, 0, 0, 0, 0], [0, 9, 0, 4, 0], [0, 9, 0, 0, 0], [1, 0, 0, 3, 3]]),
    "size": (sizecolour, [[[5, 5, 0, 5], [0, 0, 0, 0], [5, 0, 0, 0]],
                          [[5, 5, 5, 0], [0, 0, 0, 0], [5, 5, 0, 0], [0, 0, 0, 5]]],
             [[5, 0, 5, 5], [5, 0, 0, 0], [5, 0, 5, 0], [5, 0, 5, 0], [0, 0, 0, 0], [5, 5, 0, 5]]),
    "xor": (xorhalves, [[[1, 0, 1, 5, 2, 0, 0], [0, 1, 0, 5, 0, 2, 2], [1, 1, 0, 5, 0, 0, 0]],
                        [[0, 0, 0, 5, 2, 2, 0], [1, 0, 0, 5, 2, 0, 0], [0, 1, 1, 5, 0, 2, 0]]],
            [[1, 1, 0, 5, 0, 2, 0], [0, 0, 1, 5, 2, 0, 2], [1, 0, 1, 5, 2, 0, 2], [0, 1, 0, 5, 0, 0, 0]]),
    "diag": (diag, [[[1, 0, 0], [0, 0, 0], [0, 0, 0]],
                    [[0, 2, 0, 0], [0, 0, 0, 0], [3, 0, 0, 0], [0, 0, 0, 0]]],
             [[0, 0, 4, 0, 0], [5, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 6, 0, 0, 0], [0, 0, 0, 0, 0]]),
    "scale3": (scale3, [[[1, 0], [0, 2]], [[7]]], [[3, 0], [4, 4]]),
    "largest": (keeplargest, [[[1, 1, 0, 2], [1, 0, 0, 0], [0, 0, 3, 3]],
                              [[0, 4, 0, 0], [0, 0, 0, 5], [6, 6, 0, 5], [0, 6, 6, 0]]],
                [[7, 0, 0, 8, 8], [7, 0, 0, 8, 0], [0, 0, 0, 8, 0], [9, 9, 0, 0, 0], [9, 0, 0, 0, 1]]),
    "frame": (frame8, [[[1, 2], [3, 4]], [[0, 5, 0]]], [[6, 0, 0], [0, 7, 0], [0, 0, 6]]),
    "cross": (cross, [[[0, 0, 0], [0, 3, 0], [0, 0, 0]], [[0, 0, 0, 0], [0, 0, 0, 2], [0, 0, 0, 0]]],
              [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 4, 0, 0, 0], [0, 0, 0, 0, 0]]),
}


def task(name, style):
    f, demos, test = T[name]
    return puzzle(f, demos, test, style)


# ================================================================= cases
# ---------------------------------------------------------------- photos + other skills
p, lab = ph("golf ball", 19)
add(["vision", "flow"], "which sport is this thing used for? spell the name of the sport backwards for me",
    "golf"[::-1], image=p)

p, lab = ph("English springer", 63)
w, d = wav(6, "lucas", 2)
add(["vision", "speech", "maths"],
    "Listen to the clip and look at the photo. If the photo shows an animal, multiply the number from the "
    "clip by 7. If it doesn't, multiply it by 3 instead. What do you get?",
    num(d * 7 if ANIMAL.get(lab) else d * 3), image=p, audio=w)

p, lab = ph("chain saw", 37)
assert lab == "chain saw"
add(["vision", "flow"], "What do people normally cut with the tool in this picture? One word is fine.",
    ["wood", "trees", "tree", "logs", "timber", "branches", "lumber"], image=p)

p, lab = ph("cassette player", 29)
add(["vision", "maths", "flow"],
    "Name the object in the photo. Count the letters in its name, not counting spaces. "
    "That count is what percent of 50?", [f"{letters(lab) * 2}%", str(letters(lab) * 2)], image=p)

p, lab = ph("gas pump", 23)
a, b = lab.split()
add(["vision", "flow"], "What's this a picture of? Give me its two-word name with the words swapped around.",
    [f"{b} {a}"], image=p)

p, lab = ph("French horn", 11)
add(["vision", "flow"], "Is the instrument in this photo a string instrument, a brass instrument, or a percussion instrument?",
    "brass", image=p)

p, lab = ph("church", 2)
add(["vision", "code"],
    "Figure out the rule: 'cat' becomes 'c-a-t', 'go' becomes 'g-o', 'sun' becomes 's-u-n'. "
    "Do the same thing to the one-word name of the building in this photo.", "-".join(lab), image=p)

p, lab = ph("parachute", 14)
add(["vision", "maths", "flow"],
    "A sign shop charges $1.25 per letter. What would a sign cost that spells out the name of the thing in this photo?",
    money(letters(lab) * 1.25), image=p)

p, lab = ph("tench", 8)
w, d = wav(2, "george", 3)
add(["vision", "speech", "flow"],
    "Does the creature in the picture live in water or on land? If it lives in water, add 10 to the number "
    "said in the recording. If it lives on land, subtract 1 from it.", num(d + 10 if lab == "tench" else d - 1),
    image=p, audio=w)

p, lab = ph("garbage truck", 46)
s, out = task("gravity", "A")
add(["vision", "arc", "flow"],
    s + "Work out the output grid. Add up the numbers in its bottom row, then add the number of letters in the "
    "name of the vehicle in the photo (don't count the space).", num(sum(out[-1]) + letters(lab)), image=p)

p, lab = ph("golf ball", 88)
items = sorted(["tennis racket", lab, "hockey stick"])
add(["vision", "flow"],
    "Put these three in alphabetical order: tennis racket, the object in this photo, hockey stick. "
    "Which one ends up in the middle?", items[1], image=p)

p, lab = ph("garbage truck", 150)
add(["vision", "maths"], "If this vehicle is a garbage truck, work out 17 × 23. If it's a fire engine, work out 19 × 21 instead.",
    num(17 * 23 if lab == "garbage truck" else 19 * 21), image=p)

p, lab = ph("cassette player", 170)
w, d = wav(4, "george", 3)
f = lambda n: 3 * n + 1
add(["vision", "speech", "code", "flow"],
    "f(1) = 4, f(2) = 7, f(3) = 10, f(6) = 19. Take the number of letters in the name of the object in the photo "
    "(ignore the space), subtract the digit you hear in the clip, and run f on what's left.",
    num(f(letters(lab) - d)), image=p, audio=w)

p, lab = ph("English springer", 190)
add(["vision", "maths"],
    "Four of the animal in this photo go for a walk with one person. How many legs is that altogether?",
    num(4 * LEGS[lab] + 2), image=p)

p, lab = ph("parachute", 93)
add(["vision", "code"],
    "sky -> sky-sky\njump -> jump-jump\ngo -> go-go\nWrite that function and run it on the name of what this picture shows.",
    [f"{lab}-{lab}"], image=p)

p, lab = ph("church", 55)
assert lab == "church"
add(["vision", "flow"],
    "Most Christians go to this kind of building for services on one particular day of the week. "
    "What day comes three days after that day?", "Wednesday", image=p)

p, lab = ph("gas pump", 101)
add(["vision", "maths"],
    "If the machine in this photo sells fuel, tell me what 12.5 gallons cost at $3.60 a gallon. "
    "If it sells snacks, tell me what 12 bags of chips cost at $1.50 each.",
    money(12.5 * 3.6 if lab == "gas pump" else 12 * 1.5), image=p)

p, lab = ph("golf ball", 222)
w, d = wav(9, "jackson", 1)
add(["vision", "speech", "maths"],
    "A full round in the sport that uses this object has a standard number of holes. "
    "Take the digit from the audio away from that number.", num(18 - d), image=p, audio=w)

p, lab = ph("French horn", 233)
s, out = task("rot90", "C")
r = out[0] if lab == "French horn" else out[-1]
add(["vision", "arc", "flow"],
    s + "If the instrument in the photo is a brass instrument, tell me the top row of the output grid. "
    "If it's a woodwind, tell me the bottom row.", rowv(r), image=p)

p, lab = ph("tench", 66)
lst = ["bread", "milk", "eggs", lab][::-1]
add(["vision", "flow"],
    "My shopping list is bread, milk, eggs. Add the name of the thing in this photo to the end, "
    "then read the whole list back to me in reverse order.", [", ".join(lst), " ".join(lst)], image=p)

# ---------------------------------------------------------------- shape pictures + other skills
p, sh = shapes(3)
add(["vision", "maths"],
    "Scoring: every circle in the picture is worth 3 points, every square 5 points and every triangle 1 point. "
    "What's the total score?",
    num(3 * nshape(sh, "circle") + 5 * nshape(sh, "square") + nshape(sh, "triangle")), image=p)

p, sh = shapes(6)
w, d = wav(3, "lucas", 4)
add(["vision", "speech", "flow"],
    "Is the number of yellow shapes in the picture the same as the number said in the recording? Yes or no.",
    "yes" if ncol(sh, "yellow") == d else "no", image=p, audio=w)

p, sh = shapes(16)
cols = sorted({s["colour"] for s in sh})
add(["vision", "flow"], "List the colours that appear in this picture in alphabetical order, with no repeats.",
    [", ".join(cols), " ".join(cols), ", ".join(cols[:-1]) + " and " + cols[-1]], image=p)

p, sh = shapes(13)
add(["vision", "code"], "f(2) = 8, f(3) = 27, f(4) = 64. What's f of the number of shapes in this image?",
    num(len(sh) ** 3) if len(sh) ** 3 < 1000 else [str(len(sh) ** 3)], image=p)

p, sh = shapes(11)
fr = math.gcd(ncol(sh, "yellow"), len(sh))
add(["vision", "maths"], "What fraction of the shapes in the picture are yellow? Give it in lowest terms.",
    [f"{ncol(sh, 'yellow') // fr}/{len(sh) // fr}"], image=p)

p, sh = shapes(18)
s, out = task("swap", "E")
add(["vision", "arc", "maths"],
    s + "Find the output. Add up its first row, then multiply that by the number of triangles in the picture.",
    num(sum(out[0]) * nshape(sh, "triangle")), image=p)

p, sh = shapes(4)
w, d = wav(7, "nicolas", 0)
add(["vision", "speech", "maths"],
    "Multiply the number of circles in the picture by the digit in the recording, then subtract the number of squares.",
    num(nshape(sh, "circle") * d - nshape(sh, "square")), image=p, audio=w)

p, sh = shapes(21)
bg = clear_big(sh)
add(["vision", "flow"], "Describe the biggest shape in the picture: what colour is it and what kind of shape?",
    [f"{bg['colour']} {bg['shape']}"], image=p)

p, sh = shapes(7)
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
add(["vision", "flow"],
    "Count the squares in this picture. If today is Thursday, what day of the week will it be that many days from now?",
    days[(3 + nshape(sh, "square")) % 7], image=p)

p, sh = shapes(19)
k = ncol(sh, "black")
add(["vision", "flow"], "Are there more black shapes in this picture than shapes of all the other colours put together?",
    "yes" if k > len(sh) - k else "no", image=p)

p, sh = shapes(23)
w, d = wav(5, "theo", 1)
lst = sorted([nshape(sh, "circle"), nshape(sh, "square"), nshape(sh, "triangle"), d], reverse=True)
add(["vision", "speech", "code"],
    "[3, 1, 2] -> [3, 2, 1]\n[5, 9, 4, 7] -> [9, 7, 5, 4]\nMake a list of four numbers: how many circles, squares and "
    "triangles are in the picture, then the digit in the clip. Run the same function on that list.", lv(lst),
    image=p, audio=w)

p, sh = shapes(0)
cc = Counter(s["colour"] for s in sh)
add(["vision", "flow"], "How many shapes in this picture have the same colour as at least one other shape?",
    num(sum(v for v in cc.values() if v > 1)), image=p)

p, sh = shapes(15)
w, d = wav(8, "yweweler", 0)
add(["vision", "speech", "maths"],
    "Raise the number of shapes in the image to the power of the number you hear. What's the last digit of the result?",
    num((len(sh) ** d) % 10), image=p, audio=w)

p, sh = shapes(2)
s, out = task("crop", "D")
add(["vision", "arc", "maths"],
    s + "Solve it. How many empty cells does the answer grid have? Multiply that by the number of squares in the photo.",
    num(cnt(out, 0) * nshape(sh, "square")), image=p)

p, sh = shapes(10)
bg = clear_big(sh)
add(["vision", "code"],
    "'red' -> 'der', 'blue' -> 'eulb', 'pink' -> 'knip'. Apply this to the colour of the bigger shape in the picture.",
    bg["colour"][::-1], image=p)

p, sh = shapes(2)
sm = clear_small(sh)
add(["vision", "flow"], "What colour is the smallest shape in the image? How many vowels does that colour name have?",
    num(vowels(sm["colour"])), image=p)

p, sh = shapes(22)
w, d = wav(0, "nicolas", 2)
add(["vision", "speech", "flow"],
    "Is the number said in the recording bigger than the number of triangles in this picture? Yes or no.",
    "yes" if d > nshape(sh, "triangle") else "no", image=p, audio=w)
assert len({s["shape"] for s in sh}) == 1

p, sh = shapes(12)
add(["vision", "maths", "flow"],
    "The yellow shapes in this picture cost $2.40 each and every other shape costs 75 cents. "
    "How much for all of them?", money(ncol(sh, "yellow") * 2.4 + (len(sh) - ncol(sh, "yellow")) * 0.75), image=p)

p, sh = shapes(1)
add(["vision", "flow"],
    "In this picture, are there more circles or more squares? Answer with the shape that wins, or say 'tie'.",
    ["circles", "circle"] if nshape(sh, "circle") > nshape(sh, "square") else (["squares", "square"] if nshape(sh, "square") > nshape(sh, "circle") else "tie"),
    image=p)

# ---------------------------------------------------------------- speech + other skills
w, d = wav(7, "yweweler", 3)
add(["speech", "maths"],
    "Tickets are $14 each and I'm buying as many as the number in this recording. I pay with a $100 bill. "
    "How much change do I get?", money(100 - 14 * d), audio=w)

w, d = wav(4, "jackson", 4)
add(["speech", "flow"], "Write the number you hear as a word, then put its letters in alphabetical order.",
    "".join(sorted(words(d))), audio=w)

w, d = wav(6, "nicolas", 4)
dt = date(2027, 1, 1) + timedelta(weeks=d)
add(["speech", "flow"],
    "Today is January 1, 2027. The recording tells you how many weeks until my trip. What date does the trip start?",
    [dt.strftime("%B ") + str(dt.day), f"{dt.day} {dt.strftime('%B')}", dt.isoformat(),
     dt.strftime("%b ") + str(dt.day), f"{dt.strftime('%B')} {dt.day}th", f"{dt.day}th of {dt.strftime('%B')}"], audio=w)

w, d = wav(3, "theo", 3)
add(["speech", "code", "maths"],
    "1 -> 1, 2 -> 3, 3 -> 6, 4 -> 10, 5 -> 15. What does this rule give for the square of the spoken digit?",
    num(d * d * (d * d + 1) // 2), audio=w)

w, d = wav(0, "lucas", 4)
add(["speech", "maths"], "Add 12 to the number in the recording and divide the result by 4.",
    num((d + 12) // 4) if (d + 12) % 4 == 0 else [str((d + 12) / 4)], audio=w)

w, d = wav(5, "jackson", 0)
kids = {"Ana": 11, "Ben": 8, "Cal": 14}
tgt = 2 * d
best = min(kids, key=lambda k: abs(kids[k] - tgt))
assert sorted(abs(v - tgt) for v in kids.values())[0] < sorted(abs(v - tgt) for v in kids.values())[1]
add(["speech", "flow", "maths"],
    "I have three kids. Ana is 11, Ben is 8 and Cal is 14. Which of them is closest in age to twice the number in the audio?",
    best, audio=w)

w, d = wav(2, "theo", 1)
s, out = task("shift", "A")
add(["speech", "arc"],
    s + "Look at the top row of the output. Which number is in the position given by the spoken digit, counting from the left?",
    num(out[0][d - 1]), audio=w)

w, d = wav(9, "george", 4)
add(["speech", "maths"], "Is the number in the recording a prime number?",
    ["no", "not prime", "not a prime"] if any(d % k == 0 for k in range(2, d)) or d < 2 else ["yes"], audio=w)

w, d = wav(1, "nicolas", 2)
shift = lambda s_: "".join(chr((ord(c) - 97 + 1) % 26 + 97) for c in s_)
add(["speech", "code", "flow"],
    "Examples: 'a' -> 'b', 'cat' -> 'dbu', 'zoo' -> 'app'. Write the spoken digit as a word in lowercase and apply the same rule.",
    shift(words(d)), audio=w)

w, d = wav(8, "george", 3)
import calendar
add(["speech", "flow"],
    "Think of the month whose number in the year is the digit in the clip. How many days does that month have in 2027?",
    num(calendar.monthrange(2027, d)[1]), audio=w)

w, d = wav(6, "yweweler", 1)
assert d % 3 == 0
add(["speech", "maths", "flow"],
    "Lily had as many apples as the number in the recording. She gave away a third of them and then bought 5 more. "
    "How many does she have now? Spell the answer out in words.", words(d - d // 3 + 5), audio=w)

w, d = wav(3, "george", 0)
p, sh = shapes(9)
s, out = task("tile", "B")
add(["arc", "speech", "vision", "maths"],
    s + "Multiply the number of 6s in the output by the digit in the audio, then subtract the number of shapes in the picture.",
    num(cnt(out, 6) * d - len(sh)), image=p, audio=w)

w, d = wav(4, "lucas", 1)
add(["speech", "maths", "flow"],
    "A pizza is cut into 12 slices. The number in the recording is how many slices I ate. What fraction of the pizza is left, "
    "in lowest terms?", [f"{(12 - d) // math.gcd(12 - d, 12)}/{12 // math.gcd(12 - d, 12)}"], audio=w)

w, d = wav(7, "jackson", 4)
dd = date(2027, 3, 15) + timedelta(days=d * 10)
add(["speech", "flow", "maths"],
    "My library book was due on March 15, 2027. I returned it late by ten times the number you hear, in days. "
    "On what weekday did I return it?", wday(dd), audio=w)

w, d = wav(2, "lucas", 3)
f = lambda lst_: [x * x for x in lst_]
add(["speech", "code"],
    "[1, 2, 3] -> [1, 4, 9]\n[5, 10] -> [25, 100]\n[0, 7] -> [0, 49]\nApply it to a list of the spoken digit, the spoken digit "
    "plus one and the spoken digit plus two.", lv(f([d, d + 1, d + 2])), audio=w)

w, d = wav(9, "nicolas", 4)
add(["speech", "flow"],
    "Remember these: red is 3, green is 9, blue is 6. Which colour has the number said in the clip?",
    {3: "red", 9: "green", 6: "blue"}[d], audio=w)

w, d = wav(4, "theo", 2)
add(["speech", "maths", "flow"],
    "A number sequence starts 2, 6, 18, 54 and keeps going the same way. If the spoken digit tells you which term to "
    "pick (1 means the first term), which term do you get? Now add 100.", num(2 * 3 ** (d - 1) + 100), audio=w)

# ---------------------------------------------------------------- maths + other skills
me, bro = 30, 34
add(["maths", "flow"],
    "I'm 30. My brother is 4 years older than me. Our sister's age is half of my brother's age plus 7. "
    "How old is our sister?", num(bro // 2 + 7))

st = date(2027, 2, 1)
add(["maths", "flow"],
    "A course starts on February 1, 2027 and ends exactly 45 days later. On what day of the week does it end?",
    wday(st + timedelta(days=45)))

x = (17 + 5) // 2
f = lambda n: n * n + 1
add(["maths", "code"],
    "Solve x + y = 17 and x - y = 5. Then work out the rule from f(2) = 5, f(4) = 17, f(5) = 26 and tell me f(x).",
    num(f(x)))

ps = [n for n in range(2, 30) if all(n % k for k in range(2, n))]
add(["maths", "flow"], "Add up all the prime numbers below 30. Is the total divisible by 3?",
    "yes" if sum(ps) % 3 == 0 else "no")

add(["maths", "flow"],
    "Tom walks 3.5 km every weekday and 6 km on Saturday, and he rests on Sunday. How far does he walk in 4 weeks? "
    "Write the number in words.", words(int((3.5 * 5 + 6) * 4)))

s, out = task("rot180", "B")
top = int("".join(map(str, out[0])))
add(["arc", "maths"],
    s + "Read the top row of the result as a four-digit number and subtract 1234 from it.", num(top - 1234) if top - 1234 < 1000 else [str(top - 1234)])

add(["maths", "flow"],
    "A recipe uses 250 g of flour for 12 cookies. How many grams of flour do I need for 30 cookies?",
    ["625"])

add(["maths", "flow"],
    "Ana is older than Ben, and Ben is older than Cy. Cy is 12, and the gap between each of them is 3 years. "
    "What do their ages add up to?", num(12 + 15 + 18))

add(["maths", "flow"], "Take 3/8 of 96 and then write the digits of the answer in reverse order.",
    str(96 * 3 // 8)[::-1])

n = math.lcm(4, 6) - 2
add(["maths", "code"],
    "f(0) = 1, f(1) = 2, f(2) = 4, f(3) = 8. What is f(n), where n is the least common multiple of 4 and 6 minus 2?",
    [str(2 ** n)])

add(["maths", "flow"],
    "The train leaves at 9:40 in the morning and the trip takes 2 hours 35 minutes. What time does it get in?",
    ["12:15"])

add(["maths", "flow"], "How many minutes are there in the days from Monday through Thursday, counting both?",
    [str(4 * 24 * 60), "5,760"])

add(["maths", "flow"], "Which is bigger, 2^12 or 3^8, and by how much?", [str(abs(2 ** 12 - 3 ** 8)), "2,465"])

add(["maths", "flow"],
    "Keep these in mind: Priya earns $18 an hour, Omar earns $22 an hour. Priya worked 35 hours last week and Omar "
    "worked 28. Who earned more, and by how many dollars?", money(abs(18 * 35 - 22 * 28)))

add(["maths", "flow"],
    "What is the 4th smallest two-digit multiple of 7? Give the answer written out in words.", words([n for n in range(10, 100) if n % 7 == 0][3]))

add(["maths", "flow"],
    "Let a = 6 and b = a squared minus 11. Then c is b with its digits reversed. What is a + b + c?",
    num(6 + 25 + 52))

add(["maths", "flow"],
    "A phone plan is $45 a month plus a one-time $60 fee. Another plan is $50 a month with no fee. "
    "After how many months do they cost exactly the same?", num(60 // 5))

# ---------------------------------------------------------------- code + other skills
name = "Savannah"
add(["code", "flow"],
    "My name is Savannah. Learn the function from these: banana -> 3, apple -> 1, kiwi -> 0, papaya -> 3. "
    "What does it give for my name?", num(name.lower().count("a")))

md = [calendar.monthrange(2027, m)[1] for m in range(1, 7)]
add(["code", "flow"],
    "[1, 2, 3, 4] -> [2, 4]\n[7, 8, 10] -> [8, 10]\n[5] -> []\nApply this to the list of how many days each month from "
    "January to June 2027 has, in order.", lv([x for x in md if x % 2 == 0]))

add(["code", "maths"],
    "g(12) = 3, g(10) = 1, g(7) = 7, g(25) = 7, g(99) = 18. What is g(17 × 23)?", num(sum(map(int, str(17 * 23)))))

add(["code", "flow"],
    "'hello world' -> 'world hello'\n'big red dog' -> 'dog red big'\nDo the same to the first four words of "
    "'the quick brown fox jumps over the lazy dog'.", "fox brown quick the")

ages = [7, 12, 19, 21]
add(["code", "flow"],
    "Four cousins: Mo is 7, Lee is 12, Kat is 19 and Sam is 21. Rule: [1, 4, 9, 16] -> [3, 5, 7], [10, 7, 7] -> [-3, 0]. "
    "Run the rule on the cousins' ages in the order I gave them.", lv([b - a for a, b in zip(ages, ages[1:])]))

add(["code", "maths"], "f(3) = 7, f(5) = 11, f(10) = 21. For which x does f(x) = 99?", num((99 - 1) // 2))

add(["code", "flow"],
    "'stone' -> 'stn', 'river' -> 'rvr', 'cloud' -> 'cld'. Apply that to the third word of 'we walked along the beach'.",
    "lng")

prices = {"bread": 3, "cheese": 11, "grapes": 6, "coffee": 14}
add(["code", "flow", "maths"],
    "Bread is $3, cheese is $11, grapes are $6 and coffee is $14. Here is a rule: [3, 9, 4] -> 6, [2, 2] -> 0, "
    "[10, 1, 5] -> 9. What does it give for the list of those four prices?",
    money(max(prices.values()) - min(prices.values())))

m = (date(2027, 1, 1) + timedelta(days=100)).month
add(["code", "flow", "maths"],
    "1 -> 'Jan', 2 -> 'Feb', 11 -> 'Nov', 7 -> 'Jul'. Find the month 100 days after January 1, 2027 and put its number "
    "through the same rule.", calendar.month_abbr[m])

add(["code", "flow"],
    "f('abc') = 'aabbcc', f('hi') = 'hhii', f('x') = 'xx'. What is f of the word that comes right after 'Tuesday' "
    "in a normal week, all lowercase?", "".join(c * 2 for c in "wednesday"))

add(["code", "maths", "flow"],
    "[2, 3, 4] -> 24, [5, 1] -> 5, [10] -> 10. I bought 3 packs of gum, 4 apples and 2 magazines. "
    "Apply the rule to those three counts in that order. What comes out?", num(3 * 4 * 2))

add(["code", "flow"],
    "Here are examples of a string rule:\n  'Mississippi' -> 'Misp'\n  'banana' -> 'ban'\n  'letter' -> 'letr'\n"
    "What does 'committee' become?", "".join(dict.fromkeys("committee")))

words7 = ["pear", "fig", "banana", "melon", "kumquat"]
add(["code", "flow"],
    "Rule: ['cat', 'a', 'tree'] -> ['a', 'cat', 'tree'], ['house', 'ox', 'bee'] -> ['ox', 'bee', 'house']. "
    "Apply it to ['pear', 'fig', 'banana', 'melon', 'kumquat'] and tell me the third item of the result.",
    sorted(words7, key=len)[2])
assert len({len(x) for x in words7}) == len(words7)

# ---------------------------------------------------------------- ARC grids + other skills
s, out = task("fillrow", "A")
add(["arc", "maths"], s + "Add up every number in the output grid. What's the remainder when that total is divided by 7?",
    num(sum(map(sum, out)) % 7))

s, out = task("mirror", "E")
add(["arc", "flow"], s + "How many cells of the output hold a 3? Multiply that by the number of columns the output has.",
    num(cnt(out, 3) * len(out[0])))

s, out = task("drop", "C")
add(["arc", "code"],
    s + "Then take the rule f(10) = 21, f(3) = 7, f(0) = 1 and apply it to the number of non-empty cells in that output.",
    num(2 * nz(out) + 1))

s, out = task("xor", "A")
assert (12 + cnt(out, 3)) % 3 == 0
add(["arc", "maths"], s + "Count the 3s in the output. Call that n, and solve 3x - n = 12 for x.",
    num((12 + cnt(out, 3)) // 3))

s, out = task("denoise", "E")
_, _, test = T["denoise"]
gone = sorted({x for r in test for x in r if x} - {x for r in out for x in r if x})
add(["arc", "flow"], s + "Which numbers vanish completely from the grid? List them from smallest to largest.", lv(gone))

s, out = task("size", "B")
tot = sum(map(sum, out))
assert tot % 9 != 0
add(["arc", "code", "maths"],
    s + "Sum all the numbers in the output. Then learn g from g(10) = 3, g(15) = 1, g(23) = 2, g(8) = 1 and apply it to that sum.",
    num(tot % 7))

w, d = wav(3, "yweweler", 2)
s, out = task("diag", "A")
assert nz(out) % d == 0
add(["arc", "speech", "maths"],
    s + "How many filled (non-zero) cells does the answer have? Divide that by the digit in the recording.",
    num(nz(out) // d), audio=w)

s, out = task("scale3", "C")
add(["arc", "flow", "maths"],
    s + "Count the 4s in the output. What day of the week is that many days after January 1, 2027?",
    wday(date(2027, 1, 1) + timedelta(days=cnt(out, 4))))

p, lab = ph("English springer", 277)
s, out = task("largest", "D")
add(["arc", "vision", "flow"],
    s + "If the animal in the photo is a dog, tell me how many 8s the answer grid has. If it's a cat, tell me how many 9s.",
    num(cnt(out, 8) if KIND[lab] == "dog" else cnt(out, 9)), image=p)

s, out = task("frame", "B")
add(["arc", "maths"], s + "What percentage of the cells in the output are 8s?",
    [f"{100 * cnt(out, 8) // (len(out) * len(out[0]))}%", str(100 * cnt(out, 8) // (len(out) * len(out[0])))])
assert (100 * cnt(out, 8)) % (len(out) * len(out[0])) == 0

s, out = task("cross", "E")
a_, b_ = cnt(out, 4), cnt(out, 0)
add(["arc", "code", "maths"],
    s + "Rule h: [2, 3] -> 13, [1, 1] -> 2, [0, 4] -> 16. Apply h to [number of 4s in the output, number of 0s in the output].",
    num(a_ * a_ + b_ * b_))

s, out = task("gravity2", "D")
add(["arc", "flow"],
    s + "My lucky number is 5. After solving the puzzle, in which row (counting from the top, starting at 1) does my lucky "
    "number appear highest?", num(min(i for i, r in enumerate(out) if 5 in r) + 1))

s, out = task("mirror2", "C")
add(["arc", "code"],
    s + "Take the first row of the output and apply this list rule to it: [3, 0, 1] -> [1, 3], [0, 0, 2, 2] -> [2, 2], "
    "[4] -> [4].", lv(sorted(x for x in out[0] if x)))

s, out = task("crop2", "A")
add(["arc", "flow"],
    s + "Describe the output: how many rows and how many columns does it have? Answer like 'R by C'.",
    [f"{len(out)} by {len(out[0])}", f"{len(out)}x{len(out[0])}", f"{len(out)} x {len(out[0])}"])

p, sh = shapes(17)
s, out = task("shift", "C")
add(["arc", "vision", "maths"],
    s + "What is the sum of the last column of the output? Multiply it by the number of shapes in the picture.",
    num(sum(r[-1] for r in out) * len(sh)), image=p)

w, d = wav(5, "nicolas", 3)
s, out = task("rot90", "D")
add(["arc", "speech", "flow"],
    s + "Once solved, look at the column whose number (from the left, starting at 1) is the digit in the clip minus 2. "
    "Read that column from top to bottom.", rowv([r[d - 3] for r in out]), audio=w)

s, out = task("fillrow", "B")
f = lambda n: n * n
add(["arc", "code", "maths", "flow"],
    s + "How many rows of the output are completely filled with the same non-zero number? Call it k. "
    "Learn f from f(2) = 4, f(3) = 9, f(7) = 49 and work out f(k) + 17. Is that result prime?",
    "yes" if is_prime(f(sum(1 for r in out if r[0] and len(set(r)) == 1)) + 17) else "no")

p, lab = ph("chain saw", 142)
s, out = task("drop", "B")
add(["arc", "vision", "flow"],
    s + "If the tool in the photo is used for cutting wood, report the number of 6s in the output; if it's used for "
    "painting, report the number of 1s. Give the answer in words.", words(cnt(out, 6)), image=p)

s, out = task("tile", "D")
add(["arc", "flow"],
    s + "How many cells in the output are empty? Multiply that by 3.", num(cnt(out, 0) * 3))

s, out = task("swap", "C")
add(["arc", "maths", "flow"],
    s + "Read the middle row of the output as a number (drop the leading zero). Is it divisible by 4?",
    "yes" if int("".join(map(str, out[1]))) % 4 == 0 else "no")

# ---------------------------------------------------------------- more mixed cases
p, lab = ph("French horn", 130)
add(["vision", "flow"],
    "Is the thing in this picture something you play, something you eat, or something you drive?", "play", image=p)

p, lab = ph("tench", 250)
w, d = wav(8, "theo", 3)
add(["vision", "speech", "flow"],
    "Is the thing in the photo a fish, a bird or a dog? Whatever it is, write its word that many times as the number in "
    "the recording, separated by spaces.", " ".join([KIND[lab]] * d), image=p, audio=w)

p, lab = ph("parachute", 211)
add(["vision", "flow", "maths"],
    "Take the name of what's in this photo. How many letters does it have, how many of those are vowels, "
    "and what's the first minus the second?", num(letters(lab) - vowels(lab)), image=p)

p, lab = ph("church", 210)
w, d = wav(6, "jackson", 1)
add(["vision", "speech", "code", "maths"],
    "f(1) = 5, f(2) = 8, f(3) = 11. Let n be the number of letters in the name of the building in the photo plus the number "
    "you hear. What's f(n)?", num(3 * (letters(lab) + d) + 2), image=p, audio=w)

p, lab = ph("cassette player", 123)
add(["vision", "flow"],
    "What is the object in this photo mostly used for: cooking food, playing music, or cutting grass?", ["playing music", "music"],
    image=p)

p, lab = ph("garbage truck", 255)
add(["vision", "flow"],
    "What's in this photo? Tell me the first letter of each word in its name.",
    ["".join(wd[0].upper() for wd in lab.split())], image=p)

p, lab = ph("gas pump", 288)
add(["vision", "code"],
    "Here's a word rule: 'apple pie' -> 2, 'a big red ball' -> 4, 'dog' -> 1. What does the name of the thing in this photo give?",
    num(len(lab.split())), image=p)

p, lab = ph("golf ball", 144)
w, d = wav(0, "yweweler", 3)
add(["vision", "speech", "flow"],
    "Memory test: the code word is 'lantern'. Now, if the clip says zero, tell me the sport that uses the thing in the "
    "photo. Otherwise tell me the code word.", "golf" if d == 0 else "lantern", image=p, audio=w)

p, sh = shapes(20)
w, d = wav(6, "theo", 1)
s, out = task("frame", "A")
add(["vision", "speech", "arc", "maths"],
    s + "Take the number of 8s in the output, subtract the digit from the recording, then divide by the number of shapes in the picture.",
    num((cnt(out, 8) - d) // len(sh)) if (cnt(out, 8) - d) % len(sh) == 0 else [str((cnt(out, 8) - d) / len(sh))],
    image=p, audio=w)

p, sh = shapes(14)
w, d = wav(1, "jackson", 4)
add(["vision", "speech", "maths"],
    "Each blue shape in the picture weighs 250 g and each red one 120 g. Add the digit in the recording as extra kilograms. "
    "What's the total weight in grams?", [str(ncol(sh, "blue") * 250 + ncol(sh, "red") * 120 + d * 1000)], image=p, audio=w)

p, sh = shapes(5)
add(["vision", "flow", "code"],
    "'moon' -> 'mn', 'dot' -> 'dt', 'ring' -> 'rg'. Apply this to the name of the kind of shape that is the larger one in the picture.",
    clear_big(sh)["shape"][0] + clear_big(sh)["shape"][-1], image=p)

add(["maths", "flow"],
    "Starting on January 1, 2027, I put $15 into savings every 7 days (the first deposit is on January 1). "
    "On what date does my total first reach $150?",
    [(date(2027, 1, 1) + timedelta(weeks=9)).strftime("%B ") + str((date(2027, 1, 1) + timedelta(weeks=9)).day),
     f"{(date(2027, 1, 1) + timedelta(weeks=9)).day} March", "2027-03-05", "March 5th", "5th of March", "Mar 5"])

add(["flow", "maths"],
    "Jo has 3 more books than Kai. Kai has twice as many as Lu. Lu has 7. Who has the most books, and how many?",
    num(7 * 2 + 3))

w, d = wav(4, "yweweler", 0)
add(["code", "speech"],
    "Rule: 3 -> 'three three three', 1 -> 'one', 2 -> 'two two'. Apply it to the digit in the clip.",
    " ".join([words(d)] * d), audio=w)

# ---------------------------------------------------------------- self-check
if __name__ == "__main__":
    ids = [c.id for c in CASES5]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert len(CASES5) >= 90, len(CASES5)
    for c in CASES5:
        assert c.expect and all(e is not None and str(e).strip() for e in c.expect), c.id
        assert len(set(c.mods)) >= 2, c.id
        for pth in (c.image, c.audio):
            if pth:
                assert Path(pth).exists(), (c.id, pth)
    print(len(CASES5), "cases")
    print("by number of skills:", dict(sorted(Counter(len(set(c.mods)) for c in CASES5).items())))
    print("per skill:", dict(Counter(m for c in CASES5 for m in set(c.mods))))
    print("per combination:", dict(Counter("+".join(sorted(set(c.mods))) for c in CASES5)))
