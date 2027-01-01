"""Blind held-out cross-module cases, set 4 (ids u1..).

Written from ws/cases.py only, without looking at the workspace code, its modules or any system
output. Every expected answer is computed here from ground truth: the Imagenette folder label, the
shape pictures' JSON, the digit in the recording's file name, the grid rules defined in this file,
and plain Python arithmetic.
"""
import math
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

from ws.cases import C, photo, shapes, wav, letters, vowels, words, gdemo, grid_text, json_grid, cnt, nz, AREA

CASES4 = []


def add(*a, **k):
    CASES4.append(C(*a, **k))


# ---------------------------------------------------------------- answer helpers
def N(n):
    """A whole number as digits and as words (with and without 'and' above 100)."""
    out = [str(n)]
    if isinstance(n, int) and 0 <= n < 1000:
        w = words(n)
        out.append(w)
        if " and " in w:
            out.append(w.replace(" and ", " "))
        if "-" in w:
            out.append(w.replace("-", " "))
    return out


def money(x):
    x = Fraction(x)
    if x.denominator == 1:
        v = int(x)
        return [f"${v}", f"{v}", f"${v}.00", f"{v}.00", f"{v:,}", f"${v:,}"]
    s = f"{float(x):.2f}"
    out = [f"${s}", s]
    if s.endswith("0"):
        out.append(s[:-1])
    return out


def wd(d):
    return [d.strftime("%A")]


def dstr(d):
    m = d.strftime("%B")
    return [f"{m} {d.day}", f"{d.day} {m}", d.isoformat(), f"{d.month}/{d.day}/{d.year}"]


def seq(items):
    items = [str(i) for i in items]
    out = [", ".join(items), " ".join(items)]
    if len(items) > 1:
        out.append(", ".join(items[:-1]) + " and " + items[-1])
        out.append(", ".join(items[:-1]) + ", and " + items[-1])
    out.append("[" + ", ".join(items) + "]")
    return out


def clock(h, m):
    h12 = h % 12 or 12
    ap = "am" if h < 12 else "pm"
    return [f"{h:02d}:{m:02d}", f"{h}:{m:02d}", f"{h12}:{m:02d} {ap}", f"{h12}:{m:02d}{ap}",
            f"{h12}:{m:02d} {ap[0]}.m."]


def isprime(n):
    return n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1))


def next_prime(n):
    n += 1
    while not isprime(n):
        n += 1
    return n


def noletters(s):
    return letters(s)


def area(s):
    return AREA[s["shape"]] * s["size"] ** 2


def big(sh):
    """Biggest shape, only if it is clearly bigger (by area) than the runner-up."""
    a = sorted(sh, key=area, reverse=True)
    assert area(a[0]) >= 1.3 * area(a[1]), "biggest shape is not clear"
    return a[0]


def small(sh):
    a = sorted(sh, key=area)
    assert area(a[1]) >= 1.3 * area(a[0]), "smallest shape is not clear"
    return a[0]


def ncol(sh, c):
    return sum(s["colour"] == c for s in sh)


def nshape(sh, k):
    return sum(s["shape"] == k for s in sh)


SIDES = {"circle": 0, "triangle": 3, "square": 4}


# ---------------------------------------------------------------- grid rules (defined here)
def rot_cw(g):
    return [list(r) for r in zip(*g[::-1])]


def gravity(g):
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for c in range(w):
        col = [g[r][c] for r in range(h) if g[r][c] != 0]
        for i, v in enumerate(reversed(col)):
            out[h - 1 - i][c] = v
    return out


def swap(a, b):
    return lambda g: [[b if x == a else a if x == b else x for x in r] for r in g]


def crop(g):
    rows = [i for i, r in enumerate(g) if any(r)]
    cols = [j for j in range(len(g[0])) if any(r[j] for r in g)]
    return [list(g[i][cols[0]:cols[-1] + 1]) for i in range(rows[0], rows[-1] + 1)]


def mirror(g):
    return [list(r) + list(r[::-1]) for r in g]


def tile(g):
    return [list(r) + list(r) for r in g] + [list(r) + list(r) for r in g]


def invert(c):
    return lambda g: [[c if x == 0 else 0 for x in r] for r in g]


def shift_right(g):
    return [[r[-1]] + list(r[:-1]) for r in g]


def majority(g):
    vals = [x for r in g for x in r if x]
    counts = {v: vals.count(v) for v in set(vals)}
    top = sorted(counts.values(), reverse=True)
    assert len(top) == 1 or top[0] > top[1], "majority colour is tied"
    m = max(counts, key=counts.get)
    return [[m if x else 0 for x in r] for r in g]


def border8(g):
    h, w = len(g), len(g[0])
    return [[8 if i in (0, h - 1) or j in (0, w - 1) else g[i][j] for j in range(w)] for i in range(h)]


def fillrow(g):
    out = []
    for r in g:
        vs = {x for x in r if x}
        assert len(vs) <= 1
        out.append([vs.pop()] * len(r) if vs else [0] * len(r))
    return out


def xor_halves(g):
    return [[3 if (bool(r[j]) != bool(r[j + 4])) else 0 for j in range(3)] for r in g]


def extend_right(g):
    out = []
    for r in g:
        row, cur = [], 0
        for x in r:
            if x:
                assert cur == 0, "two colours in one row"
                cur = x
            row.append(cur)
        out.append(row)
    return out


T = {}


def task(name, f, demos, test):
    T[name] = ([(d, f(d)) for d in demos], test, f(test))


task("rot", rot_cw,
     [[[1, 0, 0], [2, 0, 0], [3, 0, 0]], [[0, 4, 4], [0, 0, 5], [0, 0, 0]], [[6, 0], [0, 0], [0, 7]]],
     [[1, 2, 0, 0], [0, 3, 0, 4]])
task("grav", gravity,
     [[[1, 0, 2], [0, 0, 0], [0, 3, 0]], [[4, 4, 0], [0, 0, 0], [0, 0, 5], [0, 0, 0]]],
     [[2, 0, 1, 0], [0, 6, 0, 0], [3, 0, 0, 7], [0, 0, 0, 0]])
task("swap", swap(1, 2),
     [[[1, 2, 0], [0, 1, 3]], [[2, 2, 1], [3, 0, 0]], [[0, 1], [2, 0]]],
     [[1, 1, 2], [0, 3, 2], [2, 0, 1]])
task("crop", crop,
     [[[0, 0, 0, 0], [0, 2, 1, 0], [0, 0, 2, 0], [0, 0, 0, 0]],
      [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 3, 3, 0], [0, 0, 0, 0, 0]]],
     [[0, 0, 0, 0, 0], [0, 1, 0, 1, 0], [0, 1, 1, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]])
task("mirror", mirror,
     [[[1, 2], [0, 3]], [[4, 0, 0], [0, 5, 0]]],
     [[6, 0, 2], [0, 0, 1], [3, 3, 0]])
task("tile", tile,
     [[[1, 0], [0, 2]], [[3, 0, 4]]],
     [[3, 0], [5, 3], [0, 0]])
task("inv4", invert(4),
     [[[1, 0], [0, 0]], [[2, 2, 0], [0, 7, 0]], [[0, 0, 0], [5, 0, 9]]],
     [[0, 3, 0, 0], [6, 0, 0, 1], [0, 0, 0, 0]])
task("shift", shift_right,
     [[[1, 2, 3], [0, 0, 4]], [[5, 0, 0, 0], [0, 6, 0, 7]]],
     [[2, 0, 0, 2], [0, 2, 8, 0], [1, 0, 0, 0]])
task("major", majority,
     [[[1, 1, 2], [0, 1, 0]], [[3, 0, 4], [4, 0, 4], [0, 0, 3]], [[5, 6, 6], [6, 0, 0]]],
     [[7, 2, 0, 2], [0, 2, 7, 0], [2, 0, 0, 0]])
task("border", border8,
     [[[0, 0, 0], [0, 1, 0], [0, 0, 0]], [[1, 0, 0, 2], [0, 3, 0, 0], [0, 0, 0, 0], [4, 0, 0, 0]]],
     [[0, 0, 0, 0, 0], [0, 2, 0, 1, 0], [0, 0, 5, 0, 0], [3, 0, 0, 0, 0]])
task("fillrow", fillrow,
     [[[0, 1, 0], [0, 0, 0], [2, 0, 0]], [[0, 0, 0, 3], [0, 0, 0, 0], [0, 4, 0, 0]]],
     [[0, 0, 6, 0, 0], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 6]])
task("xor", xor_halves,
     [[[1, 0, 0, 5, 0, 2, 0], [0, 1, 0, 5, 0, 2, 0], [0, 0, 0, 5, 2, 0, 0]],
      [[1, 1, 0, 5, 1, 1, 0], [0, 0, 1, 5, 2, 0, 0], [0, 0, 0, 5, 0, 0, 0]],
      [[0, 0, 1, 5, 2, 2, 2], [1, 0, 0, 5, 0, 0, 0], [0, 1, 0, 5, 0, 1, 0]]],
     [[1, 0, 1, 5, 0, 2, 2], [0, 0, 0, 5, 2, 0, 0], [1, 1, 0, 5, 0, 1, 0]])
task("extend", extend_right,
     [[[0, 1, 0, 0], [0, 0, 0, 0], [3, 0, 0, 0]], [[0, 0, 2, 0, 0], [0, 0, 0, 0, 4]]],
     [[0, 0, 5, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 7, 0]])


def gshow(name, style=0):
    """Demos + test as text. Styles 0 and 1 come from ws.cases; style 2 is 'Before/After'."""
    dm, t, out = T[name]
    if style in (0, 1):
        return gdemo(dm, t, style), out
    parts = []
    for i, (a, b) in enumerate(dm, 1):
        parts.append(f"Pair {i}, before:\n{grid_text(a)}\nPair {i}, after:\n{grid_text(b)}")
    parts.append("Now this one:\n" + grid_text(t))
    return "\n".join(parts), out


def gsum(g):
    return sum(map(sum, g))


# ================================================================= vision (photos) + others
p, lab = photo("church", 2)
n = letters(lab)
add("u1", "Hi! Could you tell me what's in this photo, count the letters in its name, and then work out which "
          "day of the week falls that many days after 1 January 2027?",
    wd(date(2027, 1, 1) + timedelta(days=n)), ["vision", "flow"], image=p)

p, lab = photo("parachute", 11)
price = letters(lab)
add("u2", "Pretend one of the things in this picture costs a dollar for every letter in its name. I want 8 of "
          "them and the shop gives me 25% off the whole order. What do I pay?",
    money(Fraction(price * 8) * Fraction(3, 4)), ["vision", "maths", "flow"], image=p)

p, lab = photo("parachute", 19)
add("u3", "Here's a word game: 'plane' becomes 'lanep', 'house' becomes 'ouseh', 'tiger' becomes 'igert'. "
          "Write code for that rule and run it on the name of the object in the photo (one word, lower case).",
    lab[1:] + lab[0], ["vision", "code"], image=p)

p, lab = photo("gas pump", 38)
w, d = wav(4, "lucas", 2)
add("u4", "Two attachments. Take the number of letters in what the photo shows (ignore spaces), multiply it by "
          "the digit you hear in the recording, then knock off 5. What's left?",
    N(letters(lab) * d - 5), ["vision", "speech", "flow"], image=p, audio=w)

p, lab = photo("English springer", 55)
text, out = gshow("grav", 0)
add("u5", text + "\nFirst solve the grid puzzle and count how many cells in your output are not 0. The attached "
                 "photo shows a dog breed; add the number of letters in the breed's name (no spaces) to that count.",
    N(nz(out) + letters(lab)), ["arc", "vision", "flow"], image=p)

p, lab = photo("French horn", 66)
ws_ = sorted(["zebra", "apple", lab.lower()])
add("u6", "Put these in alphabetical order: zebra, apple, and whatever object is in this picture. Which one ends up "
          "in the middle?",
    [ws_[1]], ["vision", "flow"], image=p)

p, lab = photo("garbage truck", 83)
add("u7", "Say one vehicle like the one in this photo visits 45 houses an hour. A company runs 3 of them for a "
          "7-hour shift. How many house visits is that in total? Then add the number of letters in the vehicle's "
          "name, not counting the space.",
    N(45 * 3 * 7 + letters(lab)), ["vision", "maths", "flow"], image=p)

p, lab = photo("cassette player", 97)
w, d = wav(7, "theo", 1)
add("u8", "Learn this from the examples: 'hello world' -> 2, 'a b c' -> 3, 'one' -> 1, 'the big red bus' -> 4. "
          "Now apply it to the name of the thing in the picture, and multiply what you get by the number spoken "
          "in the audio clip.",
    N(len(lab.split()) * d), ["vision", "code", "speech", "flow"], image=p, audio=w)

p, lab = photo("English springer", 123)
n = letters(lab)
pf = sorted({q for q in range(2, n + 1) if n % q == 0 and isprime(q)})
add("u9", "What breed of dog is this? Count the letters in the breed's full name, leaving out the space. Then add "
          "up the distinct prime factors of that count.",
    N(sum(pf)), ["vision", "maths", "flow"], image=p)

p, lab = photo("chain saw", 134)
text, out = gshow("swap", 1)
add("u10", text + "\nWork out the output for the test grid. Look at the number in its second row, third column, "
                  "and multiply it by how many letters are in the name of the tool in my photo (skip the space).",
    N(out[1][2] * letters(lab)), ["arc", "vision", "flow"], image=p)

p, lab = photo("golf ball", 150)
names = {"Priya": 5, "Isabella": 8, "Tom": 3}
match = [k for k, v in names.items() if v == letters(lab)]
assert len(match) == 1
add("u11", "My three friends are called Priya, Isabella and Tom. Whose name has exactly as many letters as the "
           "name of the thing in this photo (don't count spaces)?",
    match, ["vision", "flow"], image=p)

p, lab = photo("tench", 171)
w, d = wav(6, "george", 3)
add("u12", "The photo shows a kind of fish and the recording says a single digit. What's the least common multiple "
           "of the number of letters in the fish's name and that digit?",
    N(math.lcm(letters(lab), d)), ["vision", "speech", "maths"], image=p, audio=w)

p, lab = photo("golf ball", 188)
n = letters(lab)
add("u13", "f(1) = 1, f(2) = 3, f(3) = 6, f(4) = 10, f(5) = 15. Figure out f, then run it on the number of letters "
           "in the name of the object in the image (spaces don't count).",
    N(n * (n + 1) // 2), ["vision", "code", "flow"], image=p)

p, lab = photo("gas pump", 205)
add("u14", "what's in this pic? write its name with all the vowels taken out",
    ["".join(c for c in lab if c.lower() not in "aeiou")], ["vision", "flow"], image=p)

p, lab = photo("church", 233)
add("u15", "A wedding will be held in a building like the one in this picture on 14 February 2027. The rehearsal "
           "is as many days earlier as there are letters in the building type's name. On which weekday is the "
           "rehearsal?",
    wd(date(2027, 2, 14) - timedelta(days=letters(lab))), ["vision", "flow"], image=p)

p, lab = photo("French horn", 251)
base = 80 * letters(lab)
add("u16", "Suppose an instrument like this one is priced at $80 for each letter of its name (not counting "
           "spaces). The store takes 15% off, and then adds 5% sales tax to the discounted price. What's the "
           "final price?",
    money(Fraction(base) * Fraction(85, 100) * Fraction(105, 100)), ["vision", "maths", "flow"], image=p)

p, lab = photo("English springer", 290)
w, d = wav(3, "george", 0)
add("u17", "Count the vowels (a, e, i, o, u) in the name of this dog's breed, and multiply by the digit in the "
           "voice recording.",
    N(vowels(lab) * d), ["vision", "speech", "flow"], image=p, audio=w)

p, lab = photo("tench", 290)
add("u18", "Examples of a secret code: 'abc' -> 'bcd', 'hal' -> 'ibm', 'yes' -> 'zft'. Write the function, then "
           "encode the name of the animal in this photo.",
    ["".join(chr((ord(c) - 97 + 1) % 26 + 97) for c in lab.lower())], ["vision", "code"], image=p)

p, lab = photo("garbage truck", 322)
assert letters(lab) != letters("motorcycle")
add("u19", "Which is longer, counting only letters: the name of the vehicle in this photo, or the word "
           "'motorcycle'? Tell me which one.",
    [lab if letters(lab) > letters("motorcycle") else "motorcycle"], ["vision", "flow"], image=p)

p, lab = photo("cassette player", 333)
text, out = gshow("tile", 0)
add("u20", text + "\nSolve it, then count the cells in your output that hold a 3. Multiply that count by the "
                  "number of words in the name of the device in my picture.",
    N(cnt(out, 3) * len(lab.split())), ["arc", "vision", "flow"], image=p)

p, lab = photo("golf ball", 340)
add("u21", "Which sport is the thing in this photo used for? Multiply the number of letters in that sport's name "
           "by 25.",
    N(letters("golf") * 25), ["vision", "flow"], image=p)

# ================================================================= vision (shape pictures) + others
p, sh = shapes(0)
add("u22", "In this picture, multiply the number of triangles by the number of circles, then add how many shapes "
           "are blue.",
    N(nshape(sh, "triangle") * nshape(sh, "circle") + ncol(sh, "blue")), ["vision", "flow"], image=p)

p, sh = shapes(3)
w, d = wav(3, "yweweler", 1)
add("u23", "Count the circles in the image. Raise that number to the power of the digit spoken in the audio.",
    N(nshape(sh, "circle") ** d), ["vision", "speech", "maths"], image=p, audio=w)

p, sh = shapes(4)
v = 3 * len(sh) - 2
add("u24", "From these examples, f(1) = 1, f(2) = 4, f(5) = 13, work out the function. Plug in the total number "
           "of shapes in the picture. What is the first prime number larger than the result?",
    N(next_prime(v)), ["vision", "code", "maths"], image=p)

p, sh = shapes(6)
cols = sorted({s["colour"] for s in sh if s["shape"] == "square"})
add("u25", "What colours are the squares in this image? List them in alphabetical order.",
    seq(cols), ["vision", "flow"], image=p)

p, sh = shapes(7)
add("u26", "Price list: every square in the picture is $4 and every circle is $9. Triangles are free. How much "
           "would all the shapes in the picture cost together?",
    money(4 * nshape(sh, "square") + 9 * nshape(sh, "circle")), ["vision", "maths"], image=p)

p, sh = shapes(9)
text, out = gshow("border", 2)
add("u27", text + "\nApply the same change. How many cells of the result are 8? Subtract the number of shapes "
                  "in the attached picture from that.",
    N(cnt(out, 8) - len(sh)), ["arc", "vision", "flow"], image=p)

p, sh = shapes(11)
pct = round(100 * ncol(sh, "yellow") / len(sh))
add("u28", "What percentage of the shapes in this picture are yellow? Round to the nearest whole percent.",
    [f"{pct}%", f"{pct} percent", str(pct)], ["vision", "maths"], image=p)

p, sh = shapes(13)
add("u29", "My exam is as many weeks after Monday 8 March 2027 as there are squares in this picture. What date is "
           "the exam?",
    dstr(date(2027, 3, 8) + timedelta(weeks=nshape(sh, "square"))), ["vision", "flow"], image=p)

p, sh = shapes(16)
w, d = wav(2, "nicolas", 4)
add("u30", "Write a function that does this: [1, 2, 3] -> 6, [4, 5] -> 20, [2, 2, 2] -> 8. Then call it on a list "
           "of two numbers: how many squares are in the picture, and the digit said in the recording.",
    N(nshape(sh, "square") * d), ["vision", "speech", "code"], image=p, audio=w)

p, sh = shapes(19)
cc = {c: ncol(sh, c) for c in {s["colour"] for s in sh}}
top = sorted(cc.values(), reverse=True)
assert top[0] > top[1]
mc = max(cc, key=cc.get)
add("u31", "Which colour shows up most often among the shapes here? Take the number of letters in that colour's "
           "name and multiply it by the number of squares.",
    N(letters(mc) * nshape(sh, "square")), ["vision", "flow"], image=p)

p, sh = shapes(22)
w, d = wav(5, "theo", 0)
add("u32", "Add up the sides of every shape in the picture (a circle has none). Then multiply by the number I say "
           "in the recording.",
    N(sum(SIDES[s["shape"]] for s in sh) * d), ["vision", "speech", "flow"], image=p, audio=w)

p, sh = shapes(23)
cc = sorted(s["colour"] for s in sh if s["shape"] == "circle")
assert len(set(cc)) == len(cc)
add("u33", "The code should do this: ['cat', 'dog'] -> 'cd', ['sun', 'moon', 'star'] -> 'sms'. Feed it the colours "
           "of the circles in this picture, sorted alphabetically. What comes out?",
    ["".join(c[0] for c in cc)], ["vision", "code", "flow"], image=p)

p, sh = shapes(8)
x = letters(big(sh)["colour"])
add("u34", "Let x be the number of letters in the colour of the largest shape in this picture. Evaluate "
           "2x^2 - 3x + 1.",
    N(2 * x * x - 3 * x + 1), ["vision", "maths", "flow"], image=p)

p, sh = shapes(1)
k = sum(s["colour"] not in ("green", "black") for s in sh)
add("u35", "How many shapes in this image are neither green nor black? Spell that number as a word, backwards.",
    [words(k)[::-1]], ["vision", "flow"], image=p)

p, sh = shapes(2)
m = nshape(sh, "square") + 3
add("u36", "Let n be the number of squares in the picture plus 3. What is 1^3 + 2^3 + ... + n^3?",
    N(sum(i ** 3 for i in range(1, m + 1))), ["vision", "maths"], image=p)

p, sh = shapes(5)
w, d = wav(8, "jackson", 3)
add("u37", "Every shape in the picture is worth as many points as the digit in the audio, except triangles, which "
           "are worth double. What's the total score?",
    N(sum(2 * d if s["shape"] == "triangle" else d for s in sh)), ["vision", "speech", "maths"], image=p, audio=w)

p, sh = shapes(10)
cc = sorted(s["colour"] for s in sh if s["shape"] == "circle")
res = [c[0] + str(len(c)) for c in cc]
add("u38", "Rule: 'red' -> 'r3', 'green' -> 'g5', 'blue' -> 'b4'. Write it as code. Apply it to the colour of each "
           "circle in the image, taking the colours in alphabetical order, and give me the outputs in that order.",
    seq(res), ["vision", "code", "flow"], image=p)

p, sh = shapes(12)
text, out = gshow("inv4", 0)
add("u39", text + "\nSolve the test case and count the 4s in your answer. How far apart is that from the number of "
                  "yellow shapes in the picture? Give the difference as a positive number.",
    N(abs(cnt(out, 4) - ncol(sh, "yellow"))), ["arc", "vision", "flow"], image=p)

p, sh = shapes(14)
w, d = wav(9, "nicolas", 0)
add("u40", "Look at the smallest shape in this picture. How many sides does it have? Multiply by the spoken digit.",
    N(SIDES[small(sh)["shape"]] * d), ["vision", "speech", "flow"], image=p, audio=w)

p, sh = shapes(15)
x = letters(big(sh)["colour"])
add("u41", "Find the colour of the biggest shape in the image. If n is the number of letters in that colour, what "
           "is n factorial?",
    N(math.factorial(x)), ["vision", "maths", "flow"], image=p)

p, sh = shapes(17)
add("u42", "It's Thursday today. Count the shapes in this picture and multiply by 11. What day of the week will it "
           "be after that many days?",
    [["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][(3 + 11 * len(sh)) % 7]],
    ["vision", "flow"], image=p)

p, sh = shapes(18)
lst = [nshape(sh, "triangle"), nshape(sh, "square"), len(sh), 7]
add("u43", "Examples: [3, 1, 2] -> [3, 2, 1], [5, 9, 4, 6] -> [9, 6, 5, 4]. Write that function. Make a list of "
           "four numbers: the number of triangles in the picture, the number of squares, the total number of "
           "shapes, and 7. What does the function return for that list?",
    seq(sorted(lst, reverse=True)), ["vision", "code", "flow"], image=p)

p, sh = shapes(21)
text, out = gshow("extend", 1)
add("u44", text + "\nFind the test output and count its non-zero cells. Multiply that by the number of yellow "
                  "shapes in my picture.",
    N(nz(out) * ncol(sh, "yellow")), ["arc", "vision", "flow"], image=p)

p, sh = shapes(20)
w, d = wav(0, "lucas", 1)
add("u45", "Take the number of shapes in the image, raise it to the power of the spoken digit, and add 10.",
    N(len(sh) ** d + 10), ["vision", "speech", "maths"], image=p, audio=w)

# ================================================================= speech + others
w, d = wav(0, "jackson", 4)
add("u46", "Let n be the number in this recording. What is 7^n + 12?", N(7 ** d + 12), ["speech", "maths"], audio=w)

w, d = wav(9, "lucas", 3)
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
add("u47", "Today is a Wednesday. What weekday will it be in ten times the spoken number of days?",
    [DAYS[(2 + 10 * d) % 7]], ["speech", "flow"], audio=w)

w, d = wav(6, "yweweler", 0)
add("u48", "f(2) = 2, f(3) = 6, f(5) = 20, f(7) = 42. Write f as code and evaluate it at the digit you hear.",
    N(d * d - d), ["speech", "code"], audio=w)

w, d = wav(8, "george", 0)
text, out = gshow("shift", 0)
add("u49", text + "\nApply the rule to the test input. How many 2s are in the output? Multiply by the spoken digit.",
    N(cnt(out, 2) * d), ["arc", "speech", "flow"], audio=w)

w, d = wav(1, "jackson", 1)
ages = {"Ana": 31, "Bilal": 27, "Cora": 35}
tgt = 30 + d
best = sorted(ages, key=lambda k: abs(ages[k] - tgt))
assert abs(ages[best[0]] - tgt) < abs(ages[best[1]] - tgt)
add("u50", "Some facts first: Ana is 31, Bilal is 27 and Cora is 35. Add the digit in the audio to 30. Whose age "
           "is closest to that number?",
    [best[0]], ["speech", "flow"], audio=w)

w, d = wav(7, "nicolas", 2)
arr = 8 * 60 + 45 + d * 60 + 50
add("u51", "My train leaves at 08:45. The journey takes as many hours as the number in the clip, plus 50 minutes. "
           "What time do I arrive?",
    clock(arr // 60 % 24, arr % 60), ["speech", "maths"], audio=w)

w, d = wav(3, "theo", 3)
add("u52", "Find the greatest common divisor of 84 and 36, multiply it by the spoken digit, and write the result "
           "out in words.",
    [words(math.gcd(84, 36) * d), words(math.gcd(84, 36) * d).replace("-", " ")], ["speech", "maths", "flow"],
    audio=w)

w, d = wav(5, "lucas", 4)
add("u53", "Examples: 'one' -> 'ONE', 'cat' -> 'CAT', 'Hello' -> 'HELLO'. Write the function and apply it to the "
           "spoken number spelled out as an English word.",
    [words(d).upper()], ["speech", "code", "flow"], audio=w)

w, d = wav(2, "theo", 2)
pos = 3 * d
add("u54", "Multiply the digit in the recording by 3. Starting at that position in the alphabet (A is 1), write "
           "the next three letters, beginning with the one at that position.",
    ["".join(chr(64 + pos + i) for i in range(3)), " ".join(chr(64 + pos + i) for i in range(3)),
     ", ".join(chr(64 + pos + i) for i in range(3))], ["speech", "flow"], audio=w)

w, d = wav(9, "jackson", 0)
r = math.isqrt(d)
assert r * r == d
add("u55", "Is the spoken number a perfect square? If so, give its square root; if not, give the nearest perfect "
           "square.",
    N(r), ["speech", "maths"], audio=w)

w, d = wav(1, "yweweler", 3)
text, out = gshow("mirror", 1)
add("u56", text + "\nWhat does the test grid turn into? Tell me how many columns it has, plus the number in the "
                  "recording.",
    N(len(out[0]) + d), ["arc", "speech", "flow"], audio=w)

p, lab = photo("church", 310)
w, d = wav(4, "george", 1)
x = letters(lab) - d
add("u57", "Learn the rule f(1) = 5, f(2) = 8, f(3) = 11. Take the number of letters in the kind of building shown "
           "in the photo, subtract the digit from the audio, and run f on what's left.",
    N(3 * x + 2), ["vision", "speech", "code", "flow"], image=p, audio=w)

w, d = wav(6, "lucas", 0)
cost = Fraction(42, d) * 2
assert cost.denominator == 1
cost = int(cost)
add("u58", "Let d be the digit in the recording. A shop sells pencils in packs of d for $2 a pack. How much do 42 "
           "pencils cost? Then learn this rule: 10 -> 1, 25 -> 7, 123 -> 6, 908 -> 17, and apply it to that price "
           "in dollars.",
    N(sum(map(int, str(cost)))), ["speech", "maths", "code"], audio=w)

w, d = wav(8, "yweweler", 2)
add("u59", "My flight is on Saturday 6 March 2027. I booked it exactly as many weeks earlier as the number in this "
           "clip. On what date did I book?",
    dstr(date(2027, 3, 6) - timedelta(weeks=d)), ["speech", "flow"], audio=w)


def roman(n):
    vals = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
            (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    s = ""
    for v, c in vals:
        while n >= v:
            s, n = s + c, n - v
    return s


w, d = wav(0, "nicolas", 2)
add("u60", "Multiply the number spoken in the audio by 17, add 40, and write the answer in Roman numerals.",
    [roman(d * 17 + 40)], ["speech", "maths"], audio=w)

w, d = wav(5, "george", 3)
text, out = gshow("xor", 0)
add("u61", text + "\nSolve the test input. Count the cells equal to 3 in the output, multiply by the spoken digit, "
                  "and take the remainder when that product is divided by 7. What day of the week is that many "
                  "days after Monday 4 January 2027?",
    wd(date(2027, 1, 4) + timedelta(days=cnt(out, 3) * d % 7)), ["arc", "speech", "maths", "flow"], audio=w)

w, d = wav(7, "jackson", 4)
lst = [d, d + 1, d + 2]
run = [sum(lst[:i + 1]) for i in range(3)]
add("u62", "[1, 2, 3] -> [1, 3, 6], [4, 4] -> [4, 8], [5, 0, 5] -> [5, 5, 10]. Code this up. Make a list of the "
           "spoken digit and the next two whole numbers after it, run the function on it, and tell me the last "
           "number of the result.",
    N(run[-1]), ["speech", "code", "flow"], audio=w)

# ================================================================= maths + others
hours = Fraction(13, 2) + 8 + Fraction(15, 2)
keep = hours * 18 * Fraction(9, 10)
k = 1
while keep * k < 2000:
    k += 1
add("u63", "Kofi earns $18 an hour. This week he worked 6.5 hours on Monday, 8 on Tuesday and 7.5 on Wednesday, and "
           "he pays 10% tax. He saves everything he keeps, putting the same amount in every Monday, with the first "
           "deposit on Monday 4 January 2027. On what date does his savings total first reach $2,000?",
    dstr(date(2027, 1, 4) + timedelta(weeks=k - 1)), ["maths", "flow"])

pr = next_prime(90)
add("u64", "What's the smallest prime number bigger than 90? Write it in words and count the letters in those "
           "words, ignoring spaces and hyphens.",
    N(letters(words(pr))), ["maths", "flow"])

x, y = 11, 6
assert x + y == 17 and x - y == 5
dd = x * y
add("u65", "x + y = 17 and x - y = 5. Multiply x by y. How many weeks and days is that many days?",
    [f"{dd // 7} weeks and {dd % 7} days", f"{words(dd // 7)} weeks and {words(dd % 7)} days",
     f"{dd // 7} weeks, {dd % 7} days", f"{dd // 7} weeks {dd % 7} days"], ["maths", "flow"])

xs = Fraction(10 + 12, 4 - 2)
assert xs == 11
add("u66", "Solve 4(x - 3) = 2x + 10. Then learn the rule behind 1 -> 2, 2 -> 5, 3 -> 10, 4 -> 17 and apply it "
           "to x.",
    N(int(xs) ** 2 + 1), ["maths", "code"])


def pfactors(n):
    out, q = [], 2
    while n > 1:
        while n % q == 0:
            out.append(q)
            n //= q
        q += 1
    return out


add("u67", "Here's a rule by example: [5, 3, 8] -> 16, [1, 1] -> 2, [10] -> 10. Write it in code. Apply it to the "
           "prime factorisation of 60, listing repeated factors every time they appear.",
    N(sum(pfactors(60))), ["maths", "code"])

l = math.lcm(12, 18)
add("u68", "Bus A comes every 12 minutes and bus B every 18 minutes. They both stopped here at 7:00 am. When will "
           "they next arrive together?",
    clock(7 + l // 60, l % 60), ["maths", "flow"])

a = 3 ** 5 - 2 ** 7
b = int(str(a)[::-1])
add("u69", "Work out 3^5 - 2^7. Reverse the digits of the answer, and add the original and reversed numbers "
           "together.",
    N(a + b), ["maths", "flow"])

A = 14
B = 2 * A
Cj = B - 9
A, Cj = A + 5, Cj - 5
add("u70", "Keep track of three jars. Jar A has 14 marbles. Jar B has twice as many as A. Jar C has 9 fewer than B. "
           "Then I move 5 marbles from C into A. How many marbles are in whichever jar now has the most?",
    N(max(A, B, Cj)), ["maths", "flow"])

pop = 8000 * 11 ** 3 // 10 ** 3
assert pop * 1000 == 8000 * 1331
add("u71", "A town has 8,000 people and grows by 10% every year. What's the population after 3 years? Then "
           "rearrange the digits of that number from largest to smallest.",
    ["".join(sorted(str(pop), reverse=True))], ["maths", "flow"])

ndays = (date(2028, 2, 29) - date(2028, 1, 1)).days
lp = max(q for q in range(2, ndays) if isprime(q))
add("u72", "Count the number of days from 1 January 2028 to 29 February 2028 (not counting the first day). What's "
           "the largest prime number smaller than that count?",
    N(lp), ["maths", "flow"])

text, out = gshow("major", 0)
xv = Fraction(25 - 7, 5 - 2)
assert xv == 6
add("u73", text + "\nSolve the puzzle above. Separately, solve 5x + 7 = 2x + 25. Multiply the number of non-zero "
                  "cells in the output grid by x.",
    N(nz(out) * int(xv)), ["arc", "maths", "flow"])

w, d = wav(4, "jackson", 0)
text, out = gshow("fillrow", 2)
add("u74", text + "\nWork out the answer grid and count how many of its cells are 6. Add the digit from the audio "
                  "to that count, then find the greatest common divisor of the total and 48. Please write the "
                  "final answer as a word, in capital letters.",
    [words(math.gcd(cnt(out, 6) + d, 48)).upper()], ["arc", "speech", "maths", "flow"], audio=w)

wid = (46 // 2 - 5) // 2
ar = wid * (wid + 5)
assert 2 * (wid + wid + 5) == 46
add("u75", "A rectangle's perimeter is 46 cm and it is 5 cm longer than it is wide. What is its area? Now learn "
           "the rule 12 -> 21, 305 -> 503, 7 -> 7, 4410 -> 144 and apply it to the area.",
    N(int(str(ar)[::-1])), ["maths", "code"])

bill = (2 * Fraction(450, 100) + Fraction(575, 100)) * Fraction(120, 100)
add("u76", "Menu: tea $3.20, coffee $4.50, cake $5.75. I order two coffees and one cake, and tip 20% on the bill. "
           "How much do I pay altogether?",
    money(bill), ["maths", "flow"])

add("u77", "Learn the rule: 4 -> 1, 9 -> 0, 11 -> 2, 7 -> 1, 14 -> 2. What does it give for 2 to the power 10?",
    N(2 ** 10 % 3), ["maths", "code"])

# ================================================================= code + others
res = ["".join(c for c in s if c not in "aeiou") for s in ["rhythm", "queue", "orange"]]
add("u78", "Examples: 'banana' -> 'bnn', 'apple' -> 'ppl', 'sky' -> 'sky'. Write the function and run it on "
           "'rhythm', 'queue' and 'orange'. Give the three results in reverse order.",
    seq(res[::-1]), ["code", "flow"])

ev = [v for v in [12, 15, 18, 21, 24, 27] if v % 2 == 0]
add("u79", "[1, 2, 3, 4] -> [2, 4]; [7, 8, 10, 11] -> [8, 10]; [5] -> []. Write this as a function and apply it "
           "to [12, 15, 18, 21, 24, 27]. Add up what's left and divide by 6.",
    N(sum(ev) // 6), ["code", "flow"])

add("u80", "f(1) = 3, f(2) = 5, f(10) = 21. Find f(15). Starting from Sunday 3 January 2027, what day of the "
           "week is it that many days later?",
    wd(date(2027, 1, 3) + timedelta(days=2 * 15 + 1)), ["code", "flow"])

tc = "the quick brown fox".title()
add("u81", "'hello' -> 'Hello', 'world' -> 'World', 'python code' -> 'Python Code'. Write the function, apply it "
           "to 'the quick brown fox', and then give me the words of the result sorted alphabetically.",
    seq(sorted(tc.split())), ["code", "flow"])

add("u82", "f(0) = 1, f(1) = 2, f(2) = 4, f(3) = 8. Evaluate f at 10, subtract 24, and give me the greatest common "
           "divisor of that number and 750.",
    N(math.gcd(2 ** 10 - 24, 750)), ["code", "maths"])

text, out = gshow("crop", 0)
c1 = cnt(out, 1)
add("u83", text + "\nSolve the grid task and count the 1s in the output. Then write a function matching f(3) = 10, "
                  "f(4) = 17, f(6) = 37 and apply it to that count.",
    N(c1 * c1 + 1), ["arc", "code"])

teams = {"red": 14, "blue": 9, "green": 22}
hit = [t for t, v in teams.items() if 2 * v + 1 == 29]
assert len(hit) == 1
add("u84", "Remember these team numbers: red team 14, blue team 9, green team 22. A rule works like this: 3 -> 7, "
           "5 -> 11, 10 -> 21. Which team's number turns into 29 under that rule?",
    [hit[0], hit[0] + " team"], ["code", "flow"])

p, sh = shapes(15)
text, out = gshow("rot", 1)
add("u85", text + "\nSolve it and count the non-zero cells in the result; call that a. Let b be the number of shapes "
                  "in the picture. A function works like this: [2, 5] -> 10, [3, 3] -> 9, [1, 7] -> 7. What does "
                  "it return for [a, b]?",
    N(nz(out) * len(sh)), ["arc", "vision", "code"], image=p)

w, d = wav(3, "lucas", 1)
text, out = gshow("grav", 1)
add("u86", text + "\nWhat's the sum of all the numbers in the output grid? Then learn g from g(1) = 4, g(2) = 7, "
                  "g(5) = 16 and evaluate g at that sum minus the spoken digit.",
    N(3 * (gsum(out) - d) + 1), ["arc", "speech", "code", "maths"], audio=w)

# ================================================================= ARC grids + others
text, out = gshow("swap", 0)
add("u87", text + "\nMy lucky number is 3. Solve the grid, count the 2s in the output, and add my lucky number.",
    N(cnt(out, 2) + 3), ["arc", "flow"])

text, out = gshow("rot", 0)
add("u88", text + "\nAfter applying the rule to the test input, multiply the number of rows by the number of columns "
                  "of the result and add the value in its top-right corner.",
    N(len(out) * len(out[0]) + out[0][-1]), ["arc", "flow"])

text, out = gshow("xor", 1)
add("u89", text + "\nWhat's the output for the test grid? Tell me how many green (3) cells it has, in words.",
    [words(cnt(out, 3))], ["arc", "flow"])

text, out = gshow("extend", 0)
add("u90", text + "\nAdd up every number in the output for the test input. What's the greatest common divisor of "
                  "that sum and 100?",
    N(math.gcd(gsum(out), 100)), ["arc", "maths"])

text, out = gshow("grav", 2)
add("u91", text + "\nApply the same change to the last grid. Read its bottom row from right to left and list the "
                  "numbers.",
    seq(out[-1][::-1]), ["arc", "flow"])

text, out = gshow("border", 0)
k8 = cnt(out, 8)
add("u92", text + "\nSolve it. If k is the number of 8s in the output, how many different ways can you choose 2 "
                  "cells out of those k?",
    N(math.comb(k8, 2)), ["arc", "maths"])

text, out = gshow("tile", 1)
add("u93", text + "\nCount the non-zero cells in the test output. What date is it that many days after 20 December "
                  "2026?",
    dstr(date(2026, 12, 20) + timedelta(days=nz(out))), ["arc", "flow"])

text, out = gshow("shift", 2)
add("u94", text + "\nApply the rule to the last grid. What do the numbers in the second column of the result add "
                  "up to?",
    N(sum(r[1] for r in out)), ["arc", "flow"])

text, out = gshow("inv4", 1)
sq = cnt(out, 4)
add("u95", text + "\nSolve the test grid and count its 4s. Is that count a perfect square, a prime, or neither? "
                  "Answer with one of those three words.",
    ["perfect square" if math.isqrt(sq) ** 2 == sq else "prime" if isprime(sq) else "neither"], ["arc", "maths"])


if __name__ == "__main__":
    from collections import Counter
    ids = [c.id for c in CASES4]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert len(CASES4) >= 85, len(CASES4)
    for c in CASES4:
        assert c.expect and all(e is not None and str(e).strip() for e in c.expect), c.id
        assert len(set(c.mods)) >= 2, c.id
        if c.image:
            assert Path(c.image).exists(), (c.id, c.image)
        if c.audio:
            assert Path(c.audio).exists(), (c.id, c.audio)
    print(len(CASES4), "cases")
    print("skills per case:", dict(sorted(Counter(len(set(c.mods)) for c in CASES4).items())))
    print("cases per skill:", dict(Counter(m for c in CASES4 for m in set(c.mods))))
    print("module combinations:", dict(Counter("+".join(sorted(set(c.mods))) for c in CASES4)))
