"""Blind held-out cross-module cases, set 6.

Written without looking at the workspace code, its results or the earlier held-out sets
(only ws/cases.py and the data files it names). Every expected answer is computed here from
ground truth: the Imagenette folder label (plus hand-written common-knowledge facts about the
class), shapes.json, the digit in the recording's file name, grid rules defined in this file,
and plain Python.
"""
import math
from datetime import date, datetime, timedelta
from pathlib import Path

from ws.cases import (C, photo, shapes, wav, words, letters, vowels, ncol, nshape,
                      grid_text, json_grid, cnt, nz, AREA)

CASES6 = []


def add6(text, expect, mods, image=None, audio=None):
    CASES6.append(C(f"x{len(CASES6) + 1}", text, expect, mods, image=image, audio=audio))


# ---------------------------------------------------------------- small helpers
def wd(n):
    w = words(n)
    out = [w, w.replace("-", " ")]
    if " and " in w:
        out += [w.replace(" and ", " "), w.replace(" and ", " ").replace("-", " ")]
    return list(dict.fromkeys(out))


def wkday(d):
    return d.strftime("%A")


def sarea(s):
    return AREA[s["shape"]] * s["size"] ** 2


def clear_biggest(sh, margin=1.5):
    srt = sorted(sh, key=sarea, reverse=True)
    assert len(srt) == 1 or sarea(srt[0]) >= margin * sarea(srt[1]), sh
    return srt[0]


def colours(sh):
    return {s["colour"] for s in sh}


def is_prime(n):
    return n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1))


def alpha_sum(w):
    return sum(ord(c) - 96 for c in w.lower() if c.isalpha())


def caesar(w, k):
    return "".join(chr((ord(c) - 97 + k) % 26 + 97) for c in w)


# ---------------------------------------------------------------- grid rules and layouts
rot90 = lambda g: [list(r) for r in zip(*g[::-1])]
rot180 = lambda g: [list(r[::-1]) for r in g[::-1]]


def gravity_down(g):
    h, w = len(g), len(g[0])
    cols = []
    for j in range(w):
        vals = [g[i][j] for i in range(h) if g[i][j]]
        cols.append([0] * (h - len(vals)) + vals)
    return [[cols[j][i] for j in range(w)] for i in range(h)]


def gravity_left(g):
    return [[x for x in r if x] + [0] * sum(1 for x in r if not x) for r in g]


fill0 = lambda c: (lambda g: [[c if x == 0 else x for x in r] for r in g])
mirror_r = lambda g: [list(r) + list(r[::-1]) for r in g]


def border(c):
    def f(g):
        w = len(g[0]) + 2
        return [[c] * w] + [[c] + list(r) + [c] for r in g] + [[c] * w]
    return f


def crop(g):
    rows = [i for i, r in enumerate(g) if any(r)]
    cols = [j for j in range(len(g[0])) if any(r[j] for r in g)]
    return [list(g[i][cols[0]:cols[-1] + 1]) for i in range(rows[0], rows[-1] + 1)]


shift_r = lambda g: [[r[-1]] + list(r[:-1]) for r in g]
swap = lambda a, b: (lambda g: [[b if x == a else a if x == b else x for x in r] for r in g])


def rowfill(g):
    out = []
    for r in g:
        v = [x for x in r if x]
        out.append([v[0]] * len(r) if v else [0] * len(r))
    return out


def tile2x2(g):
    return [list(r) + list(r) for r in g] + [list(r) + list(r) for r in g]


T = {}


def task(name, f, demos, test):
    T[name] = ([(d, f(d)) for d in demos], test, f(test))


task("rot90", rot90, [[[1, 0, 0], [2, 0, 0], [3, 4, 0]], [[0, 5, 5], [0, 0, 6], [0, 0, 0]]],
     [[7, 7, 0], [0, 1, 0], [0, 1, 2]])
task("grav", gravity_down, [[[1, 0, 2], [0, 0, 0], [0, 3, 0]], [[2, 2, 0], [0, 1, 0], [0, 0, 0]]],
     [[3, 0, 1], [0, 3, 0], [1, 0, 0], [0, 0, 1]])
task("gravL", gravity_left, [[[0, 1, 0, 2], [0, 0, 3, 0]], [[0, 0, 4], [5, 0, 6], [0, 0, 0]]],
     [[0, 3, 0, 2], [1, 0, 0, 0], [0, 0, 4, 4], [0, 2, 0, 3]])
task("fill8", fill0(8), [[[1, 0], [0, 2]], [[0, 0, 3], [3, 0, 0]]], [[0, 5, 0], [0, 0, 0], [6, 0, 6]])
task("mirror", mirror_r, [[[1, 2], [0, 3]], [[4, 0, 0]]], [[5, 0, 1], [0, 2, 0]])
task("border2", border(2), [[[1]], [[0, 3], [3, 0]]], [[4, 0, 4], [0, 0, 0]])
task("crop", crop, [[[0, 0, 0, 0], [0, 1, 2, 0], [0, 0, 3, 0], [0, 0, 0, 0]], [[0, 0, 0], [0, 0, 5], [0, 0, 5]]],
     [[0, 0, 0, 0, 0], [0, 6, 0, 6, 0], [0, 0, 7, 0, 0], [0, 0, 0, 0, 0]])
task("shift", shift_r, [[[1, 0, 0], [0, 2, 0]], [[0, 0, 3], [4, 0, 0]]], [[5, 6, 0, 0], [0, 0, 0, 7], [8, 0, 0, 0]])
task("swap13", swap(1, 3), [[[1, 3, 0], [3, 1, 1]], [[0, 1], [3, 2]]], [[1, 1, 3], [2, 1, 0], [0, 1, 3]])
task("rowfill", rowfill, [[[0, 2, 0], [0, 0, 0], [4, 0, 0]], [[0, 0, 0, 0], [0, 0, 0, 3]]],
     [[0, 0, 3, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 2, 0, 0]])
task("tile", tile2x2, [[[1, 2], [3, 0]], [[0, 7, 0]]], [[2, 0], [0, 9], [4, 4]])
task("rot180", rot180, [[[1, 2, 0], [0, 0, 3]], [[4, 0], [5, 6], [0, 0]]], [[7, 0, 0], [0, 8, 0], [1, 0, 2]])
task("inv3", swap(0, 3), [[[3, 3, 0], [0, 0, 0]], [[0, 3], [3, 3], [0, 0]]], [[0, 3, 0], [3, 3, 3], [0, 0, 3]])


def slash(g):
    return "/".join("".join(map(str, r)) for r in g)


def semi(g):
    return "; ".join(" ".join(map(str, r)) for r in g)


def L_blocks(pairs, test):
    parts = [f"Input {i}:\n{grid_text(a)}\nOutput {i}:\n{grid_text(b)}" for i, (a, b) in enumerate(pairs, 1)]
    parts.append(f"Now this input:\n{grid_text(test)}")
    return "\n\n".join(parts)


def L_inline(pairs, test):
    ex = "; ".join(f"{json_grid(a)} → {json_grid(b)}" for a, b in pairs)
    return f"Grid examples: {ex}. Test grid: {json_grid(test)}."


def L_slash(pairs, test):
    ex = ", ".join(f"{slash(a)} becomes {slash(b)}" for a, b in pairs)
    return (f"Each grid below is written row by row, with slashes between rows. {ex}. "
            f"Using the same rule, what does {slash(test)} become?")


def L_beforeafter(pairs, test):
    lines = [f"Before: {semi(a)} | After: {semi(b)}" for a, b in pairs]
    lines.append(f"Before: {semi(test)} | After: ?")
    return "Rows are separated by semicolons.\n" + "\n".join(lines)


def L_letters(pairs, test):
    parts = [f"({chr(97 + i)})\n{grid_text(a)}\nbecomes\n{grid_text(b)}" for i, (a, b) in enumerate(pairs)]
    parts.append(f"Puzzle:\n{grid_text(test)}")
    return "\n".join(parts)


# ================================================================ photos + language / knowledge
p, lab = photo("tench", 11)
add6("Is whatever's in this photo alive? If it is, tell me how many letters are in its name. If it isn't, tell me how many vowels its name has.",
     str(letters(lab)), ["vision", "flow"], image=p)

p, lab = photo("parachute", 63)
add6("If the thing in this picture is a living creature, count the consonants in its name; otherwise count the vowels.",
     str(vowels(lab)), ["vision", "flow"], image=p)

p, lab = photo("golf ball", 71)
add6("Which sport is the thing in this photo made for? Write the sport's name backwards.", "flog", ["vision", "flow"], image=p)

p, lab = photo("French horn", 88)
add6("Which instrument family does the thing in this picture belong to: brass, woodwind, strings or percussion? Multiply the number of letters in that family's name by 7.",
     str(len("brass") * 7), ["vision", "flow"], image=p)

p, lab = photo("gas pump", 95)
price = {"tench": 7, "golf ball": 2, "cassette player": 35, "gas pump": 900, "parachute": 480, "French horn": 1200}
tot = 3 * price[lab]
add6("My shop's price list: tench $7, golf ball $2, cassette player $35, gas pump $900, parachute $480, French horn $1,200. I'd like 3 of whatever is in this photo. What's the total?",
     [str(tot), f"{tot:,}"], ["vision", "flow", "maths"], image=p)

p, lab = photo("church", 124)
add6("Name the kind of building in this photo and spell it backwards.", lab[::-1], ["vision", "flow"], image=p)

p, lab = photo("English springer", 133)
add6("What kind of animal is this, in one word? Give me that word with its letters put in alphabetical order.",
     "".join(sorted("dog")), ["vision", "flow"], image=p)

p, lab = photo("chain saw", 147)
drawers = {"hammer": 1, "drill": 2, "chain saw": 3, "wrench": 4}
add6("My tools live in numbered drawers: drawer 1 has the hammer, drawer 2 the drill, drawer 3 the chain saw and drawer 4 the wrench. Which drawer holds the thing in this photo? Multiply that drawer number by 13.",
     str(drawers[lab] * 13), ["vision", "flow", "maths"], image=p)

p, lab = photo("cassette player", 159)
srt = sorted(["radio", "drum", "banana", lab])
assert srt[1] == lab
add6("Put these in alphabetical order: radio, drum, banana, and the name of the device in this photo. Which one ends up second?",
     [lab, "cassette"], ["vision", "flow"], image=p)

p, lab = photo("garbage truck", 177)
add6("Which of these does the vehicle in this photo haul away: groceries, trash, passengers or mail? Spell your pick backwards.",
     "trash"[::-1], ["vision", "flow"], image=p)

p, lab = photo("parachute", 191)
add6("Is the object in this photo meant to be used in the air, in the water or on the road? Count the letters in your one-word answer and multiply by the number of letters in the object's name.",
     str(len("air") * letters(lab)), ["vision", "flow"], image=p)

p, lab = photo("tench", 206)
add6("Is the creature in this photo a fish, a bird or a mammal? Reverse that word.", "fish"[::-1], ["vision", "flow"], image=p)

p, lab = photo("English springer", 219)
add6("Is the animal in this picture a cat, a dog or a horse? Add the number of letters in that word to the number of legs the animal normally has.",
     str(len("dog") + 4), ["vision", "flow"], image=p)

# ================================================================ photos + maths
p, lab = photo("golf ball", 231)
fee = {"parachute": 12, "chain saw": 9, "golf ball": 1, "French horn": 15, "cassette player": 4}
add6("Storage fees per item per month: parachute $12, chain saw $9, golf ball $1, French horn $15, cassette player $4. What would I pay to store 6 of whatever's in this photo for 5 months?",
     str(fee[lab] * 6 * 5), ["vision", "flow", "maths"], image=p)

p, lab = photo("church", 252)
n = letters(lab)
x = (n + 3 * n) // 2                       # 4x - n = 2x + 3n  ->  x = 2n
assert 4 * x - n == 2 * x + 3 * n
add6("Let n be the number of letters in the name of the building shown here. Solve 4x − n = 2x + 3n for x.",
     str(x), ["vision", "flow", "maths"], image=p)

p, lab = photo("chain saw", 268)
k = letters(lab)
add6("What's the tool in this photo? Count the letters in its name, ignoring the space, and call that k. What is the least common multiple of k and 12?",
     str(k * 12 // math.gcd(k, 12)), ["vision", "flow", "maths"], image=p)

p, lab = photo("parachute", 283)
pay = {"parachute": 1450, "golf ball": 80}[lab] * 7 * 90 // 100
add6("A shop sells the thing in this photo for $1,450 if it's a parachute and $80 if it's a golf ball. A club buys 7 of them and gets 10% off the total. What does the club pay?",
     [str(pay), f"{pay:,}"], ["vision", "maths"], image=p)

p, lab = photo("tench", 296)
kg = {"tench": 1.5, "English springer": 20}[lab] * 14
add6("If this photo shows a fish, each one weighs 1.5 kg; if it shows a dog, each weighs 20 kg. How many kilograms do 14 of them weigh altogether?",
     str(int(kg)), ["vision", "maths"], image=p)

p, lab = photo("French horn", 311)
brass = 4 + 2
add6("An orchestra section has 4 of the instrument in this photo, 10 violins, 2 tubas and 4 cellos. What percentage of those 20 instruments are brass?",
     [f"{brass * 100 // 20}%", f"{brass * 100 // 20} percent", str(brass * 100 // 20)], ["vision", "maths"], image=p)

p, lab = photo("gas pump", 327)
n = letters(lab)
assert is_prime(n)
add6("Let n be how many letters the name of the thing in this photo has, not counting spaces. Is n prime? Whatever the answer, give me the sum of all the primes smaller than n.",
     str(sum(q for q in range(2, n) if is_prime(q))), ["vision", "flow", "maths"], image=p)

p, lab = photo("golf ball", 349)
add6("How many holes does a standard full round of the sport this object is used in have? Multiply that by 4, then add 7.",
     str(18 * 4 + 7), ["vision", "maths"], image=p)

# ================================================================ photos + code
p, lab = photo("cassette player", 339)
add6("Examples: 'apple' → 'APPLE!', 'go' → 'GO!'. Write that function and run it on the name of the device in this photo.",
     [lab.upper() + "!", lab.upper()], ["vision", "code"], image=p)

p, lab = photo("church", 344)
assert "hello"[::2] == "hlo" and "planet"[::2] == "pae"
add6("Input/output pairs: 'hello' → 'hlo', 'planet' → 'pae', 'abcdefg' → 'aceg'. Write the function, then run it on the one-word name of the kind of building in this picture.",
     lab[::2], ["vision", "code"], image=p)

p, lab = photo("tench", 352)
assert [vowels(w) for w in ("cat", "moon", "beautiful", "sky")] == [1, 2, 5, 0]
add6("Here's how my function behaves: 'cat' gives 1, 'moon' gives 2, 'beautiful' gives 5, 'sky' gives 0. Write it, run it on the name of the fish in this photo, and multiply the result by 10.",
     str(vowels(lab) * 10), ["vision", "code"], image=p)

p, lab = photo("parachute", 361)
add6("f('ab') = 'ba', f('stone') = 'tones', f('lamp') = 'ampl'. Write f and apply it to the name of the thing in this photo.",
     lab[1:] + lab[0], ["vision", "code"], image=p)

p, lab = photo("golf ball", 373)
add6("Examples: 'ice cream' → 8, 'hot dog' → 6, 'tea' → 3. Write a function that does this and apply it to the name of the object in this photo. What is 2 raised to that power?",
     str(2 ** letters(lab)), ["vision", "code", "maths"], image=p)

p, lab = photo("English springer", 378)
add6("Write a function from these: 'New York' → 'NY', 'hot dog' → 'HD', 'big red barn' → 'BRB'. Apply it to the full breed name of the dog in this photo.",
     "".join(w[0].upper() for w in lab.split()), ["vision", "code"], image=p)

# ================================================================ shape pictures + language
p, sh = shapes(3)
circ = sorted(s["colour"] for s in sh if s["shape"] == "circle")
add6("List the colours of the circles in this picture in alphabetical order. Which colour comes last?",
     circ[-1], ["vision", "flow"], image=p)

p, sh = shapes(6)
from collections import Counter
top = Counter(s["colour"] for s in sh).most_common(2)
assert top[0][1] > top[1][1]
add6("Which colour shows up most often among the shapes here? Spell it backwards.", top[0][0][::-1], ["vision", "flow"], image=p)

p, sh = shapes(9)
assert nshape(sh, "triangle") == nshape(sh, "square")
add6("Are there more triangles or more squares in this image, or the same number of each? If it's the same, tell me the total number of shapes as a word.",
     wd(len(sh)), ["vision", "flow"], image=p)

p, sh = shapes(16)
missing = [c for c in ("red", "blue", "green", "purple") if c not in colours(sh)]
assert len(missing) == 1
add6("Which of these colours is missing from the picture: red, blue, green or purple?", missing[0], ["vision", "flow"], image=p)

p, sh = shapes(13)
fav = {c: ncol(sh, c) for c in ("orange", "teal", "purple")}
best = max(fav, key=fav.get)
assert sorted(fav.values())[-1] > sorted(fav.values())[-2]
add6("My favourite colours are orange, then teal, then purple. Which of my favourites appears most often in this picture?",
     best, ["vision", "flow"], image=p)

p, sh = shapes(19)
add6("How many shapes in the image are not black? Give the answer as a word.",
     wd(len(sh) - ncol(sh, "black")), ["vision", "flow"], image=p)

p, sh = shapes(21)
a = any(s["colour"] == "yellow" and s["shape"] == "circle" for s in sh)
b = any(s["colour"] == "black" and s["shape"] == "square" for s in sh)
ans = {(True, True): "both", (True, False): "only the first", (False, True): "only the second", (False, False): "neither"}[(a, b)]
add6("Is there a yellow circle in this picture? And is there a black square? Answer 'both', 'only the first', 'only the second' or 'neither'.",
     ans, ["vision", "flow"], image=p)

p, sh = shapes(0)
kinds = sorted({s["shape"] for s in sh})
assert len(kinds) == 2
add6("Two kinds of shape appear in this picture. Put their names in alphabetical order and tell me the second one.",
     [kinds[1], kinds[1] + "s"], ["vision", "flow"], image=p)

# ================================================================ shape pictures + maths
p, sh = shapes(4)
val = 3 * nshape(sh, "circle") + 5 * nshape(sh, "square") + 8 * nshape(sh, "triangle")
add6("Each circle in this picture is worth $3, each square $5 and each triangle $8. What's the whole picture worth?",
     str(val), ["vision", "maths"], image=p)

p, sh = shapes(11)
t, c = nshape(sh, "triangle"), nshape(sh, "circle")
x = (21 - c) / (t - 2)
assert x == int(x)
add6("Let t be the number of triangles in this image and c the number of circles. Solve t·x + c = 2x + 21 for x.",
     str(int(x)), ["vision", "maths"], image=p)

p, sh = shapes(23)
add6("If the shapes in this picture were shared out equally among 4 kids, with each kid getting as many as possible, how many shapes would be left over?",
     str(len(sh) % 4), ["vision", "maths"], image=p)

p, sh = shapes(15)
pc = nshape(sh, "circle") * 100 // len(sh)
assert nshape(sh, "circle") * 100 % len(sh) == 0
add6("What share of the shapes here are circles? Give it as a percentage.", [f"{pc}%", f"{pc} percent", str(pc)], ["vision", "maths"], image=p)

p, sh = shapes(1)
g, b = ncol(sh, "green"), ncol(sh, "black")
add6("Count the green shapes (call it g) and the black shapes (call it b) in this picture. What is g cubed plus b cubed?",
     str(g ** 3 + b ** 3), ["vision", "maths"], image=p)

p, sh = shapes(7)
cents = 40 * nshape(sh, "square") + 90 * nshape(sh, "circle")
assert nshape(sh, "triangle") == 0
add6("A square tile costs 40 cents and a round tile costs 90 cents. If I buy one tile for each square and each circle in this picture, how much do I spend in dollars?",
     [f"{cents / 100:.2f}", f"{cents / 100:g}"], ["vision", "maths"], image=p)

# ================================================================ shape pictures + code
p, sh = shapes(3)
n = len(sh)
add6("Write a function from these examples: f(1) = 1, f(2) = 3, f(3) = 6, f(4) = 10. Run it on the number of shapes in this picture. What day of the week is that many days after Christmas Day 2027?",
     wkday(date(2027, 12, 25) + timedelta(days=n * (n + 1) // 2)), ["vision", "code", "flow"], image=p)

p, sh = shapes(18)
top = Counter(s["colour"] for s in sh).most_common(2)
assert top[0][1] > top[1][1]
add6("Examples: 'cat' → 'c3', 'horse' → 'h5', 'sunflower' → 's9'. Write the function and apply it to the colour that appears most often in this picture.",
     top[0][0][0] + str(len(top[0][0])), ["vision", "code"], image=p)

p, sh = shapes(22)
lst = [nshape(sh, "triangle"), nshape(sh, "circle"), nshape(sh, "square")]
add6("Write a function that fits: [3, 9, 4] → 6, [5, 5] → 0, [1, 10, 2, 7] → 9. Apply it to the list [number of triangles, number of circles, number of squares] for this picture.",
     str(max(lst) - min(lst)), ["vision", "code"], image=p)

p, sh = shapes(16)
assert (3 * len(sh) + 5) % ncol(sh, "purple") == 0
add6("Given f(0) = 5, f(1) = 8, f(2) = 11 and f(10) = 35, write f and evaluate it at the number of shapes in this picture. Divide the result by the number of purple shapes.",
     str((3 * len(sh) + 5) // ncol(sh, "purple")), ["vision", "code", "maths"], image=p)

# ================================================================ speech + language
w, d = wav(3, "lucas", 2)
shop = "eggs, bread, milk, apples, rice, cheese, tea, soap, jam".split(", ")
add6("Here's my shopping list: eggs, bread, milk, apples, rice, cheese, tea, soap, jam. Which item is at the position given by the number in the recording?",
     shop[d - 1], ["speech", "flow"], audio=w)

w, d = wav(6, "theo", 1)
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
add6("What day of the week is it that many days after a Friday, where 'that many' is the number said in the clip?",
     days[(4 + d) % 7], ["speech", "flow"], audio=w)

w, d = wav(2, "nicolas", 4)
add6("Take the word 'keyboard' and drop its first n letters, where n is the spoken digit. What's left?",
     "keyboard"[d:], ["speech", "flow"], audio=w)

w, d = wav(9, "yweweler", 0)
add6("Write the spoken number as a word, then put its letters in reverse alphabetical order.",
     "".join(sorted(words(d), reverse=True)), ["speech", "flow"], audio=w)

w, d = wav(7, "jackson", 1)
months = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
mdays = (date(2027, d % 12 + 1, 1) - date(2027, d, 1)).days if d < 12 else 31
add6("Number the months from 1 for January. Take the month that matches the number you hear in the recording. How many days does that month have in 2027, times the spoken number?",
     str(mdays * d), ["speech", "flow", "maths"], audio=w)

w, d = wav(5, "lucas", 4)
kids = {"Amy": 12, "Ben": 7, "Cara": 5, "Dev": 3}
add6("In 2027 my kids are Amy, who's 12, Ben, 7, Cara, 5, and Dev, 3. Find the kid whose age matches the number in the recording. How old will that kid be in 2035?",
     str(d + 8), ["speech", "flow", "maths"], audio=w)

w, d = wav(4, "theo", 3)
add6("Write the spoken digit as a word. How many different letters does that word have in common with the word 'flour'?",
     str(len(set(words(d)) & set("flour"))), ["speech", "flow"], audio=w)

# ================================================================ speech + maths
w, d = wav(8, "nicolas", 0)
add6("A movie ticket costs $11. I buy as many tickets as the number you hear, and there's a $3 booking fee on the order. What do I pay in total?",
     str(11 * d + 3), ["speech", "maths"], audio=w)

w, d = wav(3, "yweweler", 1)
add6("Let n be the spoken digit. What is 1² + 2² + ... + n²?", str(sum(i * i for i in range(1, d + 1))), ["speech", "maths"], audio=w)

w, d = wav(6, "jackson", 4)
roman = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X"}
add6("The spoken number equals 2x − 10. What is x? Write x in Roman numerals.", roman[(d + 10) // 2], ["speech", "maths", "flow"], audio=w)

w, d = wav(7, "george", 0)
add6("What's the remainder when 1000 is divided by the number spoken in this clip?", str(1000 % d), ["speech", "maths"], audio=w)

w, d = wav(9, "lucas", 3)
add6("A recipe needs 250 g of flour per loaf. How many kilograms of flour do I need for the number of loaves I say in the recording?",
     [f"{d * 250 / 1000:g}"], ["speech", "maths"], audio=w)

w, d = wav(2, "theo", 0)
add6("What is the spoken digit raised to the 10th power?", [str(d ** 10), f"{d ** 10:,}"], ["speech", "maths"], audio=w)

w, d = wav(1, "nicolas", 2)
add6("A car drives at a steady 60 km/h. How many minutes does it need to cover a distance of (the spoken digit + 44) km?",
     str(d + 44), ["speech", "maths"], audio=w)

w, d = wav(0, "theo", 2)
add6("What is 5 factorial plus the factorial of the number in the recording?", str(120 + math.factorial(d)), ["speech", "maths"], audio=w)

# ================================================================ speech + code
w, d = wav(4, "yweweler", 3)
add6("Write a function from f(0) = 1, f(1) = 2, f(2) = 4, f(3) = 8. What does it return for the spoken digit?",
     str(2 ** d), ["speech", "code"], audio=w)

w, d = wav(5, "george", 2)
add6("Examples: ('ab', 2) → 'abab', ('x', 3) → 'xxx', ('hey', 1) → 'hey'. Write the function and call it with 'no' and the digit from the recording.",
     "no" * d, ["speech", "code"], audio=w)

w, d = wav(8, "theo", 4)
half = list(range(1, d + 1))[: d // 2]
add6("Learn a program from these: [1, 2, 3, 4] → [1, 2], [5, 6, 7] → [5], [9, 9, 8, 8, 7, 7] → [9, 9, 8]. Run it on the list of whole numbers from 1 up to the spoken digit. What's the sum of the output?",
     str(sum(half)), ["speech", "code"], audio=w)

w, d = wav(0, "lucas", 0)
add6("f(2) = 7, f(5) = 16, f(10) = 31. Write f and run it on the number spoken in the recording.",
     str(3 * d + 1), ["speech", "code"], audio=w)

w, d = wav(6, "nicolas", 1)
add6("Examples: 17 → 8, 203 → 5, 9 → 9, 4410 → 9. Write the function and run it on the spoken digit times 111.",
     str(sum(map(int, str(d * 111)))), ["speech", "code"], audio=w)

w, d = wav(7, "yweweler", 3)
assert caesar("abc", 1) == "bcd" and caesar("xyz", 2) == "zab" and caesar("hal", 1) == "ibm"
add6("f('abc', 1) = 'bcd', f('xyz', 2) = 'zab', f('hal', 1) = 'ibm'. Write f and call it with the word 'cold' and the number you hear.",
     caesar("cold", d), ["speech", "code"], audio=w)

# ================================================================ maths + language
born = date(2027, 1, 5)
assert wkday(born) == "Tuesday"
add6("I was born on a Tuesday. My brother was born exactly 100 days after me. What day of the week was he born on?",
     wkday(born + timedelta(days=100)), ["maths", "flow"])

cy = 9; ben = 2 * cy; ana = ben + 3; dee = ana - 5
add6("Ana is 3 years older than Ben. Ben is twice as old as Cy, who is 9. Dee is 5 years younger than Ana. How old is Dee?",
     str(dee), ["maths", "flow"])

assert 80 * 125 // 100 * 80 // 100 == 80
add6("A jacket cost $80. The price went up 25%, and later the new price was cut by 20%. Is the final price more than, less than, or the same as the original?",
     ["same", "the same"], ["maths", "flow"])

vals = sorted([(3 / 4, "3/4"), (0.7, "0.7"), (2 / 3, "2/3"), (0.72, "0.72")])
add6("Sort these from smallest to largest: 3/4, 0.7, 2/3, 0.72. Which one is third?", vals[2][1], ["maths", "flow"])

ps = sum(q for q in range(21, 40) if is_prime(q))
add6("Add up the prime numbers between 20 and 40 and write the answer out in words.", wd(ps), ["maths", "flow"])

each = 88 / 4; maxpay = each + 88 * 0.15
add6("Jo, Kim, Lee and Max had lunch, and the bill was $88. They split the bill evenly four ways, and Max also paid the whole 15% tip on his own. How much did Max pay altogether?",
     [f"{maxpay:.2f}", f"{maxpay:g}"], ["maths", "flow"])

vd = date(2027, 2, 14) + timedelta(days=45)
add6("What day of the week is 45 days after Valentine's Day 2027?", wkday(vd), ["maths", "flow"])

share = 1260 // 9
add6("Three friends split a $1,260 prize in the ratio 2 : 3 : 4. Priya gets the middle share, Omar the largest and Lin the smallest. How much more does Omar get than Lin?",
     str(4 * share - 2 * share), ["maths", "flow"])

num = (50 - 14) // 2
add6("I think of a number, double it, add 14 and get 50. If I write my number out in words, how many letters does it have?",
     str(letters(words(num))), ["maths", "flow"])

diff = 2 ** 20 - 10 ** 6
add6("Which is bigger, 2 to the power of 20 or 10 to the power of 6, and by how much?", [str(diff), f"{diff:,}"], ["maths", "flow"])

# ================================================================ maths + code
r = max(rr for rr in range(0, 20) if rr * rr - 9 * rr + 20 == 0)
add6("Solve x² − 9x + 20 = 0 and take the larger root. Then write a function from f(1) = 4, f(2) = 7, f(6) = 19 and apply it to that root.",
     str(3 * r + 1), ["maths", "code"])

add6("Examples: [3, 8, 1] → 8, [10, 2] → 10, [5] → 5. Apply that function to the list of prime factors of 231.",
     str(max(q for q in range(2, 232) if 231 % q == 0 and is_prime(q))), ["maths", "code"])

assert alpha_sum("abc") == 6 and alpha_sum("bad") == 7
add6("Write a function from: 'abc' → 6, 'a' → 1, 'bad' → 7. Run it on the English word for the answer to 12 × 12 ÷ 16.",
     str(alpha_sum(words(12 * 12 // 16))), ["maths", "code", "flow"])

B = 2000 * 11 ** 3 // 1000
add6("A bank pays 10% interest a year, compounded yearly, on $2,000. After 3 years the balance is B dollars. Given g(100) = 1, g(250) = 2.5 and g(1000) = 10, write g and evaluate g(B).",
     [f"{B / 100:g}"], ["maths", "code"])

l = 18 * 24 // math.gcd(18, 24)
xmin = next(x for x in range(1, 100) if x * x + 1 > l)
add6("f(2) = 5, f(3) = 10, f(4) = 17. Write f. What's the smallest positive whole number x for which f(x) is bigger than the LCM of 18 and 24?",
     str(xmin), ["maths", "code"])

fizz = sum(1 for i in range(1, 31) if i % 3 == 0 and i % 5)
add6("Examples: 3 → 'Fizz', 5 → 'Buzz', 15 → 'FizzBuzz', 7 → '7', 9 → 'Fizz', 10 → 'Buzz'. Write the function, run it on every number from 1 to 30, and tell me how many outputs are exactly 'Fizz'.",
     str(fizz), ["code", "maths"])

# ================================================================ code + language
t3 = days[(days.index("Thursday") + 3) % 7]
add6("Write a function from these examples: 'Monday' → 'Tuesday', 'Friday' → 'Saturday', 'Sunday' → 'Monday'. Apply it three times in a row, starting from 'Thursday'.",
     t3, ["code", "flow"])

ws_ = sorted(["yellow", "ox", "tiger", "bee", "lion"], key=len)
add6("Examples: ['pear', 'fig', 'banana'] → ['fig', 'pear', 'banana'], ['aa', 'b'] → ['b', 'aa']. Run this on ['yellow', 'ox', 'tiger', 'bee', 'lion']. Which word lands in third place?",
     ws_[2], ["code", "flow"])

add6("Examples: 'hello world' → 'Hello World', 'big red dog' → 'Big Red Dog'. Write it, then apply it to the phrase made of the last day of the week (if weeks start on Monday), in lowercase, followed by the word 'funday'.",
     "Sunday Funday", ["code", "flow"])

steps = [("Monday", 5), ("Tuesday", 8), ("Wednesday", 3), ("Thursday", 9), ("Friday", 6)]
run = 0
for dname, v in steps:
    run += v
    if run > 20:
        break
add6("Write a function from: [1, 2, 3] → [1, 3, 6], [4, 0, 5] → [4, 4, 9], [2, 2] → [2, 4]. My daily steps in thousands were Monday 5, Tuesday 8, Wednesday 3, Thursday 9, Friday 6. Run the function on that list. On which day did the total first go over 20?",
     dname, ["code", "flow"])

wlist = ["level", "stats", "rotor", "radar", "refer", "civic", "motor"]
add6("Examples: 'racecar' → True, 'hello' → False, 'noon' → True, 'ab' → False. Write that check. Out of 'level', 'stats', 'rotor', 'radar', 'refer', 'civic' and 'motor', how many come back False?",
     str(sum(w_ != w_[::-1] for w_ in wlist)), ["code", "flow"])

# ================================================================ grids + language
dm, t_, out = T["rot90"]
add6(L_blocks(dm, t_) + "\n\nWork out the rule and apply it to the new input. Then read the middle row of your output from right to left as one number. What's the remainder when that number is divided by 7?",
     str(int("".join(map(str, out[1][::-1]))) % 7), ["arc", "flow", "maths"])

dm, t_, out = T["grav"]
odd = sum(v % 2 for v in out[-1])
add6(L_slash(dm, t_) + " How many odd numbers are in the bottom row of the result? Write the count as a word.",
     wd(odd), ["arc", "flow"])

dm, t_, out = T["crop"]
add6(L_blocks(dm, t_) + "\n\nOnce you have the output, spell out in words how many cells it has.",
     wd(len(out) * len(out[0])), ["arc", "flow"])

dm, t_, out = T["shift"]
col7 = [j for r in out for j, v in enumerate(r) if v == 7]
assert len(col7) == 1
ordn = ["first", "second", "third", "fourth", "fifth"][col7[0]]
add6(L_letters(dm, t_) + "\nSolve the puzzle. Which column of the output holds the 7, counting from the left? Answer with a word like 'second'.",
     [ordn, f"{col7[0] + 1}st" if col7[0] == 0 else ordn], ["arc", "flow"])

dm, t_, out = T["rowfill"]
code = {1: "a", 2: "b", 3: "c"}
word = "".join(code[r[0]] for r in out if any(r))
add6(L_slash(dm, t_) + " Now decode it with 1 = A, 2 = B, 3 = C: read the first number of each non-empty row of the result from top to bottom. What word do you get?",
     word, ["arc", "flow"])

dm, t_, out = T["swap13"]
n1, n3 = cnt(out, 1), cnt(out, 3)
assert n1 != n3
add6(L_inline(dm, t_) + " In the output, are there more 1s or more 3s?",
     ["3s", "threes", "more 3"] if n3 > n1 else ["1s", "ones", "more 1"], ["arc", "flow"])

# ================================================================ grids + maths
dm, t_, out = T["border2"]
s = sum(map(sum, out))
assert not is_prime(s)
add6(L_beforeafter(dm, t_) + "\nAdd up every number in the output grid. What's the total, and is it a prime number?",
     str(s), ["arc", "maths"])

dm, t_, out = T["tile"]
add6(L_blocks(dm, t_) + "\n\nMultiply the number of non-zero cells in the output by the total number of cells in the output.",
     str(nz(out) * len(out) * len(out[0])), ["arc", "maths"])

dm, t_, out = T["rot180"]
add6(L_inline(dm, t_) + " Read each row of the output as a three-digit number (a leading zero is fine) and add the three numbers together.",
     str(sum(int("".join(map(str, r_))) for r_ in out)), ["arc", "maths"])

dm, t_, out = T["inv3"]
pct = round(cnt(out, 3) * 100 / (len(out) * len(out[0])))
add6(L_letters(dm, t_) + "\nWhat percentage of the output's cells are 3s? Round to the nearest whole percent.",
     [f"{pct}%", f"{pct} percent", str(pct)], ["arc", "maths"])

# ================================================================ grids + code
dm, t_, out = T["gravL"]
col = [r_[0] for r_ in out]
add6(L_blocks(dm, t_) + "\n\nAfter that, write a function from these examples: [3, 1, 2] → 6, [0, 5] → 0, [2, 2, 2] → 8. Apply it to the output's first column, read from top to bottom.",
     str(math.prod(col)), ["arc", "code"])

dm, t_, out = T["shift"]
add6(L_inline(dm, t_) + " Then write code for these examples: [4, 5, 6] → 456, [1, 0, 3] → 103, [0, 0, 9] → 9. Apply it to each row of the output grid and add up the results.",
     str(sum(int("".join(map(str, r_))) for r_ in out)), ["arc", "code"])

dm, t_, out = T["rot90"]
cs = [sum(c_) for c_ in zip(*out)]
add6(L_beforeafter(dm, t_) + "\nNext, learn a function from these: [[1, 2], [3, 4]] → [4, 6], [[5, 0, 1]] → [5, 0, 1], [[1, 1], [1, 1], [1, 1]] → [3, 3]. Apply it to the output grid. What's the largest number in the result?",
     str(max(cs)), ["arc", "code"])

# ================================================================ three or more skills
w, d = wav(3, "george", 1)
p, lab = photo("golf ball", 389)
add6("Spell the name of the object in this photo without the space, then keep only its first n letters, where n is the digit spoken in the recording.",
     lab.replace(" ", "")[:d], ["vision", "speech", "flow"], image=p, audio=w)

w, d = wav(4, "jackson", 2)
p, sh = shapes(4)
add6("Multiply the number of circles in this picture by the number you hear, then take away the number of squares.",
     str(nshape(sh, "circle") * d - nshape(sh, "square")), ["vision", "speech", "maths"], image=p, audio=w)

dm, t_, out = T["rot180"]
w, d = wav(5, "jackson", 0)
add6(L_slash(dm, t_) + " How many cells of the result are bigger than the number spoken in the recording? Multiply that count by 11.",
     str(sum(v > d for r_ in out for v in r_) * 11), ["arc", "speech", "maths"], audio=w)

dm, t_, out = T["swap13"]
p, sh = shapes(14)
bc = {"blue": 1, "red": 2, "green": 3}[clear_biggest(sh)["colour"]]
add6(L_blocks(dm, t_) + "\n\nUsing 1 = blue, 2 = red and 3 = green, turn the colour of the biggest shape in the attached picture into its number. How many times does that number appear in the output?",
     str(cnt(out, bc)), ["arc", "vision", "flow"], image=p)

w, d = wav(2, "george", 3)
leave = date(2027, 7, 3)
add6(f"I'm leaving on a trip on {wkday(leave)}, July 3, 2027, and I'll be back exactly (7 × the spoken digit + 3) days later. What day of the week do I get back?",
     wkday(leave + timedelta(days=7 * d + 3)), ["speech", "maths", "flow"], audio=w)

p, lab = photo("tench", 341)
assert alpha_sum("ab") == 3 and alpha_sum("cab") == 6 and alpha_sum("z") == 26
v = alpha_sum(lab)
add6("Write a function from f('ab') = 3, f('cab') = 6, f('z') = 26. Apply it to the name of the fish in this photo. Is the result a multiple of 3? Tell me the result too.",
     str(v), ["vision", "code", "maths"], image=p)

p, lab = photo("French horn", 351)
w, d = wav(6, "lucas", 2)
s_ = lab.lower().replace(" ", "")
add6("Write the name of the instrument in this photo in lowercase with no space, then remove the letter at the position given by the spoken digit (counting from 1). What's left?",
     s_[:d - 1] + s_[d:], ["vision", "speech", "flow"], image=p, audio=w)

p, sh = shapes(23)
cc = sorted(s["colour"] for s in sh if s["shape"] == "circle")
assert len(set(cc)) == len(cc)
add6("Write a function from these examples: ['red', 'blue'] → 'red-blue', ['a', 'b', 'c'] → 'a-b-c'. Apply it to the colours of the circles in this picture, listed in alphabetical order.",
     "-".join(cc), ["vision", "code", "flow"], image=p)

start = date(2027, 1, 6)
assert wkday(start) == "Wednesday"
day_n = next(n_ for n_ in range(1, 100) if 3 + 2 * (n_ - 1) > 20)
add6("Kai runs 3 km on day 1, and every day after that he runs 2 km more than the day before. Write a function for day → km and find the first day he runs more than 20 km. If day 1 is a Wednesday, what weekday is that?",
     wkday(start + timedelta(days=day_n - 1)), ["maths", "code", "flow"])

dm, t_, out = T["tile"]
money = nz(out) * 5
add6(L_inline(dm, t_) + " Apply the rule. If every non-zero cell of the output were a $5 bill, how much money would be left after buying a $50 concert ticket and a $12 T-shirt?",
     str(money - 62), ["arc", "maths", "flow"])

p, lab = photo("cassette player", 371)
hrs = letters(lab)
stop = datetime(2027, 1, 1, 21, 30) + timedelta(hours=hrs)
tm = stop.strftime("%I:%M").lstrip("0")
ampm = stop.strftime("%p").lower()
add6("Let n be the number of letters in the name of the device shown here, not counting the space. If I start it playing at 9:30 pm and it runs for n hours, what time does it stop?",
     [f"{tm} {ampm}", f"{tm}{ampm}", f"{tm} {ampm[0]}.{ampm[1]}."], ["vision", "flow", "maths"], image=p)

dm, t_, out = T["crop"]
w, d = wav(1, "theo", 4)
add6(L_beforeafter(dm, t_) + "\nLook at the row of the output whose number (counting from the top, starting at 1) is the digit spoken in the recording. Read that row left to right as a string of digits.",
     "".join(map(str, out[d - 1])), ["arc", "speech", "flow"], audio=w)

p, sh = shapes(16)
w, d = wav(9, "george", 4)
add6("Subtract the number of squares in this picture from the spoken digit, then cube the result.",
     str((d - nshape(sh, "square")) ** 3), ["vision", "speech", "maths"], image=p, audio=w)

dm, t_, out = T["rot90"]
p, lab = photo("parachute", 23)
gs = sum(map(sum, out))
assert gs != letters(lab)
add6(L_letters(dm, t_) + "\nSolve it. Which is bigger: the sum of all the numbers in your output, or the number of letters in the name of the thing in the attached photo? What's the difference between them?",
     str(abs(gs - letters(lab))), ["arc", "vision", "maths"], image=p)

w, d = wav(3, "theo", 2)
xx = 3 + d
add6("Write a function from these examples: f(1) = 2, f(2) = 6, f(3) = 12, f(4) = 20. Solve 5x − 7 = 2x + 2, add the spoken digit to x, and evaluate f at that number.",
     str(xx * (xx + 1)), ["maths", "speech", "code"], audio=w)

p, lab = photo("English springer", 367)
young = {"cat": "kitten", "dog": "puppy", "cow": "calf", "sheep": "lamb"}
add6("Baby animal names: a cat has a kitten, a dog a puppy, a cow a calf and a sheep a lamb. What is the baby of the animal in this photo called? Spell it backwards.",
     young["dog"][::-1], ["vision", "flow"], image=p)

w, d = wav(8, "yweweler", 2)
tot_, day_ = 0, 0
while tot_ < 352:
    day_ += 1
    tot_ += d * 2 ** (day_ - 1)
add6("I'm reading a 352-page book. On day 1 I read as many pages as the number in the recording, and every day after that I read twice as many as the day before. On which day do I finish the book?",
     [str(day_), f"day {day_}", ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"][day_ - 1]],
     ["speech", "maths", "flow"], audio=w)

dm, t_, out = T["grav"]
w, d = wav(2, "lucas", 1)
row = out[d]                               # row (d + 1), 1-indexed
add6(L_letters(dm, t_) + "\nAlso write a function from these: [5, 0, 0] → 1, [0, 0] → 0, [3, 4, 0, 1] → 3. Run it on row number (spoken digit + 1) of the output, counting rows from the top starting at 1.",
     str(sum(1 for v in row if v)), ["arc", "speech", "code"], audio=w)

p, lab = photo("church", 380)
ev = {"church": 6, "golf ball": 1, "parachute": 3}[lab]        # weekday index: Sunday, Tuesday, Thursday
jan = [date(2027, 1, i) for i in range(1, 32)]
nev = sum(d_.weekday() == ev for d_ in jan)
assert nev != sum(d_.weekday() == 1 for d_ in jan)
add6("Churches hold a service every Sunday, golf clubs run a tournament every Tuesday and parachute schools organise a jump every Thursday. Going by what's in this photo, how many of those events happen in January 2027?",
     [str(nev), wd(nev)[0]], ["vision", "flow", "maths"], image=p)

w, d = wav(4, "george", 1)
p, lab = photo("gas pump", 401)
rent = {"chain saw": 25, "parachute": 60, "gas pump": 300, "French horn": 18}
rt = rent[lab] * d + 40
add6("Daily rental prices: chain saw $25, parachute $60, gas pump $300, French horn $18. I rent whatever's in this photo for the number of days I say in the recording and also pay a flat $40 deposit. What's the total?",
     [str(rt), f"{rt:,}"], ["vision", "speech", "maths", "flow"], image=p, audio=w)

dm, t_, out = T["swap13"]
w, d = wav(3, "nicolas", 3)
kk = cnt(out, d) * 10
add6(L_beforeafter(dm, t_) + f"\nSolve the puzzle and count how many cells of the output equal the spoken digit. Write a function from f(1) = 10, f(2) = 20, f(5) = 50 and run it on that count. What day of the week is that many days after a Monday?",
     days[kk % 7], ["arc", "speech", "code", "flow"], audio=w)

p, lab = photo("chain saw", 372)
w, d = wav(5, "nicolas", 0)
add6("Examples: ('hello', 1) → 'h', ('hello', 3) → 'hel', ('abc', 2) → 'ab'. Write that function and call it with the name of the tool in this photo and the number spoken in the recording.",
     lab[:d], ["vision", "speech", "code"], image=p, audio=w)

pin = next(n_ for n_ in range(1000, 10000) if n_ % 7 == 0 and n_ % 11 == 0 and n_ % 13 == 0)
add6("My PIN is the smallest four-digit number that's divisible by 7, 11 and 13. Write a function from 1234 → 10, 5000 → 5, 77 → 14 and run it on my PIN.",
     str(sum(map(int, str(pin)))), ["maths", "code", "flow"])

p, sh = shapes(13)
w, d = wav(2, "jackson", 1)
cl = sorted(colours(sh))
add6("List the colours in this picture alphabetically, with no repeats. Which colour is at the position I say in the recording?",
     cl[d - 1], ["vision", "speech", "flow"], image=p, audio=w)

dm, t_, out = T["fill8"]
p, sh = shapes(2)
w, d = wav(6, "george", 0)
tt = cnt(out, 8) + len(sh) + d
add6(L_inline(dm, t_) + f" Apply the rule, count the 8s in the output, add the number of shapes in the attached picture and the digit spoken in the recording. What day of the week is that many days after January 1, 2027?",
     wkday(date(2027, 1, 1) + timedelta(days=tt)), ["arc", "vision", "speech", "flow"], image=p, audio=w)

p, lab = photo("parachute", 377)
L = letters(lab)
fL = 2 * L + 1
y = (fL + 1) // 2
add6("Let L be the number of letters in the name of the object in this photo. Write a function from f(1) = 3, f(2) = 5, f(3) = 7 and work out f(L). Solve 2y = f(L) + 1 for y. Which month is y months after January (wrapping round the year if needed)?",
     months[y % 12], ["vision", "code", "maths", "flow"], image=p)

p, sh = shapes(8)
w, d = wav(7, "nicolas", 4)
v = len(sh) ** 2 + d ** 2
lpf = max(q for q in range(2, v + 1) if v % q == 0 and is_prime(q))
add6("Write a function from f(2, 3) = 13, f(1, 1) = 2, f(0, 4) = 16. Call it with the number of shapes in this picture and the spoken digit, then give the largest prime factor of the result.",
     str(lpf), ["vision", "speech", "code", "maths"], image=p, audio=w)

w, d = wav(4, "lucas", 1)
tom = d * d
mom = 3 * tom - 2
add6("Learn f from f(2) = 4, f(3) = 9, f(5) = 25. Tom is f(d) years old, where d is the digit in the recording. His mum's age is three times Tom's minus 2. How old will she be when Tom turns 30?",
     str(mom + 30 - tom), ["speech", "code", "maths", "flow"], audio=w)

p, lab = photo("garbage truck", 388)
dm, t_, out = T["mirror"]
add6(L_slash(dm, t_) + " Then let n be the number of letters in the label of the attached photo, ignoring spaces. Multiply n by the number of non-zero cells in the result.",
     str(letters(lab) * nz(out)), ["arc", "vision", "maths"], image=p)

p, sh = shapes(11)
lst = [nshape(sh, "circle"), nshape(sh, "triangle"), nshape(sh, "square")]
add6("Write a function from these: [1, 2, 3] → 14, [4] → 16, [2, 2] → 8. Apply it to [number of circles, number of triangles, number of squares] in this picture.",
     str(sum(v_ * v_ for v_ in lst)), ["vision", "code", "maths"], image=p)

# ---------------------------------------------------------------- a few more mixed cases
p, lab = photo("garbage truck", 197)
w, d = wav(5, "theo", 1)
gap = {"garbage truck": 9, "ice-cream van": 5}[lab]
add6("Garbage trucks come round every 9 days and the ice-cream van every 5 days. Both made their first visit on Monday, January 4, 2027. Going by the vehicle in this photo, what day of the week is its visit number n, where n is the digit spoken in the recording?",
     wkday(date(2027, 1, 4) + timedelta(days=gap * (d - 1))), ["vision", "speech", "flow", "maths"], image=p, audio=w)

dm, t_, out = T["inv3"]
add6(L_inline(dm, t_) + " After applying the rule, write a function from these examples: [1, 2, 3] → [3, 2, 1], [5, 0] → [0, 5]. Run it on the output's top row and tell me its first element.",
     str(out[0][::-1][0]), ["arc", "code"])

dm, t_, out = T["gravL"]
w, d = wav(9, "theo", 2)
add6(L_slash(dm, t_) + " Add up every number in the result and subtract the digit you hear in the recording. Is what's left even or odd? Give the number.",
     str(sum(map(sum, out)) - d), ["arc", "speech", "maths"], audio=w)

add6("Three sisters: Mei is 4 years older than Lan, and Lan is 2 years younger than Hua. Hua is 11. Write their names in order from oldest to youngest and tell me who's in the middle.",
     "Hua", ["flow", "maths"])

add6("My train leaves at 10:47 and the journey takes 2 hours 38 minutes. I then walk for 25 minutes. What time do I arrive? Use the 24-hour clock.",
     (datetime(2027, 1, 1, 10, 47) + timedelta(minutes=158 + 25)).strftime("%H:%M"), ["maths", "flow"])

p, sh = shapes(5)
big = clear_biggest(sh, margin=1.2)
add6("What shape is the biggest thing in this picture? Examples: 'kite' → 'etik', 'oval' → 'lavo'. Write that function and apply it to your answer.",
     big["shape"][::-1], ["vision", "code"], image=p)

p, sh = shapes(10)
add6("How many shapes are in this picture? Which month comes that many months after October?",
     months[(9 + len(sh)) % 12], ["vision", "flow"], image=p)

add6("Write a function from: 'apple' → 'a', 'sky' → '', 'queue' → 'ueue', 'rhythm' → ''. Run it on 'education'. How many characters does the output have?",
     str(sum(c in "aeiou" for c in "education")), ["code", "flow"])

add6("The product of two consecutive positive even numbers is 168. What's the bigger one? Write a function from f(2) = 'II', f(4) = 'IV', f(9) = 'IX' and apply it to that number.",
     "XIV", ["maths", "code"])

w, d = wav(7, "lucas", 0)
add6("Count the weekend days (Saturdays and Sundays) in the first n days of March 2027, where n is the number in the clip.",
     str(sum(date(2027, 3, i).weekday() >= 5 for i in range(1, d + 1))), ["speech", "flow"], audio=w)

p, lab = photo("French horn", 393)
add6("Would you blow into, hit, or pluck the instrument in this photo to play it? Reverse the word you pick.",
     "blow"[::-1], ["vision", "flow"], image=p)

p, lab = photo("cassette player", 355)
cp = {"cassette player": 35, "French horn": 1200}[lab]
add6("Second-hand prices: cassette player $35, French horn $1,200. Sales tax is 8%. What does the thing in this photo cost with tax?",
     [f"{cp * 1.08:.2f}", f"{cp * 1.08:g}"], ["vision", "maths"], image=p)

dm, t_, out = T["border2"]
p, sh = shapes(17)
add6(L_letters(dm, t_) + "\nSolve it. How many 2s does the output have? Add the number of shapes in the attached picture, then write the total in words.",
     wd(cnt(out, 2) + len(sh)), ["arc", "vision", "flow"], image=p)

owns = {"Priya": {"budget", "hiring"}, "Sam": {"launch"}, "Lee": set()}
add6("Meeting notes: Priya owns the budget, Sam owns hiring and Lee owns the launch. Later, Sam handed hiring to Priya and took over the launch from Lee. Everyone gets a $250 bonus for each area they own at the end. How much bonus does Priya get?",
     [str(250 * len(owns["Priya"]))], ["flow", "maths"])



# ---------------------------------------------------------------- self-check
if __name__ == "__main__":
    ids = [c.id for c in CASES6]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert len(CASES6) >= 120, len(CASES6)
    for c in CASES6:
        assert c.expect and all(e is not None and (isinstance(e, str) and e.strip()) for e in c.expect), (c.id, c.expect)
        assert len(set(c.mods)) >= 2, c.id
        for pth in (c.image, c.audio):
            if pth is not None:
                assert Path(pth).exists(), (c.id, pth)
    print(len(CASES6), "cases")
    print("skills per case:", dict(sorted(Counter(len(set(c.mods)) for c in CASES6).items())))
    print("combos:", dict(Counter("+".join(sorted(set(c.mods))) for c in CASES6).most_common()))
    per = Counter(m for c in CASES6 for m in set(c.mods))
    print("cases per skill:", dict(per))
