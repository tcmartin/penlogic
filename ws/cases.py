"""Cross-module test questions for the workspace, written before the workspace was built.

Each case needs two or more modules (vision, speech, maths, code, ARC grids, and the PenLogic
grammar for words, memory, lists and arithmetic). Expected answers are computed here from the
ground truth (Imagenette folder labels, the shape pictures' JSON, the spoken digit's file name,
hand-checked arithmetic), never from any module's output.

Split: dev if sha256(case id) is even, held-out otherwise. Develop on dev only.
REGRESS holds single-module checks: each module alone, through the workspace.
"""
import hashlib, json, math
from pathlib import Path

HERE = Path(__file__).parent
IMAGENETTE = Path("/home/trevor/Projects/Research/nonneural-vision/data/imagenette2-320/val")
FSDD = Path("/home/trevor/Projects/Research/penlogic/spoken-digits/recordings")
CLASSES = ["tench", "English springer", "cassette player", "chain saw", "church", "French horn",
           "garbage truck", "gas pump", "golf ball", "parachute"]
WNIDS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079", "n03394916",
         "n03417042", "n03425413", "n03445777", "n03888257"]
SHAPES = json.loads((HERE / "assets" / "shapes.json").read_text())
AREA = {"circle": math.pi / 4, "square": 1.0, "triangle": 0.5}
NUMW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def words(n):
    if n < 20:
        return NUMW[n]
    if n < 100:
        return TENS[n // 10] + ("-" + NUMW[n % 10] if n % 10 else "")
    return NUMW[n // 100] + " hundred" + (" and " + words(n % 100) if n % 100 else "")


def letters(s):
    return sum(c.isalpha() for c in s)


def vowels(s):
    return sum(c in "aeiou" for c in s.lower())


def photo(cls, k):
    """k-th validation photo (sorted by file name) of an Imagenette class; returns (path, label)."""
    i = CLASSES.index(cls)
    files = sorted((IMAGENETTE / WNIDS[i]).iterdir())
    return str(files[k % len(files)]), cls


def shapes(n):
    name = f"shapes_{n:02d}.jpg"
    return str(HERE / "assets" / name), SHAPES[name]


def biggest(sh):
    return max(sh, key=lambda s: AREA[s["shape"]] * s["size"] ** 2)


def ncol(sh, c):
    return sum(s["colour"] == c for s in sh)


def nshape(sh, k):
    return sum(s["shape"] == k for s in sh)


def wav(d, speaker, k):
    assert 0 <= k <= 4                      # FSDD test split: recordings 0-4 of each speaker
    return str(FSDD / f"{d}_{speaker}_{k}.wav"), d


def grid_text(g):
    return "\n".join(" ".join(str(v) for v in r) for r in g)


def gdemo(pairs, test, style=0):
    """Write ARC-style demonstrations as text."""
    out = []
    for i, (a, b) in enumerate(pairs, 1):
        if style == 0:
            out.append(f"Example {i} input:\n{grid_text(a)}\nExample {i} output:\n{grid_text(b)}")
        else:
            out.append(f"{json_grid(a)} -> {json_grid(b)}")
    out.append(("Test input:\n" + grid_text(test)) if style == 0 else f"Test grid: {json_grid(test)}")
    return "\n".join(out)


def json_grid(g):
    return "[" + ", ".join("[" + ", ".join(map(str, r)) + "]" for r in g) + "]"


def cnt(g, v):
    return sum(x == v for r in g for x in r)


def nz(g):
    return sum(x != 0 for r in g for x in r)


flipH = lambda g: [list(r[::-1]) for r in g]
flipV = lambda g: [list(r) for r in g[::-1]]
transpose = lambda g: [list(r) for r in zip(*g)]
recolour = lambda a, b: (lambda g: [[b if x == a else x for x in r] for r in g])
scale2 = lambda g: [[x for x in r for _ in (0, 1)] for r in g for _ in (0, 1)]

# grid tasks: (demos, test, expected output)
G = {}
def _task(name, f, demos, test):
    G[name] = ([(d, f(d)) for d in demos], test, f(test))

_task("flipH", flipH, [[[1, 0, 0], [2, 2, 0], [0, 0, 3]], [[0, 4, 4], [0, 0, 5], [6, 0, 0]]], [[2, 0, 0], [2, 1, 0], [0, 0, 1]])
_task("flipV", flipV, [[[1, 1, 0], [0, 0, 0], [0, 2, 2]], [[3, 0, 0], [0, 3, 0], [0, 0, 0]]], [[2, 2, 2], [0, 1, 0], [0, 0, 0]])
_task("rec12", recolour(1, 2), [[[1, 0, 1], [0, 1, 0]], [[0, 0, 1], [1, 1, 3]]], [[1, 1, 0], [0, 1, 4], [1, 0, 0]])
_task("rec35", recolour(3, 5), [[[3, 3], [0, 3]], [[0, 3, 1], [3, 0, 0]]], [[3, 0, 3], [3, 3, 0], [2, 0, 3]])
_task("transpose", transpose, [[[1, 2, 0], [0, 0, 0], [0, 0, 3]], [[0, 4, 0], [5, 0, 0], [0, 0, 0]]], [[0, 2, 2], [1, 0, 0], [0, 0, 4]])
_task("scale2", scale2, [[[1, 0], [0, 2]], [[3, 3], [0, 4]]], [[2, 0], [1, 2]])
_task("flipH2", flipH, [[[0, 0, 7, 7], [0, 8, 0, 0]], [[9, 0, 0, 0], [0, 0, 0, 6]]], [[4, 4, 0, 0], [2, 0, 0, 0], [0, 0, 0, 2]])
_task("rec40", recolour(4, 0), [[[4, 1, 4], [0, 4, 2]], [[4, 4, 4], [3, 0, 4]]], [[4, 2, 2], [1, 4, 4], [4, 0, 2]])


class C:
    def __init__(self, id, text, expect, mods, image=None, audio=None, pre=()):
        self.id, self.text, self.mods = id, text, tuple(mods)
        self.expect = expect if isinstance(expect, list) else [expect]
        self.image, self.audio, self.pre = image, audio, tuple(pre)

    @property
    def split(self):
        return "dev" if int(hashlib.sha256(self.id.encode()).hexdigest(), 16) % 2 == 0 else "heldout"


CASES = []
def add(*a, **k):
    CASES.append(C(*a, **k))


# ---------------------------------------------------------------- vision (photos) + words / arithmetic
p, lab = photo("church", 7)
add("v1", "How many letters are in the class name of this image, times 3?", str(letters(lab) * 3), ["vision", "flow"], image=p)
p, lab = photo("tench", 12)
add("v2", "What is this a photo of? Spell it backwards.", lab[::-1].lower(), ["vision", "flow"], image=p)
p, lab = photo("parachute", 21)
add("v3", "Count the vowels in the label of this picture, then add 10.", str(vowels(lab) + 10), ["vision", "flow"], image=p)
p, lab = photo("golf ball", 30)
add("v4", "How many letters does the name of the object in the photo have? Is that even or odd?", f"{letters(lab)} is {'even' if letters(lab) % 2 == 0 else 'odd'}", ["vision", "flow"], image=p)
p, lab = photo("gas pump", 44)
add("v5", "Write the image's class in capital letters.", lab.upper(), ["vision", "flow"], image=p)
p, lab = photo("French horn", 5)
add("v6", "What does this picture show? How many letters is that, minus 4?", str(letters(lab) - 4), ["vision", "flow"], image=p)
p, lab = photo("chain saw", 50)
add("v7", "Take the label of this image and count the letter 'a' in it.", str(lab.lower().count("a")), ["vision", "flow"], image=p)
p, lab = photo("garbage truck", 61)
add("v8", "Classify the photo. Then tell me the number of letters in that label written out in words.", words(letters(lab)), ["vision", "flow"], image=p)
p, lab = photo("cassette player", 77)
add("v9", "What object is in the picture? Multiply its letter count by 2 and add 1.", str(letters(lab) * 2 + 1), ["vision", "flow"], image=p)
p, lab = photo("English springer", 90)
add("v10", "Name the thing in this image and tell me how many vowels it has.", str(vowels(lab)), ["vision", "flow"], image=p)
p, lab = photo("church", 104)
add("v11", "My name is Ada. How many letters are in the image's class name plus the letters in my name?", str(letters(lab) + 3), ["vision", "flow"], image=p)
p, lab = photo("tench", 117)
add("v12", "Is the number of letters in the photo's label greater than 5?", "yes" if letters(lab) > 5 else "no", ["vision", "flow"], image=p)
p, lab = photo("parachute", 140)
add("v13", "What's shown in this picture, reversed and in capitals?", lab[::-1].upper(), ["vision", "flow"], image=p)
p, lab = photo("golf ball", 155)
add("v14", "I'm 27 years old. Add the number of letters in this photo's class to my age.", str(27 + letters(lab)), ["vision", "flow"], image=p)
p, lab = photo("gas pump", 166)
add("v15", "What is the label of the image? Square the number of letters in it.", str(letters(lab) ** 2), ["vision", "flow"], image=p)
p, lab = photo("French horn", 180)
add("v16", "How many vowels are in the name of what this photo shows, doubled?", str(vowels(lab) * 2), ["vision", "flow"], image=p)

# ---------------------------------------------------------------- vision (shape pictures) + arithmetic / words / memory
p, sh = shapes(0)
add("s1", "How many shapes are in the picture? Multiply that by 4.", str(len(sh) * 4), ["vision", "flow"], image=p)
p, sh = shapes(1)
add("s2", "I'm 30 years old. How many green things are in the picture, times my age?", str(ncol(sh, "green") * 30), ["vision", "flow"], image=p)
p, sh = shapes(2)
add("s3", "What colour is the biggest shape in the image? How many letters does that colour have?", str(letters(biggest(sh)["colour"])), ["vision", "flow"], image=p)
p, sh = shapes(3)
add("s4", "How many circles are in this picture? Write the answer in words.", words(nshape(sh, "circle")), ["vision", "flow"], image=p)
p, sh = shapes(4)
add("s5", "How many different colours are in the image, plus 10?", str(len({s['colour'] for s in sh}) + 10), ["vision", "flow"], image=p)
p, sh = shapes(5)
add("s6", "What colour is the largest object in this image, spelled backwards?", biggest(sh)["colour"][::-1], ["vision", "flow"], image=p)
p, sh = shapes(6)
add("s7", "Count the yellow shapes in the picture and square the result.", str(ncol(sh, "yellow") ** 2), ["vision", "flow"], image=p)
p, sh = shapes(7)
add("s8", "How many squares does the image contain? Is that number even or odd?", f"{nshape(sh, 'square')} is {'even' if nshape(sh, 'square') % 2 == 0 else 'odd'}", ["vision", "flow"], image=p)
p, sh = shapes(8)
add("s9", "How many objects are in the picture? Subtract that from 20.", str(20 - len(sh)), ["vision", "flow"], image=p)
p, sh = shapes(10)
add("s10", "What colour is the biggest shape here? Write it in capital letters.", biggest(sh)["colour"].upper(), ["vision", "flow"], image=p)
p, sh = shapes(11)
add("s11", "How many yellow shapes are in this picture, minus the number of triangles?", str(ncol(sh, "yellow") - nshape(sh, "triangle")), ["vision", "flow"], image=p)
p, sh = shapes(12)
add("s12", "Count the shapes in the image, then give me that number in words.", words(len(sh)), ["vision", "flow"], image=p)
p, sh = shapes(13)
add("s13", "How many purple shapes are there in the picture? Add 7 to it.", str(ncol(sh, "purple") + 7), ["vision", "flow"], image=p)
p, sh = shapes(14)
add("s14", "How many vowels are in the colour of the biggest shape in this image?", str(vowels(biggest(sh)["colour"])), ["vision", "flow"], image=p)
p, sh = shapes(15)
add("s15", "My favourite number is 6. How many shapes are in the picture times my favourite number?", str(len(sh) * 6), ["vision", "flow"], image=p)
p, sh = shapes(17)
add("s16", "How many shapes does the picture have? Is that a multiple of 3?", "no" if len(sh) % 3 else "yes", ["vision", "flow"], image=p)
p, sh = shapes(18)
add("s17", "How many black shapes are in the image? Multiply it by 11.", str(ncol(sh, "black") * 11), ["vision", "flow"], image=p)
p, sh = shapes(19)
add("s18", "Count the squares in this image and halve it.", str(nshape(sh, "square") // 2) if nshape(sh, "square") % 2 == 0 else str(nshape(sh, "square") / 2), ["vision", "flow"], image=p)
p, sh = shapes(21)
add("s19", "What is the colour of the biggest object in the picture? Count its letters and add 100.", str(letters(biggest(sh)["colour"]) + 100), ["vision", "flow"], image=p)
p, sh = shapes(22)
add("s20", "How many triangles are in the image? Cube that number.", str(nshape(sh, "triangle") ** 3), ["vision", "flow"], image=p)

# ---------------------------------------------------------------- speech + other modules
w, d = wav(7, "george", 2)
add("a1", "Add the spoken digit to 17.", str(d + 17), ["speech", "flow"], audio=w)
w, d = wav(3, "jackson", 0)
add("a2", "Multiply the number in the recording by the number of letters in 'banana'.", str(d * 6), ["speech", "flow"], audio=w)
w, d = wav(8, "lucas", 1)
add("a3", "Is the spoken number even or odd?", "even" if d % 2 == 0 else "odd", ["speech", "flow"], audio=w)
w, d = wav(4, "nicolas", 3)
add("a4", "What digit is said in the audio? Write it as a word and reverse it.", words(d)[::-1], ["speech", "flow"], audio=w)
w, d = wav(9, "theo", 4)
add("a5", "Take the spoken digit, square it and subtract 1.", str(d * d - 1), ["speech", "flow"], audio=w)
w, d = wav(5, "yweweler", 2)
add("a6", "Tom has 4 bags with 6 marbles in each bag. How many marbles does he have? Add the spoken digit to that.", str(24 + d), ["speech", "maths", "flow"], audio=w)
w, d = wav(6, "george", 4)
add("a7", "How many letters are there in the spoken number when it is written out?", str(letters(words(d))), ["speech", "flow"], audio=w)
w, d = wav(2, "jackson", 3)
add("a8", "Write a function from these examples: f(1) = 5, f(2) = 10, f(3) = 15. What does it return for the spoken digit?", str(d * 5), ["speech", "code"], audio=w)
w, d = wav(1, "lucas", 0)
p, lab = photo("chain saw", 199)
add("a9", "Add the spoken digit to the number of letters in the photo's label.", str(d + letters(lab)), ["speech", "vision", "flow"], audio=w, image=p)
w, d = wav(3, "nicolas", 1)
p, sh = shapes(9)
add("a10", "How many shapes are in the picture, times the spoken digit?", str(len(sh) * d), ["speech", "vision", "flow"], audio=w, image=p)

# ---------------------------------------------------------------- maths + words / lists / memory
add("m1", "Tom has 3 boxes with 12 apples in each box. How many apples does he have? Give the answer in words.", words(36), ["maths", "flow"])
add("m2", "Solve 3x + 7 = 22, then double it.", "10", ["maths", "flow"])
add("m3", "Compute 2^10 - 24 and tell me whether it is even or odd.", "1000 is even", ["maths", "flow"])
add("m4", "What is the greatest common divisor of 84 and 126? How many letters does that number have when written out in words?", str(letters(words(42))), ["maths", "flow"])
add("m5", "Sara bought 4 pens for $3 each and a notebook for $5. How much did she spend? Add up the digits of that number.", "8", ["maths", "flow"])
add("m6", "A baker makes 8 trays of cookies with 9 cookies on each tray. How many cookies is that? Is it a multiple of 4?", "yes", ["maths", "flow"])
add("m7", "Solve for x: 5x - 3 = 2x + 9. Write x in words.", "four", ["maths", "flow"])
add("m8", "What is 15% of 240? Add my age to it. I am 40.", "76", ["maths", "flow"])
add("m9", "Evaluate (17 * 3) - (4 ^ 2), then write the result spelled out.", words(35), ["maths", "flow"])
add("m10", "A shop had 50 shirts and sold 18 of them. How many shirts are left? Reverse the digits of that number.", "23", ["maths", "flow"])
add("m11", "Find the least common multiple of 6 and 8. What day of the week is that many days after January 1, 2027?", "Monday", ["maths", "flow"])
add("m12", "Lena reads 15 pages a day for 6 days. How many pages has she read? How many vowels are in that number written in words?", str(vowels(words(90))), ["maths", "flow"])
add("m13", "What is 7 squared plus 3 cubed? Is that greater than 70?", "yes", ["maths", "flow"])
add("m14", "There are 5 rows of chairs with 7 chairs in each row. How many chairs are there? Multiply that by the number of letters in my name. My name is Bo.", str(35 * 2), ["maths", "flow"])
add("m15", "Solve 2x + 4 = 10 and give the answer in capital letters as a word.", "THREE", ["maths", "flow"])
add("m16", "What is the remainder when 100 is divided by 7? Write it in words.", "two", ["maths", "flow"])
add("m17", "A ticket costs $12. How much do 5 tickets cost? Subtract that from 100.", "40", ["maths", "flow"])
add("m18", "Compute the sum of the divisors of 12, then halve it.", "14", ["maths", "flow"])
add("m19", "Maria has 24 stickers and gives half of them to her brother. How many stickers does she keep? Is that number odd or even?", "12 is even", ["maths", "flow"])
add("m20", "How many positive divisors does 36 have? Write that number backwards in words.", words(9)[::-1], ["maths", "flow"])

# ---------------------------------------------------------------- code + other modules
add("c1", "Write a function from these examples: f(2) = 4, f(5) = 10, f(7) = 14. What does it return for 21? Write the answer in words.", "forty-two", ["code", "flow"])
add("c2", "Here are examples: [1, 2, 3] -> [2, 4, 6], [5, 0] -> [10, 0]. Write a function that does this and run it on [3, 4]. What is the sum of the result?", "14", ["code", "flow"])
p, lab = photo("tench", 220)
add("c3", "Examples: 'cat' -> 'tac', 'house' -> 'esuoh'. Write a function for this and apply it to the class name of the picture.", lab[::-1], ["code", "vision"], image=p)
add("c4", "Write a function that returns the list rule from these examples: [3, 1, 2] -> [1, 2, 3], [9, 7, 8] -> [7, 8, 9]. Show the code.", "sorted", ["code", "flow"])
add("c5", "Learn a program from f(1) = 1, f(2) = 4, f(3) = 9, f(4) = 16. What is its output for 12, minus 44?", "100", ["code", "flow"])
add("c6", "Write a function from these examples: 'hello' -> 5, 'hi' -> 2, 'house' -> 5. Run it on the word 'elephant' and double the result.", "16", ["code", "flow"])
add("c7", "Write code for this rule: [4, 5, 6] -> 15, [1, 1] -> 2, [10, 20, 30] -> 60. Apply it to [7, 8, 9] and tell me if the answer is even or odd.", "24 is even", ["code", "flow"])
add("c8", "f(3) = 10, f(5) = 16, f(0) = 1. Write the function and evaluate it at 10. Is that number greater than 30?", "yes", ["code", "flow"])
add("c9", "Write a function that matches these examples: [5, 3, 9] -> 9, [1, 8, 2] -> 8. What does it give for [4, 11, 6]? Write the result in words.", "eleven", ["code", "flow"])
add("c10", "From these examples write a program: 'abc' -> 'ABC', 'dog' -> 'DOG'. Use it on the word 'quiet' and count the vowels in the output.", "3", ["code", "flow"])
p, sh = shapes(16)
add("c11", "Write a function from f(1) = 3, f(2) = 6, f(5) = 15. Apply it to the number of shapes in the picture.", str(len(sh) * 3), ["code", "vision"], image=p)
add("c12", "Solve 2x + 4 = 10. Then write a function from these examples: f(1) = 3, f(2) = 6, f(4) = 12, and run it on that answer.", "9", ["maths", "code"])
add("c13", "Write a function from these examples: [2, 3] -> [3, 2], [1, 5, 9] -> [9, 5, 1]. Apply it to [6, 7, 8]. What is the first number of the result?", "8", ["code", "flow"])
add("c14", "Given f(10) = 5, f(4) = 2, f(8) = 4, write the function. What is f(50) in words?", "twenty-five", ["code", "flow"])
add("c15", "Write a program that turns 'listen' into 6 and 'cat' into 3 and 'a' into 1. How many letters does it count for the spoken digit written as a word?", None, ["code", "speech"])
add("c16", "Learn the function from f(2) = 5, f(3) = 7, f(10) = 21. Run it on the answer to: Ann has 3 packs of 4 pens. How many pens does she have?", "25", ["code", "maths"])

# ---------------------------------------------------------------- ARC grids + other modules
dm, t, out = G["flipH"]
add("g1", gdemo(dm, t) + "\nApply the rule to the test input. How many cells are blue in the output, times 5?", str(cnt(out, 1) * 5), ["arc", "flow"])
dm, t, out = G["flipV"]
add("g2", gdemo(dm, t) + "\nSolve the grid puzzle, then count the red cells and write the number in words.", words(cnt(out, 2)), ["arc", "flow"])
dm, t, out = G["rec12"]
add("g3", gdemo(dm, t) + "\nWhat is the output grid? How many non-zero cells does it have?", str(nz(out)), ["arc", "flow"])
dm, t, out = G["rec35"]
add("g4", gdemo(dm, t, 1) + "\nApply the grid rule to the test grid and count the cells that are 5. Add 20.", str(cnt(out, 5) + 20), ["arc", "flow"])
dm, t, out = G["transpose"]
add("g5", gdemo(dm, t) + "\nWhat is the output grid? What is the sum of all its numbers?", str(sum(map(sum, out))), ["arc", "flow"])
dm, t, out = G["scale2"]
add("g6", gdemo(dm, t) + "\nHow many cells does the output grid have? Is that a multiple of 8?", "yes" if (len(out) * len(out[0])) % 8 == 0 else "no", ["arc", "flow"])
dm, t, out = G["flipH2"]
add("g7", gdemo(dm, t, 1) + "\nWhat does the test grid become? How many yellow cells are in it, squared?", str(cnt(out, 4) ** 2), ["arc", "flow"])
dm, t, out = G["rec40"]
add("g8", gdemo(dm, t) + "\nFind the output for the test input. How many black cells does it have, multiplied by my age? I am 9.", str(cnt(out, 0) * 9), ["arc", "flow"])
dm, t, out = G["flipH"]
p, sh = shapes(20)
add("g9", gdemo(dm, t) + "\nApply the rule to the test input. Add the number of red cells in the output to the number of shapes in the picture.", str(cnt(out, 2) + len(sh)), ["arc", "vision", "flow"], image=p)
dm, t, out = G["scale2"]
w, d = wav(4, "theo", 0)
add("g10", gdemo(dm, t, 1) + "\nSolve the grid. How many blue cells are in the result, plus the spoken digit?", str(cnt(out, 1) + d), ["arc", "speech", "flow"], audio=w)
dm, t, out = G["rec12"]
add("g11", gdemo(dm, t, 1) + "\nWhat is the output grid? How many cells in it are red? Is that number odd or even?", f"{cnt(out, 2)} is {'even' if cnt(out, 2) % 2 == 0 else 'odd'}", ["arc", "flow"])
dm, t, out = G["transpose"]
add("g12", gdemo(dm, t, 1) + "\nApply the same rule to the test grid. What is the sum of the numbers in its first row?", str(sum(out[0])), ["arc", "flow"])
dm, t, out = G["flipV"]
add("g13", gdemo(dm, t, 1) + "\nPredict the output for the test grid, and tell me how many blue cells it has in words.", words(cnt(out, 1)), ["arc", "flow"])
dm, t, out = G["rec35"]
add("g14", gdemo(dm, t) + "\nSolve this grid task. How many grey cells are in the answer? Multiply by the solution of 2x + 1 = 7.", str(cnt(out, 5) * 3), ["arc", "maths", "flow"])

# ---------------------------------------------------------------- three or more modules, mixed wording
p, lab = photo("garbage truck", 240)
add("x1", "Solve 4x = 20. Add that to the number of letters in the class name of the photo.", str(5 + letters(lab)), ["maths", "vision", "flow"], image=p)
p, sh = shapes(23)
add("x2", "A pack has 6 bottles. How many bottles are in 4 packs? Subtract the number of shapes in the image.", str(24 - len(sh)), ["maths", "vision", "flow"], image=p)
p, lab = photo("English springer", 260)
w, d = wav(2, "yweweler", 4)
add("x3", "How many vowels are in the image's label? Multiply that by the spoken digit.", str(vowels(lab) * d), ["vision", "speech", "flow"], image=p, audio=w)
p, sh = shapes(12)
add("x4", "Write a function from these examples: f(2) = 7, f(3) = 8, f(10) = 15. Run it on the number of yellow shapes in the picture.", str(ncol(sh, "yellow") + 5), ["code", "vision"], image=p)
p, lab = photo("golf ball", 280)
add("x5", "My name is Kim. Is the number of letters in the photo's class greater than the number of letters in my name?", "yes" if letters(lab) > 3 else "no", ["vision", "flow"], image=p)
add("x6", "What is the product of 6 and 7? Write a function from f(1) = 2, f(2) = 4, f(3) = 6 and run it on that product.", "84", ["maths", "code", "flow"])
p, sh = shapes(1)
add("x7", "What colour is the biggest shape in the picture? Examples: 'cat' -> 'CAT', 'sun' -> 'SUN'. Write a function for that and apply it to the colour.", biggest(sh)["colour"].upper(), ["vision", "code"], image=p)
dm, t, out = G["rec12"]
add("x8", gdemo(dm, t) + "\nApply the rule to the test grid. Then solve 3x = 12 and multiply the number of red cells in the output by x.", str(cnt(out, 2) * 4), ["arc", "maths", "flow"])
p, lab = photo("parachute", 300)
add("x9", "What is the class of this photo? Write a function from these examples: 'ab' -> 2, 'hello' -> 5, 'mouse' -> 5, and run it on that class.", str(len(lab)), ["vision", "code"], image=p)
w, d = wav(5, "george", 1)
add("x10", "Solve 6 + 3 * 2. Subtract the spoken digit, then write the answer in words.", words(12 - d), ["maths", "speech", "flow"], audio=w)
p, sh = shapes(4)
add("x11", "How many circles are in the image? On what day of the week is that many days after March 3, 2027?", None, ["vision", "flow"], image=p)
add("x12", "Today is my birthday and I'm 12 years old. A box holds 8 crayons. How many crayons are in 3 boxes? Add my age.", "36", ["maths", "flow"])
p, lab = photo("cassette player", 320)
add("x13", "What is in the picture? Pick the word with more letters: the label or 'telescope'.", None, ["vision", "flow"], image=p)
dm, t, out = G["transpose"]
w, d = wav(1, "theo", 2)
add("x14", gdemo(dm, t) + "\nSolve the grid task and count the red cells in the output. Multiply that by the spoken digit plus 1.", str(cnt(out, 2) * (d + 1)), ["arc", "speech", "flow"], audio=w)
add("x15", "Mia has 7 coins and finds 5 more. How many coins does she have? Write a function from these examples: f(3) = 6, f(4) = 8, f(10) = 20, and apply it to that number.", "24", ["maths", "code"])
p, sh = shapes(2)
dm, t, out = G["flipV"]
add("x16", gdemo(dm, t, 1) + "\nSolve the grid. Multiply the number of red cells in the result by the number of squares in the picture.", str(cnt(out, 2) * nshape(sh, "square")), ["arc", "vision", "flow"], image=p)

# fill the computed expectations that depend on more than one truth
for c in CASES:
    if c.id == "c15":
        c.text = "Write a program that turns 'listen' into 6 and 'cat' into 3 and 'a' into 1. Apply it to the spoken digit written as a word."
        w, d = wav(8, "jackson", 2)
        c.audio, c.expect = w, [str(len(words(d)))]
    if c.id == "x11":
        from datetime import date, timedelta
        _, sh = shapes(4)
        c.expect = [(date(2027, 3, 3) + timedelta(days=nshape(sh, "circle"))).strftime("%A")]
    if c.id == "x13":
        _, lab = photo("cassette player", 320)
        c.text = "What is in the picture? Which has more letters, the label or the word 'telescope'?"
        c.expect = [lab if letters(lab) > 9 else "telescope"]

# ---------------------------------------------------------------- single-module regression checks (each module alone)
REGRESS = []
def reg(*a, **k):
    REGRESS.append(C(*a, **k))

for i, (cls, k) in enumerate([("tench", 3), ("church", 9), ("golf ball", 15), ("parachute", 27), ("gas pump", 33), ("French horn", 41)]):
    p, lab = photo(cls, k)
    reg(f"r-vis{i}", "What is in this picture?", lab, ["vision"], image=p)
for i, n in enumerate((0, 5, 14)):
    p, sh = shapes(n)
    reg(f"r-cnt{i}", "How many shapes are in the image?", str(len(sh)), ["vision"], image=p)
for i, (d, s, k) in enumerate([(0, "george", 0), (5, "lucas", 3), (9, "nicolas", 1)]):
    w, _ = wav(d, s, k)
    reg(f"r-aud{i}", "What digit is spoken?", str(d), ["speech"], audio=w)
reg("r-gsm0", "Tom has 3 boxes with 12 apples in each box. How many apples does he have?", "36", ["maths"])
reg("r-gsm1", "A farmer has 20 cows and buys 15 more. How many cows does he have now?", "35", ["maths"])
reg("r-math0", "What is the greatest common divisor of 84 and 126?", "42", ["maths"])
reg("r-math1", "Solve for x: 3x + 7 = 22.", "5", ["maths"])
reg("r-math2", "Compute 2^10 - 24.", "1000", ["maths"])
reg("r-code0", "Write a function from these examples: f(2) = 4, f(5) = 10, f(7) = 14.", "def ", ["code"])
reg("r-code1", "Write a function from these examples: [3, 1, 2] -> [1, 2, 3], [9, 7, 8] -> [7, 8, 9].", "sorted", ["code"])
reg("r-code2", "Write a function from these examples: 'cat' -> 'tac', 'house' -> 'esuoh'. Apply it to 'stressed'.", "desserts", ["code"])
for i, name in enumerate(["flipH", "rec12", "transpose", "scale2"]):
    dm, t, out = G[name]
    reg(f"r-arc{i}", gdemo(dm, t, i % 2) + "\nWhat is the output grid?", grid_text(out), ["arc"])
reg("r-flow0", "How many letters are in the word 'workspace', times 2?", "18", ["flow"])
reg("r-flow1", "My name is Theodora. How many vowels are in my name?", "4", ["flow"])
reg("r-flow2", "[1, 2, 3] -> [2, 3, 4]. [5, 6] -> [6, 7]. What does [10, 20] become?", "[11, 21]", ["flow"])
reg("r-flow3", "What day of the week is July 4, 2027?", "Sunday", ["flow"])


def split(name):
    if name == "regress":
        return REGRESS
    if name == "probes4":
        from ws.probes4 import P4
        return P4
    if name == "wsblind9":
        from ws.cases9 import CASES9
        return CASES9
    if name == "wsblind8":
        from ws.cases8 import CASES8
        return CASES8
    if name == "wsblind7":
        from ws.cases7 import CASES7
        return CASES7
    if name == "heldout6":
        from ws.cases6 import CASES6
        return CASES6
    if name == "heldout5":
        from ws.cases5 import CASES5
        return CASES5
    if name == "heldout4":
        from ws.cases4 import CASES4
        return CASES4
    if name == "heldout3":
        from ws.cases3 import CASES3
        return CASES3
    if name == "heldout2":
        from ws.cases2 import CASES2
        return CASES2
    if name == "probes":
        from ws.probes import PROBES
        return PROBES
    return [c for c in CASES if name in ("all", c.split)]


if __name__ == "__main__":
    from collections import Counter
    print(len(CASES), "cross-module cases:", Counter(c.split for c in CASES), "regression:", len(REGRESS))
    print(Counter(len(set(c.mods)) for c in CASES), "modules per case")
    for c in CASES:
        assert all(e is not None for e in c.expect), c.id
