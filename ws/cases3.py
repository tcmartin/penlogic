"""Third, blind cross-module test set (60 cases), written without reading the workspace code.

Every case needs two or more skills. Expected answers come from ground truth only: the
Imagenette folder label, the shape pictures' JSON, the spoken digit in the file name, and grid
rules defined in this file. Nothing here was computed from any module's output.
"""
import math
from datetime import date, timedelta
from ws.cases import (C, photo, shapes, wav, letters, vowels, words, biggest, ncol, nshape, gdemo,
                      cnt, nz, grid_text, flipH, flipV, transpose, recolour, scale2)

CASES3 = []
def add(*a, **k):
    CASES3.append(C(*a, **k))


def yn(cond, yes_text=None, no_text=None):
    """Accept 'yes'/'no' and, if given, a full-sentence form of the same answer."""
    out = ["yes" if cond else "no"]
    extra = yes_text if cond else no_text
    if extra:
        out.append(extra)
    return out


def parity(n):
    p = "even" if n % 2 == 0 else "odd"
    return [f"{n} is {p}", p]


def task(f, demos, test):
    return [(d, f(d)) for d in demos], test, f(test)


DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# ---------------------------------------------------------------- photos (10)
p, lab = photo("church", 501)
add("t1", "what's in this photo? take the number of letters in it and double it", str(letters(lab) * 2), ["vision", "flow"], image=p)

p, lab = photo("tench", 517)
add("t2", "Could you tell me what this picture shows, spelled backwards?", lab[::-1], ["vision", "flow"], image=p)

p, lab = photo("parachute", 533)
add("t3", "Name the object in the image. How many consonants does that word have?", str(letters(lab) - vowels(lab)), ["vision", "flow"], image=p)

p, lab = photo("golf ball", 548)
add("t4", "is the name of the thing in this picture longer than 7 letters?",
    yn(letters(lab) > 7), ["vision", "flow"], image=p)

p, lab = photo("gas pump", 562)
add("t5", "What's pictured here? Please answer in capital letters.", lab.upper(), ["vision", "flow"], image=p)

p, lab = photo("French horn", 579)
add("t6", "Count the vowels in the class of this image and give me the answer as a word.", words(vowels(lab)), ["vision", "flow"], image=p)

p, lab = photo("chain saw", 594)
add("t7", "I'm 35. What object is in this photo, and what do you get if you add its letter count to my age?", str(letters(lab) + 35), ["vision", "flow"], image=p)

p, lab = photo("garbage truck", 611)
add("t8", "Look at these examples: 'apple' -> 'ap', 'river' -> 'ri', 'moon' -> 'mo'. Write a function that does this and run it on the label of the photo.",
    lab[:2], ["vision", "code"], image=p)

p, lab = photo("cassette player", 630)
n = letters(lab)
add("t9", "Is the number of letters in this photo's label a multiple of 7?",
    yn(n % 7 == 0, f"{n} is a multiple of 7", f"{n} is not a multiple of 7"), ["vision", "flow"], image=p)

p, lab = photo("English springer", 655)
add("t10", "Find the greatest common divisor of 12 and the number of letters in what this picture shows.",
    str(math.gcd(12, letters(lab))), ["vision", "maths"], image=p)

# ---------------------------------------------------------------- shape pictures (10)
p, sh = shapes(0)
add("t11", "how many shapes are there in this image? add 13 to that", str(len(sh) + 13), ["vision", "flow"], image=p)

p, sh = shapes(3)
add("t12", "Please count the red shapes in this picture and write the number in words.", words(ncol(sh, "red")), ["vision", "flow"], image=p)

p, sh = shapes(5)
add("t13", "Which kind of shape is the biggest one in the picture? How many letters does the name of that shape have?",
    str(letters(biggest(sh)["shape"])), ["vision", "flow"], image=p)

p, sh = shapes(7)
add("t14", "Are there more circles than triangles in this image?",
    yn(nshape(sh, "circle") > nshape(sh, "triangle")), ["vision", "flow"], image=p)

p, sh = shapes(9)
add("t15", "How many blue shapes can you see? Multiply that by 7 and then take away 2.", str(ncol(sh, "blue") * 7 - 2), ["vision", "flow"], image=p)

p, sh = shapes(11)
add("t16", "Write a function from these examples: f(1) = 4, f(2) = 7, f(5) = 16. Then run it on the number of squares in the picture.",
    str(3 * nshape(sh, "square") + 1), ["vision", "code"], image=p)

p, sh = shapes(13)
add("t17", "what colour is the largest shape? give me that colour backwards in capitals",
    biggest(sh)["colour"][::-1].upper(), ["vision", "flow"], image=p)

p, sh = shapes(16)
add("t18", "A teacher hands out 3 stickers for every shape in this picture. How many stickers does she hand out?",
    str(len(sh) * 3), ["vision", "maths"], image=p)

p, sh = shapes(20)
add("t19", "How many of the shapes in the picture are not green?", str(len(sh) - ncol(sh, "green")), ["vision", "flow"], image=p)

p, sh = shapes(23)
s = nshape(sh, "circle") + nshape(sh, "square")
add("t20", "Add up the circles and the squares in this image. Is the total odd?",
    yn(s % 2 == 1, f"{s} is odd", f"{s} is even"), ["vision", "flow"], image=p)

# ---------------------------------------------------------------- spoken digits (8)
w, d = wav(6, "lucas", 2)
add("t21", "what number do you hear? multiply it by 9", str(d * 9), ["speech", "flow"], audio=w)

w, d = wav(0, "theo", 1)
add("t22", "Listen to the clip and add 45 to the number in it.", str(d + 45), ["speech", "flow"], audio=w)

w, d = wav(7, "nicolas", 0)
add("t23", "Write the digit from the recording as a word. How many vowels are in that word?", str(vowels(words(d))), ["speech", "flow"], audio=w)

w, d = wav(9, "yweweler", 3)
add("t24", "Is the number said in this recording greater than 5?", yn(d > 5), ["speech", "flow"], audio=w)

w, d = wav(4, "george", 3)
add("t25", "Each box holds as many eggs as the number spoken in the audio. How many eggs are in 12 boxes?", str(d * 12), ["speech", "maths"], audio=w)

w, d = wav(3, "theo", 3)
add("t26", "Write a function that fits f(1) = 1, f(2) = 8, f(4) = 64. What does it return for the number spoken in the recording?",
    str(d ** 3), ["speech", "code"], audio=w)

w, d = wav(8, "george", 0)
add("t27", "If today is Wednesday, what day of the week will it be after the number of days said in this clip?",
    DAYS[(2 + d) % 7], ["speech", "flow"], audio=w)

w, d = wav(2, "lucas", 4)
add("t28", "Write the number you hear in capital letters, as a word.", words(d).upper(), ["speech", "flow"], audio=w)

# ---------------------------------------------------------------- maths (10)
add("t29", "Jake has 14 marbles. He buys 3 bags with 8 marbles in each. How many marbles does he have now? Write it in words.",
    words(14 + 3 * 8), ["maths", "flow"])

x = (45 + 4) // 7
add("t30", "solve 7x - 4 = 45. is x odd?", yn(x % 2 == 1, f"{x} is odd", f"{x} is even"), ["maths", "flow"])

l = math.lcm(9, 12)
add("t31", "What is the least common multiple of 9 and 12? Which day of the week is that many days after June 1, 2027?",
    (date(2027, 6, 1) + timedelta(days=l)).strftime("%A"), ["maths", "flow"])

v = 85 * 20 // 100
add("t32", "Work out 20% of 85, then tell me whether the answer is a multiple of 17.",
    yn(v % 17 == 0, f"{v} is a multiple of 17", f"{v} is not a multiple of 17"), ["maths", "flow"])

v = 3 ** 4 + 2 ** 5
add("t33", "Compute 3^4 + 2^5 and write the result in words.", [words(v), words(v).replace(" and ", " ")], ["maths", "flow"])

v = 2 * 14 + 3 * 6
add("t34", "A train ticket costs $14 and a bus ticket costs $6. Ana buys 2 train tickets and 3 bus tickets. How much does she spend? Now reverse the digits of that amount.",
    str(v)[::-1], ["maths", "flow"])

add("t35", "My name is Priya. What's the gcd of 48 and 180, multiplied by the number of letters in my name?",
    str(math.gcd(48, 180) * letters("Priya")), ["maths", "flow"])

x = 28 // 4 + 2
add("t36", "Solve 4(x - 2) = 28. Is x bigger than 10?", yn(x > 10), ["maths", "flow"])

v = 120 - 120 * 35 // 100
add("t37", "Sam saved $120 and spent 35% of it on a game. How much money does he have left? Is that more than $75?",
    yn(v > 75), ["maths", "flow"])

v = 5 * (13 - 6) + 2 ** 4
add("t38", "Evaluate 5 * (13 - 6) + 2^4 and give me the digits of the result in reverse order.", str(v)[::-1], ["maths", "flow"])

# ---------------------------------------------------------------- code (10)
add("t39", "f(0) = 3, f(1) = 5, f(4) = 11. figure out the function and tell me f(20) in words", words(2 * 20 + 3), ["code", "flow"])

r = [v for v in [11, 12, 13, 14, 15, 16] if v % 2 == 0]
add("t40", "Here are some examples: [1, 2, 3, 4] -> [2, 4], [5, 6, 7, 8, 10] -> [6, 8, 10], [9, 3] -> []. Write a function that does this and run it on [11, 12, 13, 14, 15, 16]. How many numbers are in the result?",
    str(len(r)), ["code", "flow"])

add("t41", "Please write a function that matches these examples: 'sun' -> 1, 'apple' -> 2, 'sky' -> 0, 'banana' -> 3. Apply it to 'education' and double the result.",
    str(vowels("education") * 2), ["code", "flow"])

v = 9 ** 2 + 1
add("t42", "Learn a function from f(1) = 2, f(2) = 5, f(3) = 10, f(4) = 17. Is f(9) even?",
    yn(v % 2 == 0, f"{v} is even", f"{v} is odd"), ["code", "flow"])

lst = [12, 30, 7, 19]
add("t43", "Write code for this rule: [3, 9, 4] -> 6, [10, 2] -> 8, [5, 5, 7] -> 2. What does it give for [12, 30, 7, 19]? Write the answer in words.",
    words(max(lst) - min(lst)), ["code", "flow"])

p, lab = photo("parachute", 640)
add("t44", "Examples: 'window' -> 'dow', 'basket' -> 'ket', 'pencil' -> 'cil'. Write a function for this and apply it to the class name of the picture.",
    lab[-3:], ["code", "vision"], image=p)

p, sh = shapes(14)
add("t45", "Write a function from these examples: [2, 5] -> 10, [3, 4, 2] -> 24, [7] -> 7. Then apply it to a list holding the number of shapes in the picture and the number 3.",
    str(len(sh) * 3), ["code", "vision"], image=p)

x = (37 - 2) // 5
add("t46", "First solve 5x + 2 = 37. Then write a function from f(2) = 1, f(5) = 4, f(10) = 9 and run it on x.",
    str(x - 1), ["maths", "code"])

v = sum(int(c) for c in "98765")
add("t47", "Given these examples: 12 -> 3, 405 -> 9, 7 -> 7, write a function. What does it give for 98765, and is the result a multiple of 5?",
    yn(v % 5 == 0, f"{v} is a multiple of 5", f"{v} is not a multiple of 5"), ["code", "flow"])

add("t48", "I am 23 years old. Write a function from f(1) = 10, f(2) = 20, f(3) = 30 and apply it to my age.", str(23 * 10), ["code", "flow"])

# ---------------------------------------------------------------- ARC-style grids (8)
dm, t, out = task(flipH, [[[3, 3, 0], [0, 0, 4], [0, 0, 0]], [[1, 0, 2], [0, 6, 0], [0, 0, 0]]], [[3, 0, 0], [3, 3, 1], [0, 0, 3]])
add("t49", gdemo(dm, t) + "\nApply the same rule to the test input. How many non-zero cells are in the first column of the output? Add 6 to that.",
    str(sum(r[0] != 0 for r in out) + 6), ["arc", "flow"])

dm, t, out = task(flipV, [[[1, 0], [0, 0], [2, 2]], [[0, 4], [4, 0], [0, 0]]], [[5, 0], [0, 5], [5, 5], [0, 0]])
s = sum(out[1])
add("t50", gdemo(dm, t, 1) + "\nwhat does the test grid turn into? add up the numbers in its second row and tell me if that sum is even or odd",
    parity(s), ["arc", "flow"])

dm, t, out = task(recolour(2, 7), [[[2, 0, 2], [0, 2, 1]], [[1, 2], [2, 2]]], [[2, 2, 0], [0, 3, 2], [2, 0, 2]])
add("t51", gdemo(dm, t) + "\nSolve the puzzle for the test input. Count the orange cells in your answer and multiply by 3.",
    str(cnt(out, 7) * 3), ["arc", "flow"])

dm, t, out = task(transpose, [[[1, 2, 3], [0, 0, 0]], [[0, 4], [5, 6]]], [[7, 0, 8], [9, 1, 0]])
add("t52", gdemo(dm, t, 1) + "\nWhat is the sum of the numbers in the last row of the output grid? Please write it as a word.",
    words(sum(out[-1])), ["arc", "flow"])

dm, t, out = task(scale2, [[[1, 2]], [[3], [0]]], [[8, 0], [8, 4]])
add("t53", gdemo(dm, t) + "\nApply the rule to the test grid. How many light blue cells does the result have, minus 1?",
    str(cnt(out, 8) - 1), ["arc", "flow"])

f6 = lambda g: flipH(recolour(1, 6)(g))
dm, t, out = task(f6, [[[1, 0, 0], [0, 1, 2]], [[1, 1, 3], [0, 0, 1]]], [[1, 0, 4], [2, 1, 1], [0, 0, 1]])
s = sum(out[0])
add("t54", gdemo(dm, t) + "\nWork out the output for the test input. Add up its top row. Is that sum a multiple of 5?",
    yn(s % 5 == 0, f"{s} is a multiple of 5", f"{s} is not a multiple of 5"), ["arc", "flow"])

dm, t, out = task(recolour(5, 2), [[[5, 0], [0, 5]], [[5, 5, 3]]], [[5, 1, 5], [0, 5, 5], [2, 0, 0]])
add("t55", gdemo(dm, t, 1) + "\nSolve the test grid. Each red cell in the output is worth 4 points, and there is a bonus of 3 points on top. What is the total score?",
    str(cnt(out, 2) * 4 + 3), ["arc", "maths"])

rot = lambda g: flipV(flipH(g))
dm, t, out = task(rot, [[[1, 2], [0, 0]], [[3, 0, 0], [0, 0, 4]]], [[6, 0, 7], [0, 0, 0], [8, 0, 9]])
w, d = wav(7, "jackson", 4)
add("t56", gdemo(dm, t) + "\nTake the number in the top-left cell of the output and multiply it by the digit spoken in the recording.",
    str(out[0][0] * d), ["arc", "speech"], audio=w)

# ---------------------------------------------------------------- three skills (4)
p, lab = photo("golf ball", 677)
w, d = wav(5, "jackson", 1)
add("t57", "How many letters are in the label of this photo? Multiply that by the number in the audio, then subtract 4.",
    str(letters(lab) * d - 4), ["vision", "speech", "maths"], image=p, audio=w)

p, sh = shapes(21)
add("t58", "Write a function from f(1) = 1, f(2) = 3, f(3) = 5. Run it on the number of shapes in the image and write the result in words.",
    words(2 * len(sh) - 1), ["vision", "code", "flow"], image=p)

dm, t, out = task(recolour(3, 1), [[[3, 0], [0, 3]], [[3, 3, 4]]], [[3, 1, 0], [0, 3, 3]])
x = (10 + 5) // 3
s = cnt(out, 1) + x
add("t59", gdemo(dm, t) + "\nApply the rule and count the blue cells in the output. Solve 3x - 5 = 10 and add x to that count. Is the total a multiple of 4?",
    yn(s % 4 == 0, f"{s} is a multiple of 4", f"{s} is not a multiple of 4"), ["arc", "maths", "flow"])

p, sh = shapes(18)
w, d = wav(6, "yweweler", 0)
add("t60", "How many triangles are in the picture? Add the digit from the recording to it, then find the least common multiple of that sum and 4.",
    str(math.lcm(nshape(sh, "triangle") + d, 4)), ["vision", "speech", "maths"], image=p, audio=w)


if __name__ == "__main__":
    import sys
    from collections import Counter
    print(len(CASES3), "cases:", Counter(c.split for c in CASES3))
    print(Counter(len(set(c.mods)) for c in CASES3), "modules per case")
    print(Counter(tuple(sorted(c.mods)) for c in CASES3))
    ids = [c.id for c in CASES3]
    assert len(ids) == len(set(ids)) == 60, ids
    for c in CASES3:
        assert all(e is not None for e in c.expect), c.id
        assert len(set(c.mods)) >= 2, c.id
        for f in (c.image, c.audio):
            assert f is None or __import__("os").path.exists(f), (c.id, f)
    if "-v" in sys.argv:
        for c in CASES3:
            print(c.id, c.expect)
