"""Second held-out set, written after the first held-out run (workspace-freeze-1) and before any
further development. All of it is held-out: score it once, at the end of the second round.
It reuses the helpers and ground truth of cases.py, with photos, recordings and grid tasks that
cases.py and probes.py do not use, and with wording styles the first sets did not try on purpose
(lower case, inverted questions, comparisons, references to earlier answers, longer chains).
"""
from ws.cases import (C, photo, shapes, wav, letters, vowels, words, biggest, ncol, nshape, gdemo, cnt, nz,
                      grid_text, flipH, flipV, transpose, recolour, scale2)

G2 = {}
def _task(name, f, demos, test):
    G2[name] = ([(d, f(d)) for d in demos], test, f(test))

rot180 = lambda g: flipV(flipH(g))
_task("rot180", rot180, [[[1, 0, 0], [0, 2, 0], [0, 0, 0]], [[0, 3, 3], [0, 0, 0], [4, 0, 0]]], [[2, 2, 0], [0, 1, 0], [0, 0, 1]])
_task("rec27", recolour(2, 7), [[[2, 0, 2], [0, 2, 1]], [[2, 2, 0], [3, 0, 2]]], [[2, 1, 2], [2, 0, 0], [1, 2, 2]])
_task("flipV2", flipV, [[[5, 5, 0, 0], [0, 0, 0, 0], [0, 0, 6, 6]], [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2]]], [[3, 3, 3, 0], [0, 0, 0, 0], [0, 4, 0, 0]])
_task("transpose2", transpose, [[[1, 1, 0], [0, 0, 0], [2, 0, 0]], [[0, 0, 3], [0, 4, 0], [0, 0, 0]]], [[1, 0, 2], [1, 0, 0], [0, 0, 3]])
_task("scale2b", scale2, [[[3, 0], [0, 0]], [[0, 1], [1, 0]]], [[4, 4], [0, 2]])

CASES2 = []
def add(*a, **k):
    CASES2.append(C(*a, **k))


# ---------------------------------------------------------------- photos
p, lab = photo("church", 430)
add("h1", "what's this a picture of, and how many letters is it?", str(letters(lab)), ["vision", "flow"], image=p)
p, lab = photo("tench", 433)
add("h2", "Give me the photo's label backwards in capital letters.", lab[::-1].upper(), ["vision", "flow"], image=p)
p, lab = photo("golf ball", 436)
add("h3", "How many vowels does the image's label contain? Multiply that by 6.", str(vowels(lab) * 6), ["vision", "flow"], image=p)
p, lab = photo("French horn", 439)
add("h4", "Is the label of this photo longer than 8 letters?", "yes" if letters(lab) > 8 else "no", ["vision", "flow"], image=p)
p, lab = photo("parachute", 442)
add("h5", "Take the name of the object in the picture, count its letters and subtract 3. Is the result even or odd?",
    f"{letters(lab) - 3} is {'even' if (letters(lab) - 3) % 2 == 0 else 'odd'}", ["vision", "flow"], image=p)
p, lab = photo("gas pump", 445)
add("h6", "My name is Theo. Which is longer, my name or the label of this image?", lab if letters(lab) > 4 else "Theo", ["vision", "flow"], image=p)
p, lab = photo("chain saw", 448)
add("h7", "Count the letter 'a' in the class of this photo, then add 40.", str(lab.lower().count("a") + 40), ["vision", "flow"], image=p)
p, lab = photo("garbage truck", 451)
add("h8", "Classify this image and write the number of letters in the label as a word.", words(letters(lab)), ["vision", "flow"], image=p)
p, lab = photo("cassette player", 454)
add("h9", "I'm 21. What is my age minus the number of letters in the picture's class?", str(21 - letters(lab)), ["vision", "flow"], image=p)
p, lab = photo("English springer", 457)
add("h10", "What kind of thing is in this photo? Tell me the number of vowels in it, squared.", str(vowels(lab) ** 2), ["vision", "flow"], image=p)

# ---------------------------------------------------------------- shape pictures
p, sh = shapes(0)
add("h11", "how many triangles are in this picture? add 9 to that", str(nshape(sh, "triangle") + 9), ["vision", "flow"], image=p)
p, sh = shapes(2)
add("h12", "Count the shapes in the image. Then write that number backwards in words.", words(len(sh))[::-1], ["vision", "flow"], image=p)
p, sh = shapes(4)
add("h13", "How many purple shapes are in the picture, times the number of green ones?", str(ncol(sh, "purple") * ncol(sh, "green")), ["vision", "flow"], image=p)
p, sh = shapes(7)
add("h14", "What colour is the largest shape in the picture? Spell it in capital letters.", biggest(sh)["colour"].upper(), ["vision", "flow"], image=p)
p, sh = shapes(10)
add("h15", "Are there more than 5 shapes in the picture?", "yes" if len(sh) > 5 else "no", ["vision", "flow"], image=p)
p, sh = shapes(12)
add("h16", "How many squares are in the image? What is that number cubed?", str(nshape(sh, "square") ** 3), ["vision", "flow"], image=p)
p, sh = shapes(14)
add("h17", "What is the colour of the biggest thing in the image, and how many letters does it have?", str(letters(biggest(sh)["colour"])), ["vision", "flow"], image=p)
p, sh = shapes(18)
add("h18", "My favourite number is 4. Multiply the number of shapes in the image by my favourite number.", str(len(sh) * 4), ["vision", "flow"], image=p)
p, sh = shapes(21)
add("h19", "How many different colours does the picture have? Is that number odd?", ["yes", f"{len({s['colour'] for s in sh})} is odd"] if len({s['colour'] for s in sh}) % 2 else ["no", f"{len({s['colour'] for s in sh})} is even"], ["vision", "flow"], image=p)
p, sh = shapes(23)
add("h20", "How many circles are there in the image, minus the number of squares?", str(nshape(sh, "circle") - nshape(sh, "square")), ["vision", "flow"], image=p)

# ---------------------------------------------------------------- speech
w, d = wav(0, "jackson", 1)
add("h21", "What digit does the recording say? Add 50 and halve the result.", str((d + 50) // 2) if (d + 50) % 2 == 0 else str((d + 50) / 2), ["speech", "flow"], audio=w)
w, d = wav(3, "george", 4)
add("h22", "Write the spoken digit as a word in capital letters.", words(d).upper(), ["speech", "flow"], audio=w)
w, d = wav(6, "nicolas", 2)
add("h23", "Is the number in the audio a multiple of 3?", "yes" if d % 3 == 0 else "no", ["speech", "flow"], audio=w)
w, d = wav(7, "lucas", 4)
add("h24", "Multiply the spoken number by itself, then subtract 9.", str(d * d - 9), ["speech", "flow"], audio=w)
w, d = wav(8, "theo", 1)
add("h25", "Write a function from f(1) = 4, f(2) = 5, f(10) = 13. What does it give for the spoken digit?", str(d + 3), ["speech", "code"], audio=w)
w, d = wav(9, "george", 3)
add("h26", "A box has 2 rows of 5 eggs. How many eggs are in the box? Subtract the spoken digit.", str(10 - d), ["speech", "maths", "flow"], audio=w)

# ---------------------------------------------------------------- maths
add("h27", "Solve 6x - 4 = 20 and write x in words.", "four", ["maths", "flow"])
add("h28", "What is 25% of 80? Is it a multiple of 5?", "yes", ["maths", "flow"])
add("h29", "A class has 4 groups of 7 students. How many students are there? Write the answer backwards.", "82", ["maths", "flow"])
add("h30", "What is 11 squared? Add up its digits.", "4", ["maths", "flow"])
add("h31", "Compute 3 * (4 + 5) and then double it, in words.", words(54), ["maths", "flow"])
add("h32", "What is the least common multiple of 9 and 12? What day of the week is that many days after June 1, 2027?", None, ["maths", "flow"])
add("h33", "Leo has 45 cards and gives away 15. How many cards does he have left? Is that greater than 25?", "yes", ["maths", "flow"])
add("h34", "solve x/3 = 7, then subtract 1", "20", ["maths", "flow"])
add("h35", "How many divisors does 28 have? Multiply that by the number of letters in 'seven'.", str(6 * 5), ["maths", "flow"])
add("h36", "My age is 18. What is 2 to the power of 5, minus my age?", "14", ["maths", "flow"])

# ---------------------------------------------------------------- code
add("h37", "Write a function that fits these examples: f(1) = 1, f(2) = 8, f(3) = 27. Run it on 4, then write the answer in words.", words(64), ["code", "flow"])
add("h38", "Here's a rule: [1, 2, 3] -> [3, 2, 1], [7, 8] -> [8, 7]. Write code for it and apply it to [4, 5, 6]. What's the last number of the result?", "4", ["code", "flow"])
add("h39", "Examples: 'sun' -> 'SUN', 'moon' -> 'MOON'. Write the function and apply it to 'star', then reverse the result.", "rats", ["code", "flow"])
add("h40", "Learn a function from [2, 9, 4] -> 2, [8, 3] -> 3, [5, 6, 7] -> 5. Apply it to [10, 4, 12]. Is the answer even?", ["yes", "4 is even"], ["code", "flow"])
add("h41", "Write code that maps 'apple' to 2 and 'tree' to 2 and 'banana' to 3. How many vowels... no wait, just run it on 'education'.", "5", ["code", "flow"])
add("h42", "f(2) = 6, f(4) = 10, f(7) = 16. Write the function. What is f(20) minus 2?", "40", ["code", "flow"])
p, lab = photo("tench", 460)
add("h43", "Write a function from 'ab' -> 'ba', 'stop' -> 'pots'. Apply it to the label of the picture, in capitals.", lab[::-1].upper(), ["code", "vision", "flow"], image=p)
p, sh = shapes(6)
add("h44", "Write a function from f(1) = 100, f(2) = 200, f(3) = 300. Run it on the number of shapes in the picture.", str(len(sh) * 100), ["code", "vision"], image=p)

# ---------------------------------------------------------------- grids
dm, t, out = G2["rot180"]
add("h45", gdemo(dm, t) + "\nApply the rule to the test input. How many blue cells does the output have? Add 30.", str(cnt(out, 1) + 30), ["arc", "flow"])
dm, t, out = G2["rec27"]
add("h46", gdemo(dm, t, 1) + "\nWhat is the output for the test grid? Count the orange cells and write the count in words.", words(cnt(out, 7)), ["arc", "flow"])
dm, t, out = G2["flipV2"]
add("h47", gdemo(dm, t) + "\nSolve the grid. How many green cells are in the result, times 4?", str(cnt(out, 3) * 4), ["arc", "flow"])
dm, t, out = G2["transpose2"]
add("h48", gdemo(dm, t, 1) + "\nWhat does the test grid turn into? What is the sum of its first row?", str(sum(out[0])), ["arc", "flow"])
dm, t, out = G2["scale2b"]
add("h49", gdemo(dm, t) + "\nPredict the output grid. How many yellow cells does it have? Is that a multiple of 4?", "yes" if cnt(out, 4) % 4 == 0 else "no", ["arc", "flow"])
dm, t, out = G2["rot180"]
p, sh = shapes(11)
add("h50", gdemo(dm, t, 1) + "\nSolve the grid, then add the number of red cells in the output to the number of yellow shapes in the picture.", str(cnt(out, 2) + ncol(sh, "yellow")), ["arc", "vision", "flow"], image=p)
dm, t, out = G2["rec27"]
w, d = wav(5, "theo", 0)
add("h51", gdemo(dm, t) + "\nApply the rule to the test input. Multiply the number of non-zero cells in the output by the spoken digit.", str(nz(out) * d), ["arc", "speech", "flow"], audio=w)

# ---------------------------------------------------------------- chains over three modules
p, lab = photo("parachute", 463)
w, d = wav(4, "yweweler", 1)
add("h52", "Take the number of letters in the photo's label, add the spoken digit, and write the total in words.", words(letters(lab) + d), ["vision", "speech", "flow"], image=p, audio=w)
p, sh = shapes(13)
add("h53", "Solve 3x = 15. Multiply x by the number of purple shapes in the picture.", str(5 * ncol(sh, "purple")), ["maths", "vision", "flow"], image=p)
add("h54", "Nina buys 6 bags of 4 oranges. How many oranges does she buy? Write a function from f(2) = 3, f(5) = 6, f(9) = 10 and run it on that number.", "25", ["maths", "code"])
p, lab = photo("church", 466)
add("h55", "Write a function from 'hi' -> 2, 'tree' -> 4, 'a' -> 1. Run it on the class name of the image and multiply by 3.", str(len(lab) * 3), ["code", "vision", "flow"], image=p)
w, d = wav(7, "jackson", 2)
add("h56", "What is 4 cubed? Subtract the spoken digit from it, then tell me if the result is odd or even.", f"{64 - d} is {'even' if (64 - d) % 2 == 0 else 'odd'}", ["maths", "speech", "flow"], audio=w)
dm, t, out = G2["flipV2"]
add("h57", gdemo(dm, t) + "\nApply the rule to the test input and count the yellow cells in the output. Write a function from f(1) = 7, f(2) = 14, f(3) = 21 and run it on that count.", str(cnt(out, 4) * 7), ["arc", "code"])
p, sh = shapes(16)
w, d = wav(1, "yweweler", 3)
add("h58", "How many shapes are in the picture? Add the spoken digit and square the result.", str((len(sh) + d) ** 2), ["vision", "speech", "flow"], image=p, audio=w)
add("h59", "I am 35 years old. A book costs $7. How much do 3 books cost? Subtract that from my age.", "14", ["maths", "flow"])
p, lab = photo("golf ball", 469)
add("h60", "What does this picture show? Write a function from 'cat' -> 'c', 'dog' -> 'd', 'emu' -> 'e' and apply it to that label.", lab[0].lower(), ["vision", "code"], image=p)

for c in CASES2:
    if c.id == "h32":
        from datetime import date, timedelta
        c.expect = [(date(2027, 6, 1) + timedelta(days=36)).strftime("%A")]


if __name__ == "__main__":
    from collections import Counter
    print(len(CASES2), "cases;", Counter(len(set(c.mods)) for c in CASES2), "modules per case")
    for c in CASES2:
        assert all(e is not None for e in c.expect), c.id
