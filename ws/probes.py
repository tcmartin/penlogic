"""Development probes: extra cross-module questions written after the first dev runs, to find
wording the workspace does not handle yet. They are development data like the dev split (never
reported as a held-out score). Same format as cases.py; uses photos and shapes that the dev and
held-out cases do not use where possible.
"""
from ws.cases import C, photo, shapes, wav, letters, vowels, words, biggest, ncol, nshape, G, gdemo, cnt, nz, grid_text

PROBES = []
def add(*a, **k):
    PROBES.append(C(*a, **k))


p, lab = photo("church", 333)
add("p1", "Tell me what the photo shows and how many letters that word has.", str(letters(lab)), ["vision", "flow"], image=p)
p, lab = photo("gas pump", 350)
add("p2", "What's the class of the picture? Give its length times 10.", str(letters(lab) * 10), ["vision", "flow"], image=p)
p, lab = photo("tench", 360)
add("p3", "Spell the image label in reverse.", lab[::-1].lower(), ["vision", "flow"], image=p)
p, sh = shapes(9)
add("p4", "Count the blue shapes in the image. Multiply the count by 7.", str(ncol(sh, "blue") * 7), ["vision", "flow"], image=p)
p, sh = shapes(13)
add("p5", "How many squares are there in this photo? Add 5 and write the result in words.", words(nshape(sh, "square") + 5), ["vision", "flow"], image=p)
p, sh = shapes(16)
add("p6", "What is the colour of the largest shape? Write it backwards.", biggest(sh)["colour"][::-1], ["vision", "flow"], image=p)
p, sh = shapes(20)
add("p7", "My age is 33. How many circles are in the picture plus my age?", str(nshape(sh, "circle") + 33), ["vision", "flow"], image=p)
w, d = wav(6, "jackson", 4)
add("p8", "Double the spoken digit and add 3.", str(d * 2 + 3), ["speech", "flow"], audio=w)
w, d = wav(9, "lucas", 3)
add("p9", "Which number is said in the recording? Is it odd?", ["yes", f"{d} is odd"] if d % 2 else ["no", f"{d} is even"], ["speech", "flow"], audio=w)
add("p10", "Jo has 5 bags with 8 sweets in each. How many sweets does Jo have? Halve that.", "20", ["maths", "flow"])
add("p11", "Solve 7x = 63 and tell me if x is a multiple of 3.", "yes", ["maths", "flow"])
add("p12", "What is 3 cubed minus 2 squared? Write it in words.", words(23), ["maths", "flow"])
add("p13", "A bus has 40 seats and 13 are empty. How many seats are taken? Add the digits.", "9", ["maths", "flow"])
add("p14", "Write a function from f(3) = 9, f(4) = 12, f(6) = 18. Evaluate it at 11 and add 1.", "34", ["code", "flow"])
add("p15", "Examples: [1, 2] -> 3, [4, 4, 4] -> 12, [0, 9] -> 9. Write code for it and run it on [5, 5, 5, 5]. Is the result even?", "20 is even", ["code", "flow"])
add("p16", "Write a program from these examples: 'red' -> 3, 'green' -> 5, 'blue' -> 4. Apply it to 'yellow' and square the result.", "36", ["code", "flow"])
p, sh = shapes(23)
add("p17", "f(1) = 2, f(2) = 3, f(5) = 6. Write the function and run it on the number of shapes in the picture.", str(len(sh) + 1), ["code", "vision"], image=p)
dm, t, out = G["rec40"]
add("p18", gdemo(dm, t, 1) + "\nWhat is the result for the test grid? Count its non-zero cells and double it.", str(nz(out) * 2), ["arc", "flow"])
dm, t, out = G["flipH2"]
add("p19", gdemo(dm, t) + "\nSolve the puzzle. How many red cells does the output have, plus 10?", str(cnt(out, 2) + 10), ["arc", "flow"])
dm, t, out = G["scale2"]
add("p20", gdemo(dm, t) + "\nWhat is the output grid? How many cells does it have in total?", str(len(out) * len(out[0])), ["arc", "flow"])
w, d = wav(3, "theo", 3)
p, lab = photo("golf ball", 371)
add("p21", "Multiply the spoken digit by the number of vowels in the picture's label.", str(d * vowels(lab)), ["speech", "vision", "flow"], audio=w, image=p)
add("p22", "Compute 12 * 12 - 44. Write a function from f(10) = 1, f(20) = 2, f(50) = 5 and run it on that number.", "10", ["maths", "code"])
p, sh = shapes(3)
add("p23", "Solve x + 4 = 9. How many circles are in the picture? Multiply the two answers.", str(5 * nshape(sh, "circle")), ["maths", "vision", "flow"], image=p)
add("p24", "Ben earns $9 an hour and works 6 hours. How much does he earn? Write it in capital letters as a word.", "FIFTY-FOUR", ["maths", "flow"])
dm, t, out = G["flipV"]
add("p25", gdemo(dm, t) + "\nApply the rule to the test grid. Write a function from f(1) = 10, f(2) = 20, f(3) = 30 and run it on the number of red cells in the result.", str(cnt(out, 2) * 10), ["arc", "code"])

# second batch
p, lab = photo("parachute", 380)
add("p26", "Look at the photo. What is it? Count the letters in its name and subtract 2.", str(letters(lab) - 2), ["vision", "flow"], image=p)
p, lab = photo("French horn", 390)
add("p27", "Which of the ten classes is this image? Give the answer in upper case.", lab.upper(), ["vision", "flow"], image=p)
p, lab = photo("English springer", 395)
add("p28", "How many letters long is the label of this photo? Is that more than 10?", "yes" if letters(lab) > 10 else "no", ["vision", "flow"], image=p)
p, sh = shapes(6)
add("p29", "What is the total number of shapes in the picture, minus the number of triangles?", str(len(sh) - nshape(sh, "triangle")), ["vision", "flow"], image=p)
p, sh = shapes(11)
add("p30", "How many shapes in the picture are yellow? Triple that.", str(ncol(sh, "yellow") * 3), ["vision", "flow"], image=p)
p, sh = shapes(15)
add("p31", "Are there more than 3 shapes in the image?", "yes" if len(sh) > 3 else "no", ["vision", "flow"], image=p)
p, sh = shapes(8)
add("p32", "Name the colour of the biggest shape and count its vowels.", str(vowels(biggest(sh)["colour"])), ["vision", "flow"], image=p)
w, d = wav(1, "nicolas", 2)
add("p33", "What number do you hear? Add 99 to it.", str(d + 99), ["speech", "flow"], audio=w)
w, d = wav(7, "yweweler", 0)
add("p34", "Listen to the recording and write the digit in words, in capital letters.", words(d).upper(), ["speech", "flow"], audio=w)
add("p35", "Kai buys 3 packs of 10 stickers. How many stickers does Kai buy? Is that number even?", ["yes", "30 is even"], ["maths", "flow"])
add("p36", "Work out 9 * 8 + 6, then reverse the digits.", "87", ["maths", "flow"])
add("p37", "Solve 4x - 8 = 12. What is x squared?", "25", ["maths", "flow"])
add("p38", "What is 20% of 50? Multiply it by the number of letters in 'cat'.", "30", ["maths", "flow"])
add("p39", "What is the greatest common divisor of 18 and 24? Write it as a word.", "six", ["maths", "flow"])
add("p40", "Write a function that fits f(0) = 0, f(1) = 2, f(5) = 10. Use it on 13 and write the answer in words.", words(26), ["code", "flow"])
add("p41", "Given ['a', 'b'] -> 2, ['x', 'y', 'z'] -> 3, ['q'] -> 1, write a program and apply it to ['m', 'n', 'o', 'p']. Double the output.", "8", ["code", "flow"])
add("p42", "Learn the rule from 'abc' -> 'cba' and 'hello' -> 'olleh' as code. Apply it to the word 'drawer'.", "reward", ["code", "flow"])
p, lab = photo("chain saw", 400)
add("p43", "Write a function from 'dog' -> 3, 'horse' -> 5, 'ox' -> 2. Run it on the class of this picture.", str(len(lab)), ["code", "vision"], image=p)
dm, t, out = G["transpose"]
add("p44", gdemo(dm, t) + "\nPredict the output grid and count the green cells. Add 4.", str(cnt(out, 3) + 4), ["arc", "flow"])
dm, t, out = G["rec35"]
add("p45", gdemo(dm, t, 1) + "\nSolve the test grid. How many cells are grey? Write the number in words.", words(cnt(out, 5)), ["arc", "flow"])
dm, t, out = G["flipH"]
w, d = wav(2, "george", 0)
add("p46", gdemo(dm, t) + "\nWhat does the test input become? Multiply the number of blue cells in it by the spoken digit.", str(cnt(out, 1) * d), ["arc", "speech", "flow"], audio=w)
add("p47", "Sam had 30 apples and ate 6. How many apples are left? Write a function from f(2) = 1, f(8) = 4, f(10) = 5 and run it on that.", "12", ["maths", "code"])
p, sh = shapes(19)
w, d = wav(4, "jackson", 1)
add("p48", "How many black shapes are in the picture? Add the spoken digit.", str(ncol(sh, "black") + d), ["vision", "speech", "flow"], image=p, audio=w)
add("p49", "My name is Olivia and I am 25. Solve 2x = 10, then add my age to x.", "30", ["maths", "flow"])
add("p50", "Evaluate 2 ^ 5. Is that a multiple of 8? Then write it backwards.", "23", ["maths", "flow"])

# third batch: looser wording
p, lab = photo("garbage truck", 410)
add("p51", "hey, what's in this pic? and how many vowels does that have", str(vowels(lab)), ["vision", "flow"], image=p)
p, sh = shapes(5)
add("p52", "count all the shapes you can see in the image then multiply by 100", str(len(sh) * 100), ["vision", "flow"], image=p)
p, sh = shapes(17)
add("p53", "How many orange shapes are in the image? Then add the number of squares in it.", str(ncol(sh, "orange") + nshape(sh, "square")), ["vision", "flow"], image=p)
w, d = wav(0, "lucas", 4)
add("p54", "What's the spoken number plus 12, times 2?", str((d + 12) * 2), ["speech", "flow"], audio=w)
add("p55", "If a pizza has 8 slices and 3 friends each eat 2 slices, how many slices are left? Write it out in words.", "two", ["maths", "flow"])
add("p56", "Please solve 10x + 5 = 55. Then tell me what x times 4 is.", "20", ["maths", "flow"])
add("p57", "Find the lcm of 4 and 10, then count the letters in that number spelled out.", str(letters(words(20))), ["maths", "flow"])
add("p58", "Here are some examples: 2 -> 6, 3 -> 9, 10 -> 30. Write the function, then use it on 7.", "21", ["code", "flow"])
add("p59", "Make a function from these: 'ab' -> 'ba', 'xyz' -> 'zyx'. What does it give for 'stop'?", "pots", ["code", "flow"])
dm, t, out = G["rec12"]
add("p60", gdemo(dm, t) + "\nCan you solve this grid? Tell me how many red cells the answer has.", str(cnt(out, 2)), ["arc", "flow"])
dm, t, out = G["flipV"]
add("p61", gdemo(dm, t) + "\nWhat's the output? Count the cells that aren't black.", str(nz(out)), ["arc", "flow"])
p, lab = photo("gas pump", 420)
add("p62", "I'm 50 years old. Subtract the length of the photo's label from my age.", str(50 - letters(lab)), ["vision", "flow"], image=p)
