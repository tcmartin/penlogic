"""Round-four development probes, written by the workspace author after building the blackboard,
chart and settle loop (so they overstate generality; use them to find crashes and gaps, not to claim
results). Expected answers come from ground truth only.
"""
import math
from datetime import date, timedelta
from ws.cases import (C, photo, shapes, wav, letters, vowels, words, biggest, ncol, nshape, gdemo, cnt, nz,
                      flipH, flipV, transpose, recolour, scale2)

P4 = []
add = lambda *a, **k: P4.append(C(*a, **k))
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

p, sh = shapes(3)
add("q1", "Are there fewer circles than squares in this picture?",
    ["yes" if nshape(sh, "circle") < nshape(sh, "square") else "no"], ["vision", "flow"], image=p)
p, sh = shapes(7)
add("q2", "What's the total of the triangles and the circles shown here? Multiply that by 3.",
    str(3 * (nshape(sh, "triangle") + nshape(sh, "circle"))), ["vision", "flow"], image=p)
p, sh = shapes(11)
add("q3", "Which colour is the largest shape in the image? Spell it backwards.",
    biggest(sh)["colour"][::-1], ["vision", "flow"], image=p)
w, d = wav(5, "george", 1)
add("q4", "Say today is Monday. What weekday will it be the number of days from now that you hear in the recording?",
    DAYS[(0 + d) % 7], ["speech", "flow"], audio=w)
w, d = wav(8, "jackson", 2)
add("q5", "I bought 3 notebooks at $4 each and paid with a $20 bill. How much change did I get? Then add the number in the audio clip.",
    str(20 - 12 + d), ["maths", "speech"], audio=w)
dm, t = [[[1, 2, 0], [0, 0, 0]], [[0, 3, 4], [5, 0, 0]]], [[6, 0, 7], [0, 8, 0]]
out = flipH(t)
add("q6", gdemo([(a, flipH(a)) for a in dm], t) + "\nWhat is the number in the bottom-right cell of the output? Is it prime?",
    ["yes" if out[-1][-1] in (2, 3, 5, 7) else "no"], ["arc", "flow"])
dm, t = [[[1, 0], [0, 1]], [[2, 2], [0, 0]]], [[3, 0], [4, 5]]
out = transpose(t)
add("q7", gdemo([(a, transpose(a)) for a in dm], t, 1) + "\nSolve it, then give me the numbers in the second column of the result in reverse order.",
    str(list(reversed([r[1] for r in out]))), ["arc", "flow"])
add("q8", "Examples: 'cat' -> 'cats', 'dog' -> 'dogs', 'tree' -> 'trees'. Learn the rule and apply it to the word 'lamp'. How many letters does the result have?",
    "5", ["code", "flow"])
p, lab = photo("golf ball", 321)
add("q9", "Here is a photo. Take what it shows, and tell me how many vowels it has, times 4.",
    str(vowels(lab) * 4), ["vision", "flow"], image=p)
add("q10", "f(2) = 7, f(3) = 10, f(5) = 16. What is f(10)? Subtract 11 from it and say the result in words.",
    words(3 * 10 + 1 - 11), ["code", "flow"])
p, sh = shapes(14)
w, d = wav(3, "lucas", 3)
add("q11", "Count the shapes in the image and the digit spoken in the recording. Which one is bigger?",
    [str(max(len(sh), d))], ["vision", "speech", "flow"], image=p, audio=w)
add("q12", "What comes next in 4, 8, 16, 32, 64? Is that number a multiple of 64?",
    ["yes", "128 is a multiple of 64"], ["maths", "flow"])
p, sh = shapes(16)
add("q13", "Find the gcd of 18 and the number of shapes in the picture.",
    str(math.gcd(18, len(sh))), ["vision", "maths"], image=p)
dm, t = [[[1, 1, 0]], [[0, 1, 0]]], [[1, 0, 1], [1, 1, 1]]
f4 = recolour(1, 4)
add("q14", gdemo([(a, f4(a)) for a in dm], t) + "\nHow many yellow cells does the output have? Add the number of rows of the test input.",
    str(cnt(f4(t), 4) + 2), ["arc", "flow"])
w, d = wav(2, "nicolas", 0)
add("q15", "Take the number from the voice recording, square it, and then add 10. Is the answer even?",
    ["yes" if (d * d + 10) % 2 == 0 else "no"], ["speech", "flow"], audio=w)
p, sh = shapes(19)
add("q16", "If each shape in this picture costs $3, how much do all of them cost together?",
    str(3 * len(sh)), ["vision", "maths"], image=p)
add("q17", "Solve 2(x + 3) = 20 and then multiply x by the number 6.", str(7 * 6), ["maths", "flow"])
add("q18", "Start from March 3, 2026. What date is 12 days after it? And what weekday is that?",
    ["March 15, 2026", "2026-03-15", "Sunday"], ["flow", "maths"])
p, lab = photo("tench", 222)
add("q19", "What does the photo show? Give me the first three letters of it in capitals.",
    lab[:3].upper(), ["vision", "flow"], image=p)
dm, t = [[[2, 0, 0], [0, 0, 0]], [[0, 0, 3], [0, 0, 0]]], [[0, 5, 0], [0, 0, 0]]
out = flipV(t)
add("q20", gdemo([(a, flipV(a)) for a in dm], t) + "\nAdd up all the numbers in the last row of the output and multiply by 2.",
    str(2 * sum(out[-1])), ["arc", "flow"])
