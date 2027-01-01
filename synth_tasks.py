"""Generated training tasks whose reference programs are known.

Three sources:
  mut   variants of MBPP train tasks: antonym swaps applied to the description
        and the reference code together (max/min, largest/smallest, even/odd,
        upper/lower, first/last, greater/less), and numbers that appear in both
        the description and the code changed together;
  std   Python stdlib functions, described by the first line of their docstring;
  comp  compositions harder than MBPP (several statements, loops, state),
        generated from families with a templated description.

Every task gets one visible example (like MBPP) or three (like HumanEval) and
hidden tests: the reference's outputs on 30 generated inputs. Families are
named so whole families can be held out.

usage: python3.12 synth_tasks.py build     -> data/synth_tasks.jsonl
"""
import ast
import json
import os
import random
import re
import subprocess
import tempfile

import gen
import sandbox
import tasks

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "synth_tasks.jsonl")

# ------------------------------------------------------------------ predicates with words

INT_PREDS = [
    ("even", "x % 2 == 0"), ("odd", "x % 2 == 1"), ("positive", "x > 0"), ("negative", "x < 0"),
    ("divisible by {k}", "x % {k} == 0"), ("not divisible by {k}", "x % {k} != 0"),
    ("greater than {k}", "x > {k}"), ("less than {k}", "x < {k}"), ("at least {k}", "x >= {k}"),
    ("a perfect square", "x >= 0 and int(x ** 0.5) ** 2 == x"),
    ("prime", "x > 1 and all(x % d for d in range(2, int(x ** 0.5) + 1))"),
    ("a palindrome", "str(x) == str(x)[::-1]"), ("a multiple of {k}", "x % {k} == 0"),
    ("ending in {d}", "abs(x) % 10 == {d}"), ("a single digit", "-10 < x < 10"),
    ("a power of two", "x > 0 and x & (x - 1) == 0"),
]
STR_PREDS = [
    ("starting with a vowel", "len(x) > 0 and x[0].lower() in 'aeiou'"),
    ("longer than {k} characters", "len(x) > {k}"), ("shorter than {k} characters", "len(x) < {k}"),
    ("in uppercase", "x.isupper()"), ("in lowercase", "x.islower()"), ("a palindrome", "x == x[::-1]"),
    ("containing the letter '{c}'", "'{c}' in x"), ("made of digits only", "x.isdigit()"),
    ("with an even length", "len(x) % 2 == 0"), ("ending with '{c}'", "x.endswith('{c}')"),
    ("capitalized", "x[:1].isupper()"),
]
CHAR_PREDS = [
    ("vowels", "c.lower() in 'aeiou'"), ("consonants", "c.isalpha() and c.lower() not in 'aeiou'"),
    ("uppercase letters", "c.isupper()"), ("lowercase letters", "c.islower()"), ("digits", "c.isdigit()"),
    ("spaces", "c == ' '"), ("letters", "c.isalpha()"), ("characters other than letters and digits", "not c.isalnum()"),
]
INT_MAPS = [
    ("the square of", "x * x"), ("the cube of", "x ** 3"), ("the absolute value of", "abs(x)"),
    ("twice", "2 * x"), ("the last digit of", "abs(x) % 10"), ("the number of digits of", "len(str(abs(x)))"),
    ("the sum of digits of", "sum(int(d) for d in str(abs(x)))"), ("half of", "x // 2"),
    ("{k} more than", "x + {k}"),
]


def _fill(s, rng):
    return (s.replace("{k}", str(rng.choice([2, 3, 4, 5, 7, 10])))
            .replace("{d}", str(rng.randint(0, 9))).replace("{c}", rng.choice("aeiostr")))


def _fill_both(phrase, code, rng):
    k = str(rng.choice([2, 3, 4, 5, 6, 7, 10]))
    d = str(rng.randint(0, 9))
    c = rng.choice("aeiostnr")
    f = lambda s: s.replace("{k}", k).replace("{d}", d).replace("{c}", c)
    return f(phrase), f(code)


INT_LIST = [3, 8, -2, 15, 4, 9, 22, 7, 16]
STR_LIST = ["apple", "Tree", "level", "SUN", "moon", "a1", "echo", "42", "Noon"]
STRING = "Hello World, 2024 is HERE"


def comp_families():
    """name -> generator(rng) -> (description, code, example_args) ; code defines f."""
    F = {}

    def count_if(rng):
        ph, p = _fill_both(*rng.choice(INT_PREDS), rng)
        return (f"Write a function to count the numbers in a list that are {ph}.",
                f"def f(nums):\n    return sum(1 for x in nums if {p})", ([3, 8, -2, 15, 4, 9, 22, 7, 16, 25],))
    F["count_if"] = count_if

    def filter_map_sum(rng):
        ph, p = _fill_both(*rng.choice(INT_PREDS), rng)
        mp, m = _fill_both(*rng.choice(INT_MAPS), rng)
        return (f"Write a function to find the sum of {mp} each number in a list that is {ph}.",
                f"def f(nums):\n    total = 0\n    for x in nums:\n        if {p}:\n            total += {m}\n    return total",
                ([3, 8, -2, 15, 4, 9, 22, 7, 16],))
    F["filter_map_sum"] = filter_map_sum

    def filter_map_list(rng):
        ph, p = _fill_both(*rng.choice(INT_PREDS), rng)
        mp, m = _fill_both(*rng.choice(INT_MAPS), rng)
        return (f"Write a function that returns a list of {mp} each element of the given list that is {ph}.",
                f"def f(nums):\n    out = []\n    for x in nums:\n        if {p}:\n            out.append({m})\n    return out",
                ([3, 8, -2, 15, 4, 9, 22, 7, 16],))
    F["filter_map_list"] = filter_map_list

    def next_number(rng):
        ph, p = _fill_both(*rng.choice([q for q in INT_PREDS if q[0].split()[0] not in (
            "negative", "less", "positive", "greater", "at", "a") or q[0] in ("a perfect square", "a palindrome",
                                                                      "a power of two", "a multiple of {k}")]), rng)
        return (f"Write a function to find the smallest number greater than n that is {ph}.",
                f"def f(n):\n    x = n + 1\n    while not ({p}):\n        x += 1\n    return x", (rng.randint(5, 60),))
    F["next_number"] = next_number

    def prev_number(rng):
        ph, p = _fill_both(*rng.choice([q for q in INT_PREDS if q[0] in ("even", "odd", "a perfect square",
                                                                        "prime", "a palindrome", "a power of two",
                                                                        "divisible by {k}", "a multiple of {k}")]), rng)
        return (f"Write a function to find the largest number less than or equal to n that is {ph}.",
                f"def f(n):\n    x = n\n    while not ({p}):\n        x -= 1\n    return x", (rng.randint(20, 90),))
    F["prev_number"] = prev_number

    def first_match(rng):
        if rng.random() < 0.5:
            ph, p = _fill_both(*rng.choice(INT_PREDS), rng)
            arg = ([3, 8, -2, 15, 4, 9, 22, 7, 16],)
            what = "number"
        else:
            ph, p = _fill_both(*rng.choice(STR_PREDS), rng)
            arg = (["apple", "Tree", "level", "SUN", "moon", "a1", "echo", "42", "Noon"],)
            what = "word"
        return (f"Write a function to find the first {what} in a list that is {ph}. Return None if there is none.",
                f"def f(items):\n    for x in items:\n        if {p}:\n            return x\n    return None", arg)
    F["first_match"] = first_match

    def first_index(rng):
        ph, p = _fill_both(*rng.choice(INT_PREDS), rng)
        return (f"Write a function to find the index of the first element in a list that is {ph}, or -1 if there is none.",
                f"def f(nums):\n    for i, x in enumerate(nums):\n        if {p}:\n            return i\n    return -1",
                ([3, 8, -2, 15, 4, 9, 22, 7, 16],))
    F["first_index"] = first_index

    def longest_run(rng):
        ph, p = _fill_both(*rng.choice(INT_PREDS), rng)
        return (f"Write a function to find the length of the longest run of consecutive numbers in a list that are {ph}.",
                f"def f(nums):\n    best = cur = 0\n    for x in nums:\n        if {p}:\n            cur += 1\n            best = max(best, cur)\n        else:\n            cur = 0\n    return best",
                ([2, 4, 7, 8, 10, 12, 3, 6, 9, 14],))
    F["longest_run"] = longest_run

    def count_chars(rng):
        ph, p = rng.choice(CHAR_PREDS)
        return (f"Write a function to count the {ph} in a string.",
                f"def f(s):\n    return sum(1 for c in s if {p})", ("Hello World, 2024 is HERE",))
    F["count_chars"] = count_chars

    def remove_chars(rng):
        ph, p = rng.choice(CHAR_PREDS)
        return (f"Write a function to remove all {ph} from a string.",
                f"def f(s):\n    return ''.join(c for c in s if not ({p}))", ("Hello World, 2024 is HERE",))
    F["remove_chars"] = remove_chars

    def replace_chars(rng):
        ph, p = rng.choice(CHAR_PREDS)
        ch = rng.choice(["*", "#", "_", "-"])
        return (f"Write a function to replace every one of the {ph} in a string with '{ch}'.",
                f"def f(s):\n    return ''.join('{ch}' if {p} else c for c in s)", ("Hello World, 2024 is HERE",))
    F["replace_chars"] = replace_chars

    def words_filter(rng):
        ph, p = _fill_both(*rng.choice(STR_PREDS), rng)
        return (f"Write a function that returns the words of a sentence that are {ph}.",
                f"def f(s):\n    return [x for x in s.split() if {p}]", ("apple Tree level SUN moon a1 echo 42 Noon",))
    F["words_filter"] = words_filter

    def pair_count(rng):
        k = rng.choice([2, 3, 4, 5])
        op, sym = rng.choice([("sum", "+"), ("difference", "-"), ("product", "*")])
        return (f"Write a function to count the pairs of elements (i < j) in a list whose {op} is divisible by {k}.",
                f"def f(nums):\n    n = 0\n    for i in range(len(nums)):\n        for j in range(i + 1, len(nums)):\n            if (nums[i] {sym} nums[j]) % {k} == 0:\n                n += 1\n    return n",
                ([3, 8, 2, 15, 4, 9, 22, 7],))
    F["pair_count"] = pair_count

    def alt_fold(rng):
        kind = rng.choice(["alternating sum", "number formed by the digits", "running maximum",
                           "running sum", "running product", "differences between neighbours"])
        code = {
            "alternating sum": "def f(nums):\n    total = 0\n    sign = 1\n    for x in nums:\n        total += sign * x\n        sign = -sign\n    return total",
            "number formed by the digits": "def f(digits):\n    n = 0\n    for d in digits:\n        n = n * 10 + d\n    return n",
            "running maximum": "def f(nums):\n    out = []\n    best = None\n    for x in nums:\n        best = x if best is None else max(best, x)\n        out.append(best)\n    return out",
            "running sum": "def f(nums):\n    out = []\n    total = 0\n    for x in nums:\n        total += x\n        out.append(total)\n    return out",
            "running product": "def f(nums):\n    out = []\n    p = 1\n    for x in nums:\n        p *= x\n        out.append(p)\n    return out",
            "differences between neighbours": "def f(nums):\n    return [b - a for a, b in zip(nums, nums[1:])]",
        }[kind]
        arg = ([3, 1, 4, 1, 5, 9, 2, 6],) if kind != "number formed by the digits" else ([4, 0, 7, 2],)
        return (f"Write a function to compute the {kind} of a list.", code, arg)
    F["alt_fold"] = alt_fold

    def dict_freq(rng):
        kind = rng.choice(["most", "least"])
        fn = "max" if kind == "most" else "min"
        return (f"Write a function to find the element that occurs {kind} often in a list (the first one on ties).",
                f"def f(items):\n    counts = {{}}\n    for x in items:\n        counts[x] = counts.get(x, 0) + 1\n    return {fn}(counts, key=counts.get)",
                ([3, 1, 3, 2, 2, 3, 5],))
    F["dict_freq"] = dict_freq

    def word_transform(rng):
        kind, expr = rng.choice([("reverse", "w[::-1]"), ("capitalize", "w.capitalize()"),
                                 ("uppercase", "w.upper()"), ("double the last letter of", "w + w[-1:]"),
                                 ("remove the first letter of", "w[1:]")])
        return (f"Write a function to {kind} each word in a sentence, keeping the words in order.",
                f"def f(s):\n    return ' '.join({expr} for w in s.split())", ("the quick brown fox",))
    F["word_transform"] = word_transform

    def kth_after_sort(rng):
        key, kd = rng.choice([("length", "len(w)"), ("last letter", "w[-1]"), ("number of vowels", "sum(c in 'aeiou' for c in w)")])
        return (f"Write a function to sort the words of a sentence by their {key} (stable) and return the k-th word (0-based).",
                f"def f(s, k):\n    words = sorted(s.split(), key=lambda w: {kd})\n    return words[k]",
                ("banana kiwi apple fig cherry", 2))
    F["kth_after_sort"] = kth_after_sort

    def gcd_list(rng):
        kind = rng.choice(["greatest common divisor", "least common multiple"])
        code = ("def f(nums):\n    g = 0\n    for x in nums:\n        a, b = g, x\n        while b:\n            a, b = b, a % b\n        g = a\n    return g"
                if kind[0] == "g" else
                "def f(nums):\n    l = 1\n    for x in nums:\n        a, b = l, x\n        while b:\n            a, b = b, a % b\n        l = l * x // a\n    return l")
        return (f"Write a function to find the {kind} of all numbers in a list.", code, ([12, 18, 24],))
    F["gcd_list"] = gcd_list

    def collatz(rng):
        kind = rng.choice(["steps", "max"])
        if kind == "steps":
            return ("Write a function to count the steps the Collatz process takes to reach 1 from n.",
                    "def f(n):\n    steps = 0\n    while n != 1:\n        n = n // 2 if n % 2 == 0 else 3 * n + 1\n        steps += 1\n    return steps", (6,))
        return ("Write a function to find the largest value reached by the Collatz process starting from n.",
                "def f(n):\n    best = n\n    while n != 1:\n        n = n // 2 if n % 2 == 0 else 3 * n + 1\n        best = max(best, n)\n    return best", (6,))
    F["collatz"] = collatz

    def digit_loop(rng):
        kind, expr, agg = rng.choice([("sum", "d", "total += d"), ("product", "d", "total *= d"),
                                      ("sum of squares", "d * d", "total += d * d"),
                                      ("count of even digits", "d", "total += d % 2 == 0")])
        init = "1" if kind == "product" else "0"
        return (f"Write a function to compute the {kind} of the digits of a non-negative integer.",
                f"def f(n):\n    total = {init}\n    while n > 0:\n        d = n % 10\n        {agg}\n        n //= 10\n    return int(total)",
                (rng.randint(100, 99999),))
    F["digit_loop"] = digit_loop
    return F


# ------------------------------------------------------------------ MBPP mutants

SWAPS = [
    (r"\bmaximum\b", "minimum", r"\bmax\(", "min("), (r"\bminimum\b", "maximum", r"\bmin\(", "max("),
    (r"\blargest\b", "smallest", r"\bmax\(", "min("), (r"\bsmallest\b", "largest", r"\bmin\(", "max("),
    (r"\buppercase\b", "lowercase", r"\.upper\(\)", ".lower()"), (r"\blowercase\b", "uppercase", r"\.lower\(\)", ".upper()"),
    (r"\bupper\b", "lower", r"\.isupper\(\)", ".islower()"), (r"\blower\b", "upper", r"\.islower\(\)", ".isupper()"),
    (r"\beven\b", "odd", r"% ?2 ?== ?0", "% 2 == 1"), (r"\bodd\b", "even", r"% ?2 ?(!= ?0|== ?1)", "% 2 == 0"),
    (r"\bdescending\b", "ascending", r"reverse ?= ?True", "reverse=False"),
    (r"\bgreater\b", "smaller", r"(?<![<>=!])>(?!=)", "<"), (r"\bsmaller\b", "greater", r"(?<![<>=!-])<(?![=<])", ">"),
]


def mutants(rng):
    out = []
    for t in tasks.load_train():
        desc, code = t.description, t._reference
        for pat_d, rep_d, pat_c, rep_c in SWAPS:
            if re.search(pat_d, desc) and len(re.findall(pat_c, code)) >= 1:
                nd = re.sub(pat_d, rep_d, desc, count=1)
                nc = re.sub(pat_c, rep_c, code)
                if nc != code:
                    out.append((f"mut-{t.task_id}-{rep_d}", nd, nc, t))
        # numbers shared by description and code
        nums = set(re.findall(r"(?<![\w.])(\d+)(?![\w.])", desc)) & set(re.findall(r"(?<![\w.])(\d+)(?![\w.])", code))
        for n in sorted(nums):
            if n in ("0", "1"):
                continue
            m = str(int(n) + rng.choice([1, 2, 3, -1])) if int(n) > 2 else str(int(n) + 2)
            nd = re.sub(rf"(?<![\w.]){n}(?![\w.])", m, desc)
            nc = re.sub(rf"(?<![\w.]){n}(?![\w.])", m, code)
            out.append((f"mut-{t.task_id}-n{m}", nd, nc, t))
    return out


# ------------------------------------------------------------------ stdlib

STD = [
    ("math.gcd", "Greatest common divisor of two integers.", (12, 18)),
    ("math.lcm", "Least common multiple of two integers.", (4, 6)),
    ("math.comb", "Number of ways to choose k items from n items without repetition and without order.", (6, 2)),
    ("math.perm", "Number of ways to choose k items from n items without repetition and with order.", (6, 2)),
    ("math.factorial", "Find n factorial as an integer.", (5,)),
    ("math.isqrt", "Return the integer part of the square root of the input.", (27,)),
    ("math.hypot", "Return the Euclidean distance, sqrt(x*x + y*y).", (3.0, 4.0)),
    ("math.trunc", "Truncates the float x to the nearest integer toward 0.", (-3.7,)),
    ("math.copysign", "Return a float with the magnitude of x but the sign of y.", (3.0, -1.0)),
    ("math.fmod", "Return fmod(x, y), according to platform C.", (7.5, 2.0)),
    ("math.dist", "Return the Euclidean distance between two points p and q.", ((1, 2), (4, 6))),
    ("str.zfill", "Pad a numeric string with zeros on the left, to fill a field of the given width.", ("42", 5)),
    ("str.title", "Return a version of the string where each word is titlecased.", ("hello big world",)),
    ("str.swapcase", "Convert uppercase characters to lowercase and lowercase characters to uppercase.", ("Hello World",)),
    ("str.capitalize", "Return a capitalized version of the string.", ("hello world",)),
    ("str.center", "Return a centered string of length width, padded with spaces.", ("abc", 7)),
    ("str.ljust", "Return a left-justified string of length width, padded with spaces.", ("abc", 6)),
    ("str.rjust", "Return a right-justified string of length width, padded with spaces.", ("abc", 6)),
    ("str.expandtabs", "Return a copy where all tab characters are expanded using spaces.", ("a\tb", 4)),
    ("str.partition", "Partition the string into three parts using the given separator.", ("key=value", "=")),
    ("str.rpartition", "Partition the string into three parts using the last occurrence of the separator.", ("a.b.c", ".")),
    ("str.count", "Return the number of non-overlapping occurrences of substring sub in string.", ("banana", "an")),
    ("str.rfind", "Return the highest index in the string where substring sub is found, or -1.", ("banana", "an")),
    ("str.removeprefix", "Return a str with the given prefix string removed if present.", ("unhappy", "un")),
    ("str.removesuffix", "Return a str with the given suffix string removed if present.", ("walking", "ing")),
    ("str.splitlines", "Return a list of the lines in the string, breaking at line boundaries.", ("a\nb\nc",)),
    ("str.isalnum", "Return True if the string is an alpha-numeric string, False otherwise.", ("abc123",)),
    ("str.istitle", "Return True if the string is a title-cased string, False otherwise.", ("Hello World",)),
    ("str.isdecimal", "Return True if the string is a decimal string, False otherwise.", ("12345",)),
    ("os.path.basename", "Returns the final component of a pathname.", ("/usr/lib/python3/os.py",)),
    ("os.path.dirname", "Returns the directory component of a pathname.", ("/usr/lib/python3/os.py",)),
    ("os.path.splitext", "Split the extension from a pathname.", ("archive.tar.gz",)),
    ("textwrap.shorten", "Collapse and truncate the given text to fit in the given width.", ("Hello  world this is long", 12)),
    ("bisect.bisect_left", "Return the index where to insert item x in sorted list a, to the left of equal items.", ([1, 3, 3, 5], 3)),
    ("bisect.bisect_right", "Return the index where to insert item x in sorted list a, to the right of equal items.", ([1, 3, 3, 5], 3)),
    ("heapq.nlargest", "Find the n largest elements in a dataset.", (3, [5, 1, 8, 3, 9, 2])),
    ("heapq.nsmallest", "Find the n smallest elements in a dataset.", (2, [5, 1, 8, 3, 9, 2])),
    ("statistics.median_low", "Return the low median of numeric data.", ([1, 3, 5, 7],)),
    ("statistics.median_high", "Return the high median of numeric data.", ([1, 3, 5, 7],)),
    ("statistics.mode", "Return the most common data point from discrete or nominal data.", ([1, 2, 2, 3],)),
    ("statistics.pvariance", "Return the population variance of data.", ([1, 2, 3, 4],)),
    ("statistics.fmean", "Convert data to floats and compute the arithmetic mean.", ([1, 2, 3, 4],)),
    ("statistics.harmonic_mean", "Return the harmonic mean of data.", ([1, 2, 4],)),
    ("statistics.geometric_mean", "Convert data to floats and compute the geometric mean.", ([1, 2, 4],)),
    ("operator.countOf", "Return the number of items in a which are, or which equal, b.", ([1, 2, 2, 3], 2)),
    ("operator.indexOf", "Return the first index of b in a.", ([4, 5, 6], 6)),
    ("colorsys.rgb_to_hsv", "Convert the color from RGB coordinates to HSV coordinates.", (0.2, 0.4, 0.4)),
    ("calendar.isleap", "Return True for leap years, False for non-leap years.", (2000,)),
    ("calendar.leapdays", "Return number of leap years in range [y1, y2).", (1990, 2030)),
    ("calendar.monthrange", "Return weekday of first day of month (0-6 ~ Mon-Sun) and number of days (28-31) for year, month.", (2024, 2)),
    ("itertools.accumulate", "Return series of accumulated sums.", ([1, 2, 3, 4],)),
    ("fractions.Fraction", "Return the fraction numerator/denominator in lowest terms.", (6, 8)),
    ("difflib.get_close_matches", "Use SequenceMatcher to return list of the best 'good enough' matches.", ("appel", ["ape", "apple", "peach", "puppy"])),
]

STD_WRAP = {"itertools.accumulate": "list({})", "fractions.Fraction": "str({})", "colorsys.rgb_to_hsv": "tuple(round(v, 6) for v in {})",
            "os.path.splitext": "list({})", "str.partition": "list({})", "str.rpartition": "list({})"}


def std_code(call, nargs):
    mod = call.split(".")[0]
    ps = [f"a{i}" for i in range(nargs)]
    if mod == "str":
        inner = f"{ps[0]}.{call.split('.', 1)[1]}({', '.join(ps[1:])})"
        imp = ""
    else:
        imp = f"    import {mod if mod != 'os' else 'os.path'}\n"
        inner = f"{call}({', '.join(ps)})"
    wrap = STD_WRAP.get(call, "{}")
    return f"def f({', '.join(ps)}):\n{imp}    return {wrap.format(inner)}"


# ------------------------------------------------------------------ building


def _run_ref(code, name, inputs):
    """Reference outputs (repr) on inputs, in the sandbox."""
    import verify
    ins = verify.Inputs(list(inputs), [], len(inputs))
    res = verify.run_behaviour(name, [code], ins, secs=0.5, total=30)
    return res[0][0]


def make_task(tid, family, desc, code, ex_args, n_visible, rng, name=None):
    """Build a task record with visible examples and hidden (input, output) pairs."""
    import verify
    fname = name or re.search(r"def\s+(\w+)", code).group(1)
    proto = [tasks.Example(ex_args, None)]
    more = gen.generate(proto, 60, seed=rng.randint(0, 10 ** 6))
    inputs = [tuple(ex_args)] + more
    outs = _run_ref(code, fname, inputs)
    pairs = []
    for a, o in zip(inputs, outs):
        if o.startswith("!"):
            continue
        v = verify.parse(o)
        if v is verify.OPAQUE or v is verify.ERR:
            continue
        pairs.append((a, v))
    if len(pairs) < 12:
        return None
    vis = [pairs[0]] + ([p for p in pairs[1:] if len(repr(p[0])) < 120][:n_visible - 1] if n_visible > 1 else [])
    if len(vis) < n_visible:
        return None
    hidden = [p for p in pairs if p not in vis][:40]
    if len({repr(o) for _, o in hidden}) < 2:
        return None  # constant on the generated inputs: not informative
    return {"task_id": tid, "family": family, "description": desc, "code": code, "name": fname,
            "nparams": len(ex_args), "visible": [[repr(tuple(a)), repr(o)] for a, o in vis],
            "hidden": [[repr(tuple(a)), repr(o)] for a, o in hidden]}


def build(out_path=OUT, seed=0, per_family=40):
    rng = random.Random(seed)
    recs = []
    fams = comp_families()
    for name, g in fams.items():
        seen = set()
        for k in range(per_family * 3):
            if len([r for r in recs if r["family"] == "comp-" + name]) >= per_family:
                break
            desc, code, args = g(rng)
            if (desc, code) in seen:
                continue
            seen.add((desc, code))
            nv = 1 if rng.random() < 0.6 else 3
            r = make_task(f"comp-{name}-{k}", "comp-" + name, desc, code, args, nv, rng)
            if r:
                recs.append(r)
        print(name, len([r for r in recs if r["family"] == "comp-" + name]), flush=True)
    for k, (call, doc, args) in enumerate(STD):
        r = make_task(f"std-{k}", "std-" + call.split(".")[0], doc, std_code(call, len(args)), args,
                      1 if rng.random() < 0.6 else 3, rng)
        if r:
            recs.append(r)
    print("std", sum(r["family"].startswith("std") for r in recs), flush=True)
    for tid, desc, code, t in mutants(rng):
        if not t.examples:
            continue
        r = make_task(tid, "mut", desc, code, t.examples[0].args, 1, rng, name=t.name)
        if r:
            recs.append(r)
    print("mut", sum(r["family"] == "mut" for r in recs), flush=True)
    with open(out_path, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


# ------------------------------------------------------------------ loading as Tasks

SAFE = {"__builtins__": {}, "set": set, "frozenset": frozenset, "float": float, "inf": float("inf"),
        "nan": float("nan")}


def load_all(path=OUT):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        r = json.loads(line)
        exs = []
        for a, o in r["visible"]:
            out_v = eval(o, dict(SAFE))
            exs.append(tasks.Example(eval(a, dict(SAFE)), out_v, cmp="close" if type(out_v) is float else "eq"))
        params = [f"arg{i}" for i in range(r["nparams"])] if r["nparams"] != 1 else ["arg0"]
        tests = []
        for a, o in r["hidden"] + r["visible"]:
            ov = eval(o, dict(SAFE))
            call = f"{r['name']}(*{a})"
            if type(ov) is float:
                tests.append(f"assert abs({call} - {o}) <= 1e-6 * max(1, abs({o}))")
            else:
                tests.append(f"assert {call} == {o}")
        out.append(tasks.Task(
            bench="synth", task_id=r["task_id"], split="train", family=r["family"],
            prompt=r["description"], name=r["name"], params=params, annotations={p: None for p in params},
            returns=None, description=r["description"], examples=exs,
            hidden={"tests": tests, "imports": []}, _reference=r["code"], source_hash=r.get("body_hash")))
    return out


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "show":
        for t in load_all()[:: max(1, int(sys.argv[2]) if len(sys.argv) > 2 else 20)]:
            print(t.task_id, t.description, t.examples)
