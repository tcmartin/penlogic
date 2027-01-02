"""A harder and more varied curriculum of generated tasks, new every self-training round.

Level 1 reuses the single-predicate families of synth_tasks.py. Level 2 combines
two predicates (and / or / and not), adds a map, or nests a predicate inside a
pair loop, a run, a next-number search or a word filter. Level 3 chains two
steps (filter then sort by a key then take k; map then count; a run of
predicate-true pairs). Each round draws new tasks with a new seed; the share of
harder levels grows with the round number. Every task has one visible example
(the MBPP setting) and 40 hidden input/output pairs from its reference program.

usage: python3.12 curriculum.py ROUND N OUT.jsonl
"""
import json
import random
import sys

import synth_tasks as S

INT_LIST = [3, 8, -2, 15, 4, 9, 22, 7, 16, 25, 12, 30]
WORDS = ["apple", "Tree", "level", "SUN", "moon", "a1", "echo", "42", "Noon", "racecar", "Kayak", "zebra"]


def _pred(rng, pool):
    return S._fill_both(*rng.choice(pool), rng)


def level2(rng):
    kind = rng.choice(["count_and", "count_or", "sum_map_and", "first_and", "next_and", "pairs_pred",
                       "run_and", "words_and", "filter_not"])
    (p1, c1), (p2, c2) = _pred(rng, S.INT_PREDS), _pred(rng, S.INT_PREDS)
    if kind == "count_and":
        return (f"Write a function to count the numbers in a list that are {p1} and {p2}.",
                f"def f(nums):\n    return sum(1 for x in nums if ({c1}) and ({c2}))", (INT_LIST,))
    if kind == "count_or":
        return (f"Write a function to count the numbers in a list that are {p1} or {p2}.",
                f"def f(nums):\n    return sum(1 for x in nums if ({c1}) or ({c2}))", (INT_LIST,))
    if kind == "sum_map_and":
        mp, m = S._fill_both(*rng.choice(S.INT_MAPS), rng)
        return (f"Write a function to find the sum of {mp} each number in a list that is {p1} and {p2}.",
                f"def f(nums):\n    t = 0\n    for x in nums:\n        if ({c1}) and ({c2}):\n            t += {m}\n    return t",
                (INT_LIST,))
    if kind == "first_and":
        return (f"Write a function to find the first number in a list that is {p1} and {p2}, or None.",
                f"def f(nums):\n    for x in nums:\n        if ({c1}) and ({c2}):\n            return x\n    return None",
                (INT_LIST,))
    if kind == "next_and":
        ok = [q for q in S.INT_PREDS if q[0] in ("even", "odd", "a perfect square", "prime", "a palindrome",
                                                  "divisible by {k}", "a multiple of {k}", "ending in {d}")]
        (p1, c1), (p2, c2) = S._fill_both(*rng.choice(ok), rng), S._fill_both(*rng.choice(ok), rng)
        return (f"Write a function to find the smallest number greater than n that is {p1} and {p2}.",
                f"def f(n):\n    x = n + 1\n    while not (({c1}) and ({c2})):\n        x += 1\n        if x > n + 100000:\n            return None\n    return x",
                (rng.randint(5, 60),))
    if kind == "pairs_pred":
        op, sym = rng.choice([("sum", "+"), ("product", "*"), ("difference", "-")])
        pp, pc = _pred(rng, [q for q in S.INT_PREDS if "{k}" in q[0] or q[0] in ("even", "odd", "a perfect square", "prime")])
        pc = pc.replace("x", "(a " + sym + " b)")
        return (f"Write a function to count the pairs of elements (i < j) in a list whose {op} is {pp}.",
                f"def f(nums):\n    n = 0\n    for i in range(len(nums)):\n        for j in range(i + 1, len(nums)):\n            a, b = nums[i], nums[j]\n            if {pc}:\n                n += 1\n    return n",
                ([3, 8, 2, 15, 4, 9, 22, 7],))
    if kind == "run_and":
        return (f"Write a function to find the length of the longest run of consecutive numbers in a list that are {p1} or {p2}.",
                f"def f(nums):\n    best = cur = 0\n    for x in nums:\n        if ({c1}) or ({c2}):\n            cur += 1\n            best = max(best, cur)\n        else:\n            cur = 0\n    return best",
                ([2, 4, 7, 8, 10, 12, 3, 6, 9, 14, 15, 18],))
    if kind == "words_and":
        (w1, d1), (w2, d2) = _pred(rng, S.STR_PREDS), _pred(rng, S.STR_PREDS)
        return (f"Write a function that returns the words of a sentence that are {w1} and not {w2}.",
                f"def f(s):\n    return [x for x in s.split() if ({d1}) and not ({d2})]", (" ".join(WORDS),))
    return (f"Write a function that removes the numbers that are {p1} from a list.",
            f"def f(nums):\n    return [x for x in nums if not ({c1})]", (INT_LIST,))


def level3(rng):
    kind = rng.choice(["filter_sort_k", "map_count", "pair_run", "group_count", "filter_max_key", "digits_pred"])
    (p1, c1) = _pred(rng, S.INT_PREDS)
    if kind == "filter_sort_k":
        k = rng.randint(1, 3)
        return (f"Write a function to return the {k} largest numbers in a list that are {p1}, in descending order.",
                f"def f(nums):\n    return sorted((x for x in nums if {c1}), reverse=True)[:{k}]", (INT_LIST,))
    if kind == "map_count":
        mp, m = S._fill_both(*rng.choice(S.INT_MAPS), rng)
        return (f"Write a function to count the numbers in a list for which {mp} the number is {p1}.",
                f"def f(nums):\n    return sum(1 for y in nums if (lambda x: {c1})({m.replace('x', 'y')}))", (INT_LIST,))
    if kind == "pair_run":
        return ("Write a function to find the length of the longest strictly increasing run of consecutive numbers in a list.",
                "def f(nums):\n    if not nums:\n        return 0\n    best = cur = 1\n    for a, b in zip(nums, nums[1:]):\n        cur = cur + 1 if b > a else 1\n        best = max(best, cur)\n    return best",
                ([3, 5, 7, 2, 4, 6, 8, 1, 9],))
    if kind == "group_count":
        return (f"Write a function that returns a dictionary counting, for each remainder modulo 3, the numbers in a list that are {p1}.",
                f"def f(nums):\n    d = {{}}\n    for x in nums:\n        if {c1}:\n            d[x % 3] = d.get(x % 3, 0) + 1\n    return d",
                (INT_LIST,))
    if kind == "filter_max_key":
        key, kd = rng.choice([("number of vowels", "sum(c in 'aeiouAEIOU' for c in w)"), ("length", "len(w)"),
                              ("number of uppercase letters", "sum(c.isupper() for c in w)")])
        (w1, d1) = _pred(rng, S.STR_PREDS)
        return (f"Write a function to find the word with the largest {key} among the words of a sentence that are {w1}; return None if there is none.",
                f"def f(s):\n    ws = [x for x in s.split() if {d1}]\n    return max(ws, key=lambda w: {kd}) if ws else None",
                (" ".join(WORDS),))
    return (f"Write a function to count the digits of a non-negative integer that are {p1}.",
            f"def f(n):\n    return sum(1 for x in (int(c) for c in str(n)) if {c1})", (rng.randint(10 ** 5, 10 ** 8),))


def build(round_no, n, out, seed_base=1000):
    rng = random.Random(seed_base + round_no)
    fams = S.comp_families()
    share = {0: (0.5, 0.4, 0.1), 1: (0.3, 0.5, 0.2), 2: (0.2, 0.45, 0.35)}.get(round_no, (0.1, 0.45, 0.45))
    recs, seen = [], set()
    tries = 0
    while len(recs) < n and tries < n * 20:
        tries += 1
        lv = rng.choices([1, 2, 3], weights=share)[0]
        if lv == 1:
            name = rng.choice(sorted(fams))
            desc, code, args = fams[name](rng)
        else:
            name = f"L{lv}"
            desc, code, args = (level2 if lv == 2 else level3)(rng)
        if (desc, code) in seen:
            continue
        seen.add((desc, code))
        r = S.make_task(f"cur{round_no}-{len(recs)}-L{lv}", f"cur-L{lv}-{name}", desc, code, args, 1, rng)
        if r:
            recs.append(r)
    with open(out, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    print("round", round_no, "tasks", len(recs), "levels", {k: sum(r["family"].startswith(f"cur-L{k}") for r in recs) for k in (1, 2, 3)})


if __name__ == "__main__":
    build(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
