"""Dev stream: stages lists -> strings -> numbers -> grids -> words -> interleaved, in the blind scorer's format.

Families come from the nonneural-icl blind rounds 2 and 3 (now dev data; 15 instances each: 6 train, 1 dev,
4 test) plus three generated composite families that recur across domains (the same 3-step sequence program
on lists, on a string's letters, on a number's digits and on grid rows / the sequence of rows), so that
cross-domain transfer is measurable on dev. The blind stream (written by another agent) is the honest test.

    python -m bench.dev_stream OUT.jsonl
"""
import json
import random
import sys

BLIND = "/home/trevor/Projects/Research/nonneural-icl-blind"
STAGES = [
    ("lists", [("lists", f) for f in ["top_k_desc", "rotate_left_k", "second_largest_distinct", "dense_rank", "sort_then_differences"]] + [("lists", "g1"), ("lists", "g2"), ("lists", "g3")]),
    ("strings", [("words", f) for f in ["pig_latin_simple", "remove_vowels", "caesar_shift", "nonce_suffix_by_last_letter"]] + [("strings", "g1"), ("strings", "g2"), ("strings", "g3")]),
    ("numbers", [("numbers", f) for f in ["plus_own_reverse", "collatz_step", "power_of_two", "digit_product", "write_in_binary"]] + [("numbers", "g1"), ("numbers", "g2"), ("numbers", "g3")]),
    ("grids", [("grids", f) for f in ["geom_then_swap", "crop_largest_then_scale", "flip_then_frame", "denoise_then_crop"]] + [("grids", "g2"), ("grids", "g3")]),
    ("words", [("words", f) for f in ["antonym", "plural", "male_to_female", "animal_young", "antonym_then_reverse", "past_tense", "country_to_nationality_capitalized"]]),
    ("mixed", [("lists", "drop_every_kth"), ("lists", "interleave_halves"), ("words", "letter_cipher"), ("numbers", "square_then_last_digit"),
               ("grids", "shift_content"), ("words", "comparative")]),
]
STRING_FAMS = {"pig_latin_simple", "remove_vowels", "caesar_shift", "nonce_suffix_by_last_letter", "letter_cipher"}


def g1(l):  # dedupe, sort descending, drop the first (largest)
    return tuple(sorted(dict.fromkeys(l), reverse=True))[1:]


def g2(l):  # sort ascending, rotate left by one, reverse
    s = sorted(l)
    s = s[1:] + s[:1]
    return tuple(reversed(s))


def g3(l):  # every other element from the first, reversed, drop the first
    return tuple(reversed(l[::2]))[1:]


GEN = {"g1": g1, "g2": g2, "g3": g3}


def rand_list(rng, fam):
    while True:
        n = rng.randint(5, 9)
        l = tuple(rng.randint(0, 9) for _ in range(n))
        if fam == "g1" and (len(set(l)) == len(l) or len(set(l)) < 3):
            continue
        if l == tuple(sorted(l)) or len(set(l)) < 3:
            continue
        return l


def convert(domain, fam, l, rng):
    f = GEN[fam]
    if domain == "lists":
        return list(l), list(f(l))
    if domain == "strings":
        s = "".join(chr(97 + x + rng.randint(0, 16)) for x in l)
        return s, "".join(f(tuple(s)))
    if domain == "numbers":
        if l[0] == 0:
            return None
        y = f(l)
        if not y or (len(y) > 1 and y[0] == 0):
            return None
        return int("".join(map(str, l))), int("".join(map(str, y)))
    if domain == "grids":
        w = rng.randint(3, 6)
        if fam == "g2":  # each row
            rows = [tuple(rng.randint(0, 9) for _ in range(w)) for _ in range(rng.randint(3, 6))]
            return [list(r) for r in rows], [list(f(r)) for r in rows]
        rows = [tuple(rng.randint(0, 9) for _ in range(w)) for _ in range(rng.randint(5, 9))]  # g3: sequence of rows
        return [list(r) for r in rows], [list(r) for r in f(tuple(rows))]
    raise ValueError(domain)


def gen_family(domain, fam, rng, n=11):
    out, seen = [], set()
    while len(out) < n:
        k = 4
        exs = []
        while len(exs) < k + 1:
            p = convert(domain, fam, rand_list(rng, fam), rng)
            if p is None or json.dumps(p[0]) in seen:
                continue
            seen.add(json.dumps(p[0]))
            exs.append(p)
        out.append({"examples": exs[:k], "query": exs[k][0], "answer": exs[k][1]})
    return out


def main(path):
    rng = random.Random(20270101)
    tasks = {}
    for r in ("round2", "round3"):
        for line in open(f"{BLIND}/{r}/tasks.jsonl"):
            t = json.loads(line)
            tasks.setdefault((t["skill"], t["family"]), []).append(t)
    rows = []
    for si, (sname, fams) in enumerate(STAGES, 1):
        for skill, fam in fams:
            if fam in GEN:
                dom = skill
                inst = gen_family(dom, fam, rng)
                famname = f"{fam}_{dom}"
            else:
                dom = "strings" if fam in STRING_FAMS else skill
                inst = tasks[(skill, fam)]
                famname = fam
            for i, t in enumerate(inst[:11]):
                split = "train" if i < 6 else ("dev" if i == 6 else "test")
                rows.append({"stage": si, "domain": dom, "family": famname, "split": split, "id": f"{famname}/{i:02d}",
                             "examples": t["examples"], "query": t["query"], "answer": t["answer"]})
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(Counter((r["stage"], r["split"]) for r in rows))


if __name__ == "__main__":
    main(sys.argv[1])
