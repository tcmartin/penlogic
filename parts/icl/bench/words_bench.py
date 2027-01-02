"""Few-shot word-mapping benchmark: known relations and made-up mappings, with whole families held out.

  python -m bench.words_bench gen            -> bench/data/words_tasks.jsonl
  python -m bench.words_bench run CONFIG...  -> results/words_<config>.jsonl and a summary line

Families are split into TUNE (used to set the refusal threshold and method costs) and HELDOUT (reported).
Known relations are split by pair: the 'lists' source only knows even-hashed pairs, so queries on odd pairs
need the weights (Glimmer heads, embedding offsets) or a learned rule to be answered.
"""
import json, os, random, sys, hashlib, time
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import wordsets as WS
from icl import words as W
from icl.core import Solver

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench", "data", "words_tasks.jsonl")


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def in_list(a):
    return h(a) % 2 == 0


KNOWN_TUNE = ["antonym", "plural", "capital", "next_month", "comparative", "female", "str:upper", "str:caesar"]
KNOWN_HELD = ["past", "language", "ing", "superlative", "next_day", "number_digit", "adjective", "male", "str:reverse", "str:first_letter"]
MADE_TUNE = ["labels_letters", "cipher", "suffix_made", "number_len", "compose_known"]
MADE_HELD = ["labels_words", "positions", "prefix_made", "number_vowels", "compose_string", "label_feature", "memory"]
NONCE = "dax wug blick fep toma zup kiki bouba lorp mib tufa gazzer".split()


def vocab_ok(words):
    V = W.vectors()
    return [w for w in words if V.has(w)]


def pairs_for(rel):
    R = W.relation_lists()
    if rel in R:
        V = W.vectors()
        return [(a, b) for a, b in R[rel].items() if V.has(a) and (V.has(b) or b.isdigit())]
    ops = W.string_ops()
    words = [w for w in vocab_ok(sum(WS.CATEGORIES.values(), []) + W.WS.NOUNS + W.WS.REG_VERBS) if w.isalpha() and w.islower() and len(w) > 2]
    words = sorted(set(words))
    if rel == "str:caesar":
        return None
    return [(w, ops[rel.split(":")[1]](w)) for w in words]


def gen_known(rel, shots, rng):
    if rel == "str:caesar":
        k = rng.randint(1, 25)
        f = W.string_ops()[f"caesar{k}"]
        words = [w for w in vocab_ok(W.WS.NOUNS) if w.isalpha()]
        s = rng.sample(words, shots + 1)
        P = [(w, f(w)) for w in s]
        return P[:-1], P[-1], {"param": k, "query_in_list": True}
    P = pairs_for(rel)
    s = rng.sample(P, min(shots + 1, len(P)))
    return s[:-1], s[-1], {"query_in_list": in_list(s[-1][0]) if not rel.startswith("str:") else True}


def gen_made(fam, shots, rng):
    cats = list(WS.CATEGORIES)
    if fam in ("labels_letters", "labels_words"):
        pool = cats[:10] if fam == "labels_letters" else cats[10:]
        k = rng.choice([2, 3])
        cs = rng.sample(pool, k)
        labs = rng.sample(list("ABCDEFGH") if fam == "labels_letters" else NONCE, k)
        items = []
        for c, l in zip(cs, labs):
            for w in vocab_ok(WS.CATEGORIES[c]):
                items.append((w, l))
        rng.shuffle(items)
        # make sure every label appears in the examples
        ex = []
        for l in labs:
            ex.append(next(p for p in items if p[1] == l and p not in ex))
        rest = [p for p in items if p not in ex]
        ex += rest[: max(0, shots - len(ex))]
        rng.shuffle(ex)
        q = next(p for p in rest[max(0, shots - k):] if p not in ex)
        return ex[:max(shots, k)], q, {"cats": cs}
    words = sorted(set(w for w in vocab_ok(sum(WS.CATEGORIES.values(), []) + WS.NOUNS + WS.REG_VERBS) if w.isalpha() and w.islower() and 3 <= len(w) <= 9))
    if fam == "cipher":
        letters = list("abcdefghijklmnopqrstuvwxyz")
        perm = letters[:]
        rng.shuffle(perm)
        m = dict(zip(letters, perm))
        f = lambda w: "".join(m[c] for c in w)
    elif fam == "suffix_made":
        a, b = rng.sample(["n", "ak", "ix", "o", "um", "et", "ra", "zz"], 2)
        strip = rng.choice([0, 1])
        f = lambda w: (w[:-strip] if strip else w) + (a if w[-1] in "aeiou" else b)
    elif fam == "prefix_made":
        p = rng.choice(["un", "re", "zo", "ka", "mis", "pre", "bo"])
        mode = rng.choice(["add", "replace1"])
        f = (lambda w: p + w) if mode == "add" else (lambda w: p + w[1:])
    elif fam == "positions":
        plan = rng.choice([[0, -1], [1, 2], [0, 2], [-1, 0], [-2, -1, 0], [0, 0], [2, 1, 0]])
        f = lambda w: "".join(w[i] for i in plan)
    elif fam == "number_len":
        a, b = rng.randint(1, 3), rng.randint(0, 5)
        f = lambda w: str(a * len(w) + b)
    elif fam == "number_vowels":
        a, b = rng.randint(1, 4), rng.randint(0, 3)
        f = lambda w: str(a * sum(c in "aeiou" for c in w) + b)
    elif fam == "compose_known":
        R = W.relation_lists()
        g, fn = rng.choice([("plural", "antonym"), ("past", "present"), ("female", "antonym"), ("comparative", "antonym")]) if False else rng.choice([("str:upper", "antonym"), ("str:upper", "plural"), ("str:reverse", "past"), ("str:capitalize", "female")])
        d = R[fn]
        ops = W.string_ops()
        gf = ops[g.split(":")[1]]
        words = [a for a in d if W.vectors().has(a)]
        f = lambda w: gf(d[w])
    elif fam == "compose_string":
        ops = W.string_ops()
        a, b = rng.sample(["upper", "reverse", "double", "first3", "drop_first", "no_vowels", "swap_ends", "rotate_left"], 2)
        f = lambda w: ops[b](ops[a](w))
    elif fam == "label_feature":
        kind = rng.choice(["vowel_start", "long", "len_parity"])
        la, lb = rng.sample(NONCE, 2)
        f = {"vowel_start": lambda w: la if w[0] in "aeiou" else lb, "long": lambda w: la if len(w) > 5 else lb,
             "len_parity": lambda w: la if len(w) % 2 else lb}[kind]
    elif fam == "memory":
        s = rng.sample(words, shots)
        vals = rng.sample(words, shots)
        ex = list(zip(s, vals))
        q = rng.choice(ex)
        ex2 = ex + [q]  # the query pair is repeated: the answer is in context
        return ex, q, {}
    s = rng.sample(words, shots + 1)
    P = [(w, f(w)) for w in s]
    return P[:-1], P[-1], {}


def gen(n_per=50, shots=(3, 5, 8), seed=0):
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fo:
        for split, fams, kind in [("tune", KNOWN_TUNE, "known"), ("held", KNOWN_HELD, "known"), ("tune", MADE_TUNE, "made"), ("held", MADE_HELD, "made")]:
            for fam in fams:
                for k in shots:
                    for i in range(n_per):
                        ex, q, meta = (gen_known if kind == "known" else gen_made)(fam, k, rng)
                        fo.write(json.dumps({"split": split, "kind": kind, "family": fam, "shots": k, "examples": ex, "query": q, **meta}) + "\n")
    print("wrote", OUT)


def make_solver(cfg):
    # the list source knows only even-hashed pairs (a stand-in for incomplete hand-written knowledge)
    R = W.relation_lists()
    subset = {r: {a for a in d if in_list(a)} for r, d in R.items()}
    parts = set(cfg.split("+"))
    L = []
    if "lists" in parts or "recog" in parts:
        L += W.WordOps(lists=True, weights="recog" in parts, strings=True, compose="recog" in parts, list_subset=subset).learners()
    elif "weights" in parts:
        L += W.WordOps(lists=False, weights=True, strings=True, compose=False).learners()
    if "learn" in parts:
        L += W.word_learners()
    if "learnrules" in parts:
        L += W.word_learners(embed=False, labels=False)
    noloo = "noloo" in parts
    return Solver(L, threshold=0.0, use_loo=not noloo)


def run(cfg, limit=None, splits=("tune", "held")):
    S = make_solver(cfg)
    tasks = [json.loads(l) for l in open(OUT)]
    tasks = [t for t in tasks if t["split"] in splits]
    if limit:
        random.Random(1).shuffle(tasks)
        tasks = tasks[:limit]
    out = os.path.join(ROOT, "results", f"words_{cfg}.jsonl")
    t0 = time.time()
    with open(out, "w") as fo:
        for t in tasks:
            ex = [tuple(p) for p in t["examples"]]
            q, gold = t["query"]
            r = S.solve(ex, q)
            golds = [gold]
            if t["family"] == "antonym":
                golds = WS.antonyms().get(q, [gold])
            fo.write(json.dumps({k: t[k] for k in ("split", "kind", "family", "shots")} | {
                "qin": t.get("query_in_list", None), "answer": r.answer, "gold": gold, "ok": r.answer in golds,
                "conf": r.confidence, "method": r.method, "rkind": r.kind, "loo": r.loo}) + "\n")
    print(f"{cfg}: {len(tasks)} tasks in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen()
    elif sys.argv[1] == "run":
        lim = int(os.environ.get("LIMIT", "0")) or None
        for c in sys.argv[2:]:
            run(c, lim)
