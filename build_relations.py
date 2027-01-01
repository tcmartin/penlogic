"""Build relations.txt, PenLogic's word-relation table, from Glimmer relation-head tables.

Reads only the saved head tables in nonneural-lm/mechanisms-deep/tables (no weights, no model run) and
decodes their Qwen token ids with that folder's tokenizer loader. Each head maps a token to its top 5
targets with a z score. Only words in PenLogic's vocabulary (keys of weights-neighbors.json) are kept.
  =ant   L44H16  opposites: z >= 5.5 and the two words are word-neighbours (drops "France -> fourth")
  =pl    L51H27  irregular plurals only (children, leaves, women); regular ones come from the spelling rule
  =past  L47H9   irregular past tenses only (bought, took, ran); regular ones come from the spelling rule
Format: "=name" starts a relation; each line is a word followed by its partners.
    python3 build_relations.py [--za Z]
"""
import json, re, sys
from pathlib import Path
import numpy as np
MD = "/home/trevor/Projects/Research/nonneural-lm/mechanisms-deep"
sys.path.insert(0, MD)
import common

HERE = Path(__file__).parent
V = common.qwen_vocab()
NB = {w: [v for v, _ in ns[:12]] for w, ns in json.loads((HERE / "weights-neighbors.json").read_text()).items()}
HEADS = {"ant": "L44H16", "pl": "L51H27", "past": "L47H9"}


def head(name):
    t = np.load(f"{MD}/tables/glimmer_head_{name}.npz")
    tab = {}
    for s, d, z in zip(t["src"], t["dst"], t["z"]):
        a, b = common.decode(V[int(s)]), common.decode(V[int(d)])
        if not (a.startswith(" ") and b.startswith(" ")):
            continue
        a, b = a[1:], b[1:]
        if not (re.fullmatch(r"[a-z]+", a) and re.fullmatch(r"[a-z]+", b.lower())):
            continue
        tab.setdefault(a, []).append((b.lower(), float(z)))
    for a in tab:   # merge case variants, keep best z, order by z
        best = {}
        for b, z in tab[a]:
            best[b] = max(best.get(b, 0), z)
        tab[a] = sorted(((b, z) for b, z in best.items() if b != a), key=lambda x: -x[1])
    return tab


def nb(a, b):
    return b in NB.get(a, []) or a in NB.get(b, [])


SKIP = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
           "first second third fourth fifth sixth seventh eighth ninth tenth forth thirds half double triple "
           "january february march april may june july august september october november december "
           "monday tuesday wednesday thursday friday saturday sunday spring summer autumn winter".split())


def antonyms(zmin):
    """Opposites from L44H16: any of a word's top-5 targets with z >= zmin that is also its word-neighbour,
    not the same word inflected, and not a number, ordinal, month or season (the head's other jobs).
    Each pair is stored once, under the word whose row gave it the higher z, partners in z order."""
    best = {}
    for a, cs in head(HEADS["ant"]).items():
        for b, z in cs:
            if z >= zmin and a in NB and b in NB and nb(a, b) and a not in SKIP and b not in SKIP \
                    and not (b.startswith(a[:4]) or a.startswith(b[:4])):
                k = tuple(sorted((a, b)))
                if z > best.get(k, (0,))[0]:
                    best[k] = (z, a, b)
    return [(a, b) for z, a, b in sorted(best.values(), reverse=True)]


def plural(w):
    return w + "es" if re.search("(s|x|z|ch|sh)$", w) else w[:-1] + "ies" if re.search("[^aeiou]y$", w) else w + "s"


def past(w):
    return w + "d" if w.endswith("e") else w[:-1] + "ied" if re.search("[^aeiou]y$", w) else w + "ed"


NOUNY = r"(?:tion|sion|ment|ity|ance|ence|ness|ship|er|or|al|ic|\w{3}ive|ure|ism|ist|age|th|ty|cy|\w{3}ing|ed|ly|s)$"


def irregular(rel, zmin):
    """Forms the spelling rule gets wrong, from L51H27 (plural) or L47H9 (past tense). The heads inflect
    any token, so a source must look like a base verb or noun, the target must share its first letter
    and be a word-neighbour, and it must look irregular (not -s or -ed, except -ves/-oes and a doubled
    final consonant). Only pairs that differ from plural()/past() are stored."""
    f = plural if rel == "pl" else past
    E = []
    for a, cs in head(HEADS[rel]).items():
        if a not in NB or len(a) < 2 or re.search(NOUNY if rel == "past" else r"(?:s|ed|ing|ly)$", a) or f(a) in [b for b, z in cs[:2]]:
            continue
        for b, z in cs:
            if z < zmin or b not in NB or b == f(a) or b[0] != a[0] or not nb(a, b) or re.search(r"(?:ly|al|ic|ent|ant|ble|y|ern|ous|ful)$", b):
                continue
            if rel == "pl" and not (b[0] == a[0] and (b in (a + "ren", a + "en", a[:-3] + "men") or re.search(r"(?:eet|eeth|eese|ice|ople)$", b) or re.search(r"fe?$", a) and b.endswith("ves") or b == a + "es" and a.endswith("o"))):
                continue
            if rel == "past" and (len(a) > 3 and re.search(r"(?:en|wn|ne|un)$", a) or not (b == a + a[-1] + "ed" or not re.search(r"(?:ed|s|ing|en|wn|rn|ne|un|ng|nk)$", b) and len(b) <= len(a) + 3)):
                continue
            E.append((a, b))
            break
    T = {b for a, b in E}
    return sorted((a, b) for a, b in E if a not in T)     # a source that is itself an inflected form is not a base word


def lines(P):
    g = {}
    for a, b in P:
        g.setdefault(a, []).append(b)
    return [" ".join([a] + bs) for a, bs in sorted(g.items())]


if __name__ == "__main__":
    za = float(sys.argv[sys.argv.index("--za") + 1]) if "--za" in sys.argv else 5.5
    A, PL, PT = antonyms(za), irregular("pl", 5), irregular("past", 5)
    out = ["=ant"] + lines(A) + ["=pl"] + [f"{a} {b}" for a, b in PL] + ["=past"] + [f"{a} {b}" for a, b in PT]
    (HERE / "relations.txt").write_text("\n".join(out) + "\n")
    ant = out[:out.index("=pl")]       # PenLogic reads only the antonyms (Dec 31: plural and past tense were never asked for)
    (HERE / "relations.z").write_bytes(__import__("zlib").compress(("\n".join(ant) + "\n").encode(), 9))
    print(len(A), "antonym pairs,", len(PL), "irregular plurals,", len(PT), "irregular past tenses,", (HERE / "relations.txt").stat().st_size, "bytes")
