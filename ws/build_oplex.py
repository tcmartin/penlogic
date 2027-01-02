"""Build the operation lexicon for the frame reader (round ten): verb -> workspace operation.

Seeds are a handful of verbs per operation. They are widened with WordNet verb synonyms (nltk wordnet, local copy in
/srv/ai/data/nltk_data) and ConceptNet 5 English Synonym edges (datasets-nonneural/conceptnet5), and with the verbs of
development clauses that were read by that operation (ws/results/sig_traces.jsonl, predicate of the clause's frame).
A verb that lands on two operations is dropped. Writes ws/oplex.json.
"""
import glob, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
SEEDS = {
    "run": "run apply use evaluate call feed pass plug execute try",
    "count": "count tally enumerate",
    "add": "add sum total combine",
    "subtract": "subtract deduct minus",
    "multiply": "multiply",
    "divide": "divide split",
    "reverse": "reverse invert",
    "solve": "solve crack deduce infer learn",
    "sort": "sort alphabetize arrange order rank",
    "double": "double",
    "halve": "halve",
    "square": "square",
    "spell": "spell",
}
CN = "/media/trevor/New Volume/datasets-nonneural/conceptnet5/conceptnet5"


def wordnet_syns(verb):
    try:
        import nltk
        nltk.data.path.insert(0, "/srv/ai/data/nltk_data")
        from nltk.corpus import wordnet as wn
    except Exception:
        return set()
    out = set()
    for s in wn.synsets(verb, pos="v")[:2]:                 # the two most common senses only
        for l in s.lemmas():
            n = l.name().lower()
            if "_" not in n:
                out.add(n)
    return out


def conceptnet_syns(verbs):
    import pyarrow.parquet as pq
    out = defaultdict(set)
    want = {f"/c/en/{v}" for v in verbs}
    for f in sorted(glob.glob(CN + "/*.parquet")):
        t = pq.read_table(f, columns=["rel", "arg1", "arg2", "lang"], filters=[("lang", "=", "en"), ("rel", "=", "/r/Synonym")])
        for a1, a2 in zip(t.column("arg1").to_pylist(), t.column("arg2").to_pylist()):
            b1, b2 = "/".join(a1.split("/")[:4]), "/".join(a2.split("/")[:4])
            if b1 in want and b2.startswith("/c/en/") and "/v" in a2 + "/v" and re.fullmatch(r"[a-z]+", b2.split("/")[-1]):
                out[b1.split("/")[-1]].add(b2.split("/")[-1])
            if b2 in want and b1.startswith("/c/en/") and re.fullmatch(r"[a-z]+", b1.split("/")[-1]):
                out[b2.split("/")[-1]].add(b1.split("/")[-1])
    return out


def main():
    lex = defaultdict(set)
    seeds = {op: v.split() for op, v in SEEDS.items()}
    for op, vs in seeds.items():
        for v in vs:
            lex[v].add(op)
    # a synonym is kept only when WordNet (first two verb senses) and ConceptNet agree: each source alone is noisy
    try:
        cn = conceptnet_syns({v for vs in seeds.values() for v in vs})
    except Exception as e:
        print("conceptnet skipped:", e)
        cn = {}
    for op, vs in seeds.items():
        for v in vs:
            for s in wordnet_syns(v) & set(cn.get(v, ())):
                lex[s].add(op)
    # verbs of development clauses read by an operation
    tr = HERE / "results" / "sig_traces.jsonl"
    OPMAP = {"code.run": "run", "vision.count": "count", "grid.count": "count", "arc.solve": "solve", "code.write": "solve"}
    if tr.exists():
        c = defaultdict(Counter)
        for l in tr.read_text().splitlines():
            r = json.loads(l)
            p = (r.get("sig") or {}).get("pred")
            if p and r["grade"] == "pass":
                for o in r.get("inner", []):
                    if o in OPMAP:
                        c[p.lower()][OPMAP[o]] += 1
        for p, cnt in c.items():
            (op, n), = cnt.most_common(1)
            if n >= 3 and n >= 0.8 * sum(cnt.values()) and re.fullmatch(r"[a-z]+", p):
                lex[p].add(op)
    # common verbs whose everyday sense is not the operation (checked by hand on the merged list)
    STOP = set("say tell give name hold have matter come see hear write turn break check return secure seek escape bunk lam "
               "scat scarper import supply amount judge measure rate screen enjoin acquire lick larn habituate assess assay "
               "essay weigh score match recite withhold manifold compound unite".split())
    final = {v: next(iter(ops)) for v, ops in lex.items() if len(ops) == 1 and v not in STOP}
    for op, vs in seeds.items():                            # a seed verb always keeps its own operation
        for v in vs:
            final[v] = op
    (HERE / "oplex.json").write_text(json.dumps(dict(sorted(final.items())), indent=0))
    print(len(final), "verbs;", Counter(final.values()))


if __name__ == "__main__":
    main()
