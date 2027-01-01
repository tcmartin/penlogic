"""Score the coreference model on a GUM split with predicted trees (windows of 12 sentences).
usage: coref_gum.py dev|test   (test only at a frozen tag: NNSTRUCT_TEST=1). Prints counts only."""
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
split = sys.argv[1] if len(sys.argv) > 1 else "dev"
if split == "test" and os.environ.get("NNSTRUCT_TEST") != "1":
    sys.exit("test split only at a frozen tag")
from nnstruct import conllu, corefmodel as CM
from nnstruct.pipeline import parse_words
from nnstruct.roles import Tree


def docs(sents):
    cur = []
    for s in sents:
        if any(m.startswith("# newdoc") for m in s.meta) and cur:
            yield cur; cur = []
        cur.append(s)
    if cur:
        yield cur


C = collections.Counter()
W = CM.weights()
for d in docs(conllu.load("gum", split)):
    for k0 in range(0, len(d), 12):
        c = d[k0:k0 + 12]
        P = parse_words([s.form for s in c])
        for k, ws in enumerate(P):
            for w in ws:
                w.sent = k
        trees = [Tree(ws) for ws in P]
        ms = CM.doc_mentions(trees)
        gold = [CM.gold_entity_of(c[m["sent"]], CM.gum_entities(c[m["sent"]]), m["i"]) for m in ms]
        ante = CM.decide(ms, W) if W else [None] * len(ms)
        rule = CM.rule_antecedents(trees)
        pos = {(m["sent"], m["i"]): j for j, m in enumerate(ms)}
        for j, (m, g, a) in enumerate(zip(ms, gold, ante)):
            earlier = g is not None and any(gold[q] == g for q in range(j) if m["sent"] - ms[q]["sent"] <= CM.WINDOW)
            kd = m["kind"]
            if earlier:
                C[kd + ":ana"] += 1
                C[kd + ":ok"] += a is not None and gold[a] == g
                if kd == "pron":
                    r = rule.get((m["sent"], m["i"]))
                    C["pron:rule_ok"] += r in pos and gold[pos[r]] == g
            else:
                C[kd + ":new"] += 1
                C[kd + ":kept"] += a is None
print("GUM %s, predicted trees, 12-sentence windows" % split)
for kd in ("pron", "name", "def", "poss", "indef", "bare", "num"):
    if C[kd + ":ana"] or C[kd + ":new"]:
        print("  %-5s anaphoric %5d linked right %5d (%.1f%%) | first mentions %5d kept new %5d (%.1f%%)" % (
            kd, C[kd + ":ana"], C[kd + ":ok"], 100 * C[kd + ":ok"] / max(1, C[kd + ":ana"]),
            C[kd + ":new"], C[kd + ":kept"], 100 * C[kd + ":kept"] / max(1, C[kd + ":new"])))
print("  pronouns, rule-based resolver (EWT-only path): %d of %d (%.1f%%)" % (C["pron:rule_ok"], C["pron:ana"],
                                                                           100 * C["pron:rule_ok"] / max(1, C["pron:ana"])))
