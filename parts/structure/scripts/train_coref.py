"""Train the mention-ranking coreference model on GUM train (gold trees, gold entities) and evaluate
on GUM dev with predicted trees. Saves models/coref.json (non-commercial: derived from GUM)."""
import sys, os, json, random, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nnstruct import conllu, corefmodel as CM
from nnstruct.pipeline import Word, parse_words
from nnstruct.roles import Tree, coref as rule_coref

epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 6


def docs(sents):
    cur = []
    for s in sents:
        if any(m.startswith("# newdoc") for m in s.meta) and cur:
            yield cur
            cur = []
        cur.append(s)
    if cur:
        yield cur


def gold_trees(doc):
    out = []
    for k, s in enumerate(doc):
        ws = [Word(i=i + 1, form=s.form[i], lemma=s.lemma[i], upos=s.upos[i], xpos=s.xpos[i], head=s.head[i],
                   deprel=s.deprel[i], sent=k) for i in range(len(s))]
        out.append(Tree(ws))
    return out


def chunks(doc, n=12):
    """Documents are long; train and score over windows of n sentences (passage-sized)."""
    for k in range(0, len(doc), n):
        yield doc[k:k + n]


def labelled(doc, trees):
    ms = CM.doc_mentions(trees)
    gold = []
    for m in ms:
        s = doc[m["sent"]]
        gold.append(CM.gold_entity_of(s, CM.gum_entities(s), m["i"]))
    return ms, gold


train = conllu.load("gum", "train")
data = []
for d in docs(train):
    for c in chunks(d):
        trees = gold_trees(c)
        data.append(labelled(c, trees))
print("train windows %d, mentions %d, with gold entity %d" % (len(data), sum(len(m) for m, _ in data),
                                                              sum(g is not None for _, gs in data for g in gs)), flush=True)
W, U = collections.defaultdict(float), collections.defaultdict(float)
cnt = [1]


def upd(fs, d):
    for f in fs:
        W[f] += d; U[f] += d * cnt[0]


random.seed(0)
for ep in range(epochs):
    random.shuffle(data)
    for ms, gold in data:
        CM.decide(ms, W, gold=gold, update=upd)
        cnt[0] += 1
    print("epoch %d" % ep, flush=True)
Wa = {f: W[f] - U[f] / cnt[0] for f in W if abs(W[f] - U[f] / cnt[0]) > 1e-6}
json.dump(Wa, open(os.path.join(os.path.dirname(HERE), "nnstruct", "models", "coref.json"), "w"))
CM._W[0] = Wa

# ---- evaluation on GUM dev, predicted trees
dev = conllu.load("gum", "dev")
C = collections.Counter()
for d in docs(dev):
    for c in chunks(d):
        P = parse_words([s.form for s in c])
        for k, ws in enumerate(P):
            for w in ws:
                w.sent = k
        trees = [Tree(ws) for ws in P]
        ms, gold = labelled(c, trees)
        ante = CM.decide(ms, Wa)
        rule = rule_coref(trees)
        for k2, (m, g, a) in enumerate(zip(ms, gold, ante)):
            earlier = g is not None and any(gold[j] == g for j in range(k2) if m["sent"] - ms[j]["sent"] <= CM.WINDOW)
            kind = m["kind"]
            if earlier:
                C[kind + ":anaphoric"] += 1
                C[kind + ":model_right"] += a is not None and gold[a] == g
                if kind == "pron":
                    r = rule.get((m["sent"], m["i"]))
                    if r is not None:
                        # rule antecedent -> mention index
                        rj = [j for j, x in enumerate(ms) if x["sent"] == r.get("sent") and x["i"] == r.get("i")]
                        C["pron:rule_right"] += bool(rj) and gold[rj[0]] == g
            else:
                C[kind + ":new"] += 1
                C[kind + ":model_new"] += a is None
print("GUM dev (predicted trees), windows of 12 sentences:")
for kind in ("pron", "name", "def", "poss", "indef", "bare", "num"):
    if C[kind + ":anaphoric"] or C[kind + ":new"]:
        print("  %-5s anaphoric %5d linked right %5d (%.1f%%) | first mentions %5d kept new %5d (%.1f%%)" % (
            kind, C[kind + ":anaphoric"], C[kind + ":model_right"], 100 * C[kind + ":model_right"] / max(1, C[kind + ":anaphoric"]),
            C[kind + ":new"], C[kind + ":model_new"], 100 * C[kind + ":model_new"] / max(1, C[kind + ":new"])))
print("  pronouns, previous rule-based resolver: %d of %d right (%.1f%%)" % (C["pron:rule_right"], C["pron:anaphoric"],
                                                                          100 * C["pron:rule_right"] / max(1, C["pron:anaphoric"])))
