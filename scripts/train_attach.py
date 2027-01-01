"""Binary attach-or-not model for optional-role candidates, trained on UD dev (EWT+GUM) with the
treebank's gold attachment as the label: a candidate phrase attached in the gold tree to the
predicate is a verb argument/adjunct; one attached elsewhere (to a noun) is not. The parser never
trained on dev, so its (imperfect) trees here look like test-time trees. Prints counts only."""
import sys, os, json, random, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ["NNSTRUCT_NOCALIB"] = "1"
from nnstruct import calibrate, conllu
from nnstruct.pipeline import parse_words
from nnstruct.roles import Tree, frames_from_trees
from nnstruct.config import corpus, models_dir
dev = conllu.load(corpus(), "dev")
data = []
C = collections.Counter()
B = 200
for k in range(0, len(dev), B):
    chunk = dev[k:k + B]
    P = parse_words([s.form for s in chunk])
    for s, ws in zip(chunk, P):
        T = Tree(ws)
        calibrate.RECORD.clear(); calibrate.RECORDING[0] = True
        try:
            frames_from_trees([T])
        except Exception:
            C["error"] += 1
        finally:
            calibrate.RECORDING[0] = False
        for c in calibrate.RECORD:
            lab = 1 if s.head[c["i"] - 1] == c["v"] else 0
            data.append((c["feats"], lab))
            C["cand"] += 1; C["pos"] += lab
print("candidates %d, attached in gold %d" % (C["cand"], C["pos"]), flush=True)
random.seed(0)
random.shuffle(data)
cut = len(data) * 4 // 5


def train(rows, epochs=10):
    W, U, c = collections.defaultdict(float), collections.defaultdict(float), 1
    rows = list(rows)
    for ep in range(epochs):
        random.shuffle(rows)
        for fs, lab in rows:
            y = 1 if lab else -1
            if y * sum(W.get(f, 0.0) for f in fs) <= 0:
                for f in fs:
                    W[f] += y; U[f] += y * c
            c += 1
    return {f: W[f] - U[f] / c for f in W if abs(W[f] - U[f] / c) > 1e-6}


Wt = train(data[:cut])
ok = sum((sum(Wt.get(f, 0.0) for f in fs) > 0) == bool(lab) for fs, lab in data[cut:])
base = sum(lab for _, lab in data[cut:])
print("held-out fifth: %d candidates, model right %d, always-attach right %d" % (len(data) - cut, ok, base))
Wt = train(data)
json.dump(Wt, open(os.path.join(models_dir(), "attach.json"), "w"))
print("saved, %d features" % len(Wt))
