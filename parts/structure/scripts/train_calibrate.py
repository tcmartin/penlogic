"""Train the attach-or-drop classifier (nnstruct/calibrate.py) on the used blind role sets
(set 1: both halves; set 2: both halves; both were scored at earlier freezes). Prints counts only.
usage: train_calibrate.py [epochs]"""
import sys, os, json, random, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval"))
os.environ["NNSTRUCT_NOCALIB"] = "1"
from nnstruct import calibrate
from nnstruct.pipeline import parse
from nnstruct.roles import Tree, frames_from_trees, main_frame
from match import match

SETS = ["/home/trevor/Projects/Research/nonneural-structure-blind/roleset.jsonl",
        "/home/trevor/Projects/Research/nonneural-structure-blind2/roleset.jsonl"]
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
CACHE = os.path.join(os.path.dirname(HERE), "logs", "calib_data.json")
data = []   # (group key, feats, label, prop)
C = collections.Counter()
if os.path.exists(CACHE) and "--recollect" not in sys.argv:
    data = [tuple(x) for x in json.load(open(CACHE))]
else:
    for si, path in enumerate(SETS):
        for g in (json.loads(l) for l in open(path)):
            items = [(s, g["gold"]) for s in g["sentences"]] + [(d["text"], d["gold"]) for d in g["distractors"]]
            for text, gold in items:
                calibrate.RECORD.clear(); calibrate.RECORDING[0] = True
                try:
                    trees = [Tree(x) for x in parse(text, repair=True) if x]
                    fs = frames_from_trees(trees)
                    fr = main_frame(fs, trees)
                except Exception:
                    C["error"] += 1; continue
                finally:
                    calibrate.RECORDING[0] = False
                if fr is None:
                    continue
                groles = gold["roles"]
                for c in calibrate.RECORD:
                    if c["sent"] != fr["sent"] or c["v"] != fr["i"]:
                        continue
                    lab = "none"
                    for r in ("location", "goal", "source", "time", "instrument", "beneficiary", "recipient", "amount", "theme"):
                        if r in groles and match(groles[r], c["mention"]):
                            lab = r; break
                    data.append(("%d:%s" % (si, g["id"]), c["feats"], lab, c["prop"]))
    json.dump(data, open(CACHE, "w"))
for d in data:
    C["cand"] += 1; C["lab:" + d[2]] += 1; C["prop_right"] += (d[3] == d[2])
print("candidates %d; labels %s; rule-based proposal already right %d" % (
    C["cand"], {k[4:]: v for k, v in C.items() if k.startswith("lab:")}, C["prop_right"]), flush=True)


def train(rows, epochs, seed=0):
    W = {r: collections.defaultdict(float) for r in calibrate.ROLES}
    U = {r: collections.defaultdict(float) for r in calibrate.ROLES}
    c = 1
    rng = random.Random(seed)
    rows = list(rows)
    for ep in range(epochs):
        rng.shuffle(rows)
        for _, fs, lab, _ in rows:
            sc = {r: sum(W[r].get(f, 0.0) for f in fs) for r in calibrate.ROLES}
            best = max(sc, key=sc.get)
            if best != lab:
                for f in fs:
                    W[lab][f] += 1; U[lab][f] += c
                    W[best][f] -= 1; U[best][f] -= c
            c += 1
    return {r: {f: W[r][f] - U[r][f] / c for f in W[r] if abs(W[r][f] - U[r][f] / c) > 1e-6} for r in calibrate.ROLES}


def acc(Wt, rows):
    ok = 0
    conf = collections.Counter()
    for _, fs, lab, prop in rows:
        sc = {r: sum(Wt.get(r, {}).get(f, 0.0) for f in fs) for r in calibrate.ROLES}
        p = max(sc, key=sc.get)
        ok += p == lab
        if p != lab:
            conf["%s->%s" % (lab, p)] += 1
    return ok, conf


for hold in ("0", "1"):
    tr = [d for d in data if not d[0].startswith(hold + ":")]
    te = [d for d in data if d[0].startswith(hold + ":")]
    Wt = train(tr, epochs)
    base = sum(d[3] == d[2] for d in te)
    ok, conf = acc(Wt, te)
    print("held-out set %s: %d candidates, classifier right %d, rules right %d; top confusions %s" % (
        int(hold) + 1, len(te), ok, base, conf.most_common(6)), flush=True)
Wt = train(data, epochs)
json.dump(Wt, open(os.path.join(calibrate.SHARED, "calibrate.json"), "w"))
print("saved; features per role:", {r: len(v) for r, v in Wt.items()})
