"""Fit the question-style model: our sets (0) vs TriviaQA/NQ training questions (1)."""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.linear_model import LogisticRegression
from nnqa import style, rank

ours = [json.loads(l)["question"] for fn in ("dev/dev.jsonl", "dev/set2.jsonl", "dev/set3.jsonl", "dev/set5.jsonl", "dev/common.jsonl")
        for l in open(fn)]
pub = [json.loads(l)["question"] for fn in ("runs/data/tqa_train.jsonl", "runs/data/nq_train.jsonl") for l in open(fn)]
random.Random(0).shuffle(pub)
pub = pub[:len(ours) * 2]
keys = list(style.feats("x?").keys())
X = [[style.feats(q)[k] for k in keys] for q in ours + pub]
y = [0] * len(ours) + [1] * len(pub)
idx = list(range(len(X)))
random.Random(1).shuffle(idx)
cut = int(len(idx) * 0.8)
tr, te = idx[:cut], idx[cut:]
m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(np.array([X[i] for i in tr]), np.array([y[i] for i in tr]))
acc = sum(int(m.predict(np.array([X[i]]))[0] == y[i]) for i in te) / len(te)
print("held-out accuracy", round(acc, 3), "n", len(te))
model = json.load(open(rank.MODEL))
model["style"] = {"bias": float(m.intercept_[0]), "w": {k: float(v) for k, v in zip(keys, m.coef_[0])}}
json.dump(model, open(rank.MODEL, "w"), indent=1)
print({k: round(v, 2) for k, v in model["style"]["w"].items()})
