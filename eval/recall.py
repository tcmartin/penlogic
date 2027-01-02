"""Recall of the gold support article among the retrieved passages (F.gather), for dev questions.
  NNQA_WIKI2=<supplement index> python eval/recall.py dev/set5.jsonl [types]
Reports recall@hits split by whether the support article is only in the supplement."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnqa import api, search
from nnqa.analyze import classify
from nnqa import factoid as F

items = [json.loads(l) for l in open(sys.argv[1])]
types = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else {"factoid"}
W = search.wiki()
main = W.a if hasattr(W, "a") else W
res = {"supp": [0, 0, 0], "main": [0, 0, 0]}  # n, in hits, in lead hits
for it in items:
    if it["type"] not in types or not it.get("support_titles"):
        continue
    titles = {t.lower() for t in it["support_titles"]}
    in_main = any(any(a["t"].lower() == t for a in main.title(t)) for t in titles)
    q = classify(api.truecase(it["question"]))
    hits, subj = F.gather(q)
    got = {h["t"].lower() for h in hits}
    lead = {h["t"].lower() for h in hits if h.get("lead_hit")}
    k = "main" if in_main else "supp"
    res[k][0] += 1
    res[k][1] += bool(titles & got)
    res[k][2] += bool(titles & lead)
for k, (n, a, b) in res.items():
    print(f"{os.environ.get('NNQA_WIKI2', 'default')} {k}: n={n} gold article retrieved {a} ({a / max(1, n):.2f}), in lead hits {b} ({b / max(1, n):.2f})")
