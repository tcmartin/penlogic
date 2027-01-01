"""Canonicalise a batch of problems: in.jsonl (id, question) -> out.jsonl (id, question, n).
Prints counts only."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canon import canonical
rows = [json.loads(l) for l in open(sys.argv[1])]
n_any = 0
with open(sys.argv[2], "w") as fh:
    for r in rows:
        try:
            c, n = canonical(r["question"])
        except Exception:
            c, n = r["question"], 0
        n_any += n > 0
        fh.write(json.dumps({"id": r["id"], "question": c, "n": n, "answer": r.get("answer"), "set": r.get("set")}) + "\n")
print("problems %d, with at least one sentence rewritten %d" % (len(rows), n_any))
