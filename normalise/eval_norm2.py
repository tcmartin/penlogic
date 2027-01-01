"""Per-item answers of a model on the reworded held-out set, from raw and normalised text.
Writes ids, answers and confidences only (no problem text). usage: eval_norm2.py MODEL.json DOMAIN OUT.jsonl"""
import sys, json, gzip
sys.path.insert(0, "gsm2"); sys.path.insert(0, "normalise")
import run as R, solver
from normalise import normalise
M = json.load(open(sys.argv[1])); dom = sys.argv[2]
solver.OPTS.clear(); solver.OPTS.update(M["opts"])
models = [json.load(gzip.open(f, "rt"))["w"] for f in M["weights"]]
with open(sys.argv[3], "w") as f:
    for l in open("gsm2/reworded/reworded.jsonl"):
        r = json.loads(l)
        t, conf = normalise(r["question"], dom)
        a = R.answer_item(r["question"], M, models)
        b = R.answer_item(t, M, models) if t != r["question"] else a
        f.write(json.dumps({"id": r["id"], "set": r["set"], "gold": r["answer"], "conf": conf,
                            "raw": a["pred"], "raw_how": a["how"], "raw_top": a["models"][0]["pred"],
                            "norm": b["pred"], "norm_how": b["how"], "norm_top": b["models"][0]["pred"]}) + "\n")
print("done")
