"""Cache structure-freeze-4 passage_state (read-only export in vendor/nnstruct-freeze4) per problem.
Stores no text: events, the question pointer and the passage answer.
usage: passage_cache.py SET START END OUT.jsonl"""
import sys, os, json, time
sys.path.insert(0, "gsm2")
sys.path.insert(0, os.path.join(os.getcwd(), "vendor", "nnstruct-freeze4"))
from nnstruct import passage_state
from data import load
which, a, b, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
if which == "reworded":
    items = [json.loads(l) for l in open("gsm2/reworded/reworded.jsonl")]
elif which == "rwtrain":
    items = [json.loads(l) for l in open("gsm2/gen_data/reword_train.jsonl")]
elif which.startswith("heldout"):
    items = [json.loads(l) for l in open("gsm2/%s/reworded_test.jsonl" % which)]
else:
    items = load(which)
def num(x):
    try:
        return None if x is None else str(x)
    except Exception:
        return None
t0 = time.time(); n = ok = 0
with open(out, "w") as fh:
    for x in items[a:b]:
        rec = {"id": x["id"]}
        try:
            st = passage_state(x["question"])
            ents = {e["id"]: (e.get("kind"), e.get("name")) for e in st.get("entities", [])}
            rec["events"] = [{"sent": e.get("sent"), "type": e.get("type"), "agent": e.get("agent"), "recipient": e.get("recipient"),
                              "thing": e.get("thing"), "value": num(e.get("amount_value", e.get("amount"))), "conf": round(e.get("conf") or 0, 3), "each": num(e.get("each_value")),
                              "akind": e.get("amount_kind"), "pred": e.get("pred")} for e in st.get("events", [])]
            q = st.get("question") or {}
            rec["q"] = {"asks": q.get("asks"), "owner": q.get("owner"), "thing": q.get("thing"), "after": q.get("after_sent"),
                        "answer": num(q.get("answer")), "unchecked": num(q.get("unchecked_answer"))}
            rec["kinds"] = {k: v[0] for k, v in ents.items()}
            ok += 1
        except Exception as e:
            rec["error"] = type(e).__name__
        fh.write(json.dumps(rec) + "\n"); n += 1
print(which, a, b, "n", n, "parsed", ok, "time %.0fs" % (time.time() - t0))
