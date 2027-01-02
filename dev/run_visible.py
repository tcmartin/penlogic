"""Run passage_state on the visible development passages (dev/visible_passages.jsonl, written by a
separate agent). usage: run_visible.py [-v] [ids...]   BEAM=n (default 8)"""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct import passage_state
rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "visible_passages.jsonl"))]
ids = [a for a in sys.argv[1:] if not a.startswith("-")]
if ids:
    rows = [r for r in rows if r["id"] in ids]
BEAM = int(os.environ.get("BEAM", "8"))
C = collections.Counter()
DUMP = open(os.environ["DUMP"], "w") if os.environ.get("DUMP") else None


def same(a, g):
    if a is None:
        return False
    if isinstance(g, (int, float)):
        return isinstance(a, (int, float)) and abs(float(a) - float(g)) < 1e-6
    return str(a).lower() == str(g).lower() or str(a).lower().split()[-1] == str(g).lower().split()[-1]


for r in rows:
    text = " ".join(r["passage"]) + " " + r["question"]
    st = passage_state(text, beam=BEAM)
    q = st["question"] or {}
    names = {e["id"]: e["name"] for e in st["entities"]}
    a = q.get("answer"); ua = q.get("unchecked_answer")
    a = names.get(a, a) if isinstance(a, str) else a
    ua = names.get(ua, ua) if isinstance(ua, str) else ua
    cand = a if a is not None else ua
    ok = same(a, r["answer"]); cok = same(cand, r["answer"])
    k = r["asks"]
    if DUMP is not None and cand is not None:
        from nnstruct.passage import passage_features
        DUMP.write(json.dumps({"f": passage_features(st), "right": int(cok), "asks": k, "src": "visible"}) + "\n")
    C["n"] += 1; C["n:" + k] += 1
    C["answered"] += a is not None; C["right"] += ok; C["cand"] += cand is not None; C["cand_right"] += cok
    C["right:" + k] += ok; C["cand_right:" + k] += cok
    if "-v" in sys.argv and not cok:
        print("X %s [%s] %s %s | got %s (checked %s) want %s" % (r["id"], k, " ".join(r["passage"]), r["question"], cand, a, r["answer"]))
        print("   ours  ", [(e["sent"], e["type"], names.get(e["agent"]), names.get(e["recipient"]), names.get(e["thing"]), e.get("amount_value", e["amount"])) for e in st["events"]])
        print("   gold  ", [(e["sent"], e["type"], e["agent"], e["recipient"], e["thing"], e["amount"]) for e in r["events"]])
        print("   q", q.get("asks"), names.get(q.get("owner")), names.get(q.get("thing")), q.get("after_sent"), "| beam", st.get("beam", {}).get("answers"))
wrong = C["answered"] - C["right"]
print("visible passages %d: right %d, wrong %d, refused %d; score %d | candidates %d, right %d" % (
    C["n"], C["right"], wrong, C["n"] - C["answered"], C["right"] - 2 * wrong, C["cand"], C["cand_right"]))
print("  candidates right by kind:", {k: "%d/%d" % (C["cand_right:" + k], C["n:" + k]) for k in ("quantity", "amount", "owner", "location")})
