import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnstruct import passage_state
from mypassages import P, P2, P3, P4
if '-2' in sys.argv:
    P = P2
elif '-3' in sys.argv:
    P = P3
elif '-4' in sys.argv:
    P = P4
elif '-a' in sys.argv:
    P = P + P2 + P3 + P4
P = [x for x in P if x[1] is not None]
ok = ans = 0
for t, g in P:
    st = passage_state(t)
    names = {e["id"]: e["name"] for e in st["entities"]}
    a = st["question"]["answer"]
    if a is None and "-c" not in sys.argv:
        a = st["question"].get("unchecked_answer")       # reading check; -c applies the confidence check
    if os.environ.get("DUMP"):
        from nnstruct.passage import passage_features
        import json
        cand = st["question"]["answer"] if st["question"]["answer"] is not None else st["question"].get("unchecked_answer")
        cn = names.get(cand, cand) if isinstance(cand, str) else cand
        if cand is not None:
            open(os.environ["DUMP"], "a").write(json.dumps({"f": passage_features(st), "right": int(cn == g)}) + "\n")
    names = {e["id"]: e["name"] for e in st["entities"]}
    if isinstance(a, str):
        a = names.get(a)
    ans += a is not None; good = a == g; ok += good
    if not good and "-v" in sys.argv:
        print("X", t, "| got", a, "want", g)
        print("   events", [(e["sent"], e["type"], names.get(e["agent"]), names.get(e["recipient"]), names.get(e["thing"]), e.get("amount_value", e["amount"]), e["amount_kind"]) for e in st["events"]])
        q = st["question"]; print("   question", q.get("asks"), names.get(q.get("owner")), names.get(q.get("thing")), q.get("after_sent"))
print("passages %d answered %d right %d" % (len(P), ans, ok))
