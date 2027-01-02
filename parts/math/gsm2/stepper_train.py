"""Train the step model on dev-train annotations; report the gold-step match rate.
usage: stepper_train.py OUT.json.gz EPOCHS START END [EXTRA.jsonl ...]
EXTRA files hold self-training programs: {"question", "seq": [[i, j, op], ...]}."""
import sys, json, time, random, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from gold import to_program
import stepper as SP
PASS = SP.load_passages()

out, epochs, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
extra = sys.argv[5:]
C = collections.Counter()
data = []
def rows():
    for x in load("train")[a:b]:
        yield x
    for path in extra:
        for l in open(path):
            r = json.loads(l)
            if "solution" in r:
                yield r
for x in rows():
    C["problems"] += 1
    try:
        P = SP.make_problem(x["question"], passage=PASS.get(x["id"]))
        _, prog = to_program(x["question"], x["solution"])
    except Exception:
        C["extract failed"] += 1; continue
    if not prog:
        C["no annotation"] += 1; continue
    seq, r = SP.gold_program(P, prog, x["answer"])
    if seq is None:
        C["not matched"] += 1; continue
    states, S = r
    C["matched"] += 1
    C["steps"] += len(seq)
    C["unused numbers"] += SP.unused_q(S)
    data.append((P, seq))
for path in extra:
    for l in open(path):
        r = json.loads(l)
        if "solution" in r:
            continue
        P = SP.make_problem(r["question"], passage=PASS.get(r.get("id")))
        rr = SP.replay(P, [tuple(s) for s in r["seq"]])
        if rr is None:
            continue
        data.append((P, [tuple(s) for s in r["seq"]])); C["self-training"] += 1
C["with passage"] = sum(1 for P, _ in data if any(f.startswith("ev:") and f != "ev:none" for it in P["items"] if it.src == "Q" for f in it.base))
print("gold recovery:", dict(C), "match rate %.1f%%" % (100.0 * C["matched"] / max(1, C["problems"])), flush=True)
M = SP.Model()
rnd = random.Random(0)
for ep in range(epochs):
    rnd.shuffle(data)
    t0 = time.time(); loss = 0.0; n = 0
    lr = 0.2 / (1 + ep)
    for P, seq in data:
        # teacher forcing over the gold sequence, then STOP
        S = SP.initial(P)
        for step in seq + [None]:
            mvs = SP.moves(P, S)
            fl, sc = M.score_state(P, S, mvs)
            if step is None:
                g = [len(mvs)] if S.t > 0 else []
            else:
                g = [k for k, mv in enumerate(mvs) if mv[:3] == step]
            loss += M.update(fl, sc, g, lr); n += 1
            if step is None or not g:
                break
            S = SP.apply(P, S, mvs[g[0]], 0.0)
    print("epoch %d loss %.3f states %d time %.0fs vocab %d" % (ep, loss / max(1, n), n, time.time() - t0, len(M.vocab)), flush=True)
M.save(out)
