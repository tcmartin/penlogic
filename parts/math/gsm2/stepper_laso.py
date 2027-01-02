"""Beam search in the training loop for the step model (early update, LaSO style).

Starts from a teacher-forced model. For each dev-train problem with a matched gold program, run
the same beam search used at inference. After each depth, if the gold prefix has fallen out of the
beam, move the weights toward the gold prefix's step features and away from the beam's best
prefix, then go to the next problem (early update). When the search ends and the best finished
program is not the gold one, do the same update against it. This is what teacher forcing never
shows the model: wrong partial programs, and programs that stop too early.

Self-training: problems whose gold steps did not match but whose beam reaches the right answer
with every problem number used give their best such program as an extra gold program
(written to OUT.self.jsonl).

usage: stepper_laso.py INIT.json.gz OUT.json.gz START END [SHARD NSHARDS] [lr]
"""
import sys, json, math, random, time, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
import numpy as np
from data import load
from gold import to_program
import stepper as SP

init, out, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
shard, nsh = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1)
lr = float(sys.argv[7]) if len(sys.argv) > 7 else 0.05
PASS = SP.load_passages()
M = SP.Model.load(init)
M.frozen = False
B, EXPAND, MAX_T = 16, 8, 7


class Node:
    __slots__ = ("S", "path", "done")

    def __init__(self, S, path, done=False):
        self.S, self.path, self.done = S, path, done


def expand(P, nd):
    """Children of a beam node: (logp, Node)."""
    S = nd.S
    mvs = SP.moves(P, S, MAX_T)
    fl, sc = M.score_state(P, S, mvs)
    if len(sc) == 0:
        return [], mvs, fl
    m = sc.max()
    lp = sc - m - math.log(np.exp(sc - m).sum())
    kids = []
    for k in np.argsort(-lp)[:EXPAND]:
        if k == len(mvs):
            F = SP.State(S.items, S.uses, S.t, S.logp + lp[k], S.steps)
            kids.append(Node(F, nd.path + [fl[k]], True))
        else:
            kids.append(Node(SP.apply(P, S, mvs[k], S.logp + lp[k]), nd.path + [fl[k]]))
    return kids, (mvs, fl, lp), None


def gold_child(P, nd, step):
    """Follow the gold move (or STOP) from a gold node, whatever its rank."""
    S = nd.S
    mvs = SP.moves(P, S, MAX_T)
    fl, sc = M.score_state(P, S, mvs)
    m = sc.max()
    lp = sc - m - math.log(np.exp(sc - m).sum())
    if step is None:
        k = len(mvs)
        if k >= len(fl):
            return None
        F = SP.State(S.items, S.uses, S.t, S.logp + lp[k], S.steps)
        return Node(F, nd.path + [fl[k]], True)
    ks = [k for k, mv in enumerate(mvs) if mv[:3] == step]
    if not ks:
        return None
    k = ks[0]
    return Node(SP.apply(P, S, mvs[k], S.logp + lp[k]), nd.path + [fl[k]])


def update(good, bad):
    g = collections.Counter()
    for ids in good.path:
        for f in ids:
            g[f] += 1
    for ids in bad.path:
        for f in ids:
            g[f] -= 1
    ks = [f for f, c in g.items() if c]
    if ks:
        M.w[np.array(ks)] += lr * np.array([g[f] for f in ks], dtype=float)


def key(nd):
    return (nd.S.steps, nd.done)


C = collections.Counter()
selfrows = []
items = [x for i, x in enumerate(load("train")[a:b]) if i % nsh == shard]
random.Random(shard).shuffle(items)
t0 = time.time()
for x in items:
    try:
        P = SP.make_problem(x["question"], passage=PASS.get(x["id"]))
        _, prog = to_program(x["question"], x["solution"])
    except Exception:
        continue
    seq = None
    if prog:
        seq, _ = SP.gold_program(P, prog, x["answer"])
    frontier = [Node(SP.initial(P), [])]
    finished = []
    gnode = frontier[0] if seq else None
    early = False
    for d in range(MAX_T + 1):
        kids = []
        for nd in frontier:
            ch = expand(P, nd)[0]
            for c in ch:
                (finished if c.done else kids).append(c)
        kids.sort(key=lambda n: -n.S.logp)
        frontier = kids[:B]
        if gnode is not None:
            step = seq[d] if d < len(seq) else None
            gnode = gold_child(P, gnode, step)
            if gnode is None:
                break
            pool = frontier + [f for f in finished if len(f.S.steps) == d]
            if gnode.done:
                # gold finished at this depth: it must beat every other program finished so far
                best = max(finished, key=lambda n: n.S.logp) if finished else None
                if best is not None and key(best) != key(gnode) and best.S.logp > gnode.S.logp:
                    update(gnode, best); C["update_final"] += 1
                else:
                    C["gold_kept"] += 1
                break
            if key(gnode) not in {key(n) for n in frontier}:
                best = frontier[0] if frontier else None
                if best is not None:
                    update(gnode, best); C["update_early"] += 1; early = True
                break
        if not frontier:
            break
    if seq is None:
        # self-training: best finished program with the right answer and every problem number used
        C["unmatched"] += 1
        goodf = [f for f in finished if f.S.items[-1].val == Fraction(x["answer"]) and SP.unused_q(f.S) == 0]
        if goodf:
            f = max(goodf, key=lambda n: n.S.logp)
            selfrows.append({"id": x["id"], "question": x["question"], "seq": [list(s) for s in f.S.steps]})
            C["self_found"] += 1
    C["problems"] += 1
    if C["problems"] % 200 == 0:
        print(dict(C), "%.0fs" % (time.time() - t0), flush=True)
print("done", dict(C), "%.0fs" % (time.time() - t0), flush=True)
M.frozen = True
M.save(out)
with open(out.replace(".json.gz", ".self.jsonl"), "w") as fh:
    for r in selfrows:
        fh.write(json.dumps(r) + "\n")
