"""Weight-level continual learning, measured on its own (no program library involved).

Part A, word categories across WordNet domains. Episodes are 5-way 2-shot word categorisation (astra's setting:
sibling groups under one WordNet hypernym, words whose first noun sense is in the group, Glimmer vocabulary).
Domains are WordNet lexicographer files (noun.artifact, noun.person, ...), one stream stage each. Training
episodes use only their labelled support sets (no query labels); test episodes come from groups never used in
training. Systems:
  frozen     astra's kernel.json mixture, no adapter (no consolidation)
  mix        continual kernel mixture from sufficient statistics
  adapter    continual low-rank adapter (within/between scatter), astra's mixture
  both       mixture + adapter
  joint      both, trained once on all stages together (must equal `both` after the last stage)
  latest     both, trained only on the latest stage (what overwriting with new data does)
Metrics: R[i][j], ACC, BWT, FWT (vs frozen), and the cross-domain matrix (adapter from one domain only).

Part B, the correlation bank and the 39-weight ridge scorer (astra's SciQ features, features.npz / pooled.npz),
streamed over 5 topic clusters: sequential sufficient statistics vs joint training (exact equality check) and vs
refitting on the latest chunk only.

    python -m bench.weights_stream A|B OUTDIR
"""
import json
import os
import random
import sys
import time
import zipfile
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from continual.weights import CategoryLearner, GlimmerSpace, SuffRidge, kernel_ridge_predict  # noqa: E402

WORDNET = "/srv/ai/datasets/nlp/nltk/wordnet.zip"
DOMAINS = ["noun.artifact", "noun.person", "noun.animal", "noun.plant", "noun.food", "noun.act"]


def groups_by_domain(space, level=1):
    """level 1: siblings under one direct hypernym (astra's groups); level 2: cousins under one grandparent
    (bigger groups, so more WordNet domains have enough of them)."""
    lex = {}
    with zipfile.ZipFile(WORDNET) as db:
        for line in db.open("wordnet/lexnames"):
            f = line.decode().split()
            lex[f[0]] = f[1]
        first = {}
        for line in db.open("wordnet/index.noun"):
            if line.startswith(b" "):
                continue
            fields = line.split()
            term = fields[0].decode("ascii")
            if term in space.index and term.isalpha():
                first[term] = fields[6 + int(fields[3])]
        g = defaultdict(list)
        gdom = {}
        hyper, members = {}, {}
        for line in db.open("wordnet/data.noun"):
            if line.startswith(b" "):
                continue
            f = line.split(b"|")[0].split()
            end = 4 + 2 * int(f[3], 16)
            parent = next((f[i + 1] for i in range(end + 1, len(f), 4) if f[i] == b"@"), None)
            if not parent:
                continue
            hyper[f[0]] = parent
            for item in f[4:end:2]:
                t = item.decode("ascii").lower()
                if first.get(t) == f[0]:
                    members.setdefault(f[0], []).append((space.index[t], lex[f[1].decode()]))
    for syn, mem in members.items():
        p = hyper.get(syn)
        for _ in range(level - 1):
            p = hyper.get(p, p) if p else p
        if p is None:
            continue
        for i, d in mem:
            g[p].append(i)
            gdom.setdefault(p, []).append(d)
    out = defaultdict(list)
    used = set()
    g = {p: v for p, v in g.items()}
    for p, v in sorted(g.items()):
        v = sorted(set(v) - used)
        if len(v) >= 5:
            d = max(set(gdom[p]), key=gdom[p].count)
            out[d].append(v)
            used |= set(v)
    return out


def episodes(groups, n, seed, shots=2, queries=3):
    rng = random.Random(seed)
    for _ in range(n):
        gs = rng.sample(groups, 5)
        terms = [rng.sample(g, shots + queries) for g in gs]
        sup = [t for row in terms for t in row[:shots]]
        sl = [c for c in range(5) for _ in range(shots)]
        qry = [t for row in terms for t in row[shots:]]
        ql = [c for c in range(5) for _ in range(queries)]
        yield sup, sl, qry, ql


def evaluate(learner, eps):
    hit = tot = 0
    for sup, sl, qry, ql in eps:
        pred, _ = learner.classify(sup, sl, qry)
        hit += sum(int(p == q) for p, q in zip(pred, ql))
        tot += len(ql)
    return hit / tot


def part_a(out, level=1):
    t0 = time.time()
    space = GlimmerSpace.get()
    G = groups_by_domain(space, level)
    if level > 1:
        global DOMAINS
        DOMAINS = [d for d, _ in sorted(((d, len(v)) for d, v in G.items()), key=lambda t: -t[1])][:6]
    doms = [d for d in DOMAINS if len(G.get(d, [])) >= 24]
    print("groups per domain", {d: len(G[d]) for d in doms}, flush=True)
    rng = random.Random(7)
    split = {}
    for d in doms:
        gs = list(G[d])
        rng.shuffle(gs)
        split[d] = (gs[::2], gs[1::2])
    N_TRAIN, N_TEST = 120, 150
    # a quarter of each domain's training groups is held out as the gate's dev set (dev episodes drawn from the
    # training groups themselves were useless: 92% dev vs 43% test, the adapter had learned those very groups)
    devg = {d: split[d][0][:max(5, len(split[d][0]) // 4)] for d in doms}
    split = {d: (split[d][0][len(devg[d]):], split[d][1]) for d in doms}
    train = {d: list(episodes(split[d][0], N_TRAIN, 100 + i)) for i, d in enumerate(doms)}
    test = {d: list(episodes(split[d][1], N_TEST, 900 + i)) for i, d in enumerate(doms)}
    frozen = CategoryLearner(use_adapter=False, use_mix=False)
    base = {d: evaluate(frozen, test[d]) for d in doms}
    print("frozen", base, flush=True)
    res = {"domains": doms, "frozen": base, "groups": {d: [len(split[d][0]), len(split[d][1])] for d in doms}}
    systems = {"mix": dict(use_adapter=False, use_mix=True), "adapter": dict(use_adapter=True, use_mix=False),
               "both": dict(use_adapter=True, use_mix=True)}
    seq = {k: CategoryLearner(**kw) for k, kw in systems.items()}
    R = {k: [] for k in list(systems) + ["latest", "gated"]}
    # gated: statistics always accumulate (nothing is forgotten), but the deployed function (which parts are
    # switched on) changes only if no seen domain's dev accuracy drops; dev = 40 episodes from training groups
    dev = {d: list(episodes(devg[d], 40, 500 + i)) for i, d in enumerate(doms)}
    deployed = (frozen, "frozen")
    gate_log = []
    for i, d in enumerate(doms):
        for sup, sl, _, _ in train[d]:
            for L in seq.values():
                L.update(sup, sl)
        seen = doms[:i + 1]
        old_dev = {e: evaluate(deployed[0], dev[e]) for e in seen}
        best = None
        for name, (um, ua) in {"mix": (True, False), "adapter": (False, True), "both": (True, True)}.items():
            L = seq["both"].copy()
            L.use_mix, L.use_adapter = um, ua
            L._solved = None
            dv = {e: evaluate(L, dev[e]) for e in seen}
            ok = all(dv[e] >= old_dev[e] - 1e-9 for e in seen)
            if ok and (best is None or np.mean(list(dv.values())) > best[2]):
                best = (L, name, np.mean(list(dv.values())), dv)
        if best is not None and best[2] > np.mean(list(old_dev.values())):
            deployed = (best[0], best[1])
        gate_log.append({"stage": d, "old_dev": old_dev, "chosen": deployed[1], "cand": best[3] if best else None})
        print("gate", gate_log[-1], flush=True)
        latest = CategoryLearner(use_adapter=True, use_mix=True)
        for sup, sl, _, _ in train[d]:
            latest.update(sup, sl)
        for k, L in list(seq.items()) + [("latest", latest), ("gated", deployed[0])]:
            row = [evaluate(L, test[e]) for e in doms]
            R[k].append(row)
        print(i, d, {k: [round(x, 3) for x in R[k][-1]] for k in R}, round(time.time() - t0), flush=True)
    # joint: all statistics at once, in a different order
    joint = CategoryLearner(use_adapter=True, use_mix=True)
    allep = [e for d in doms for e in train[d]]
    random.Random(3).shuffle(allep)
    for sup, sl, _, _ in allep:
        joint.update(sup, sl)
    b = seq["both"]
    eq = {"mixA_maxdiff": float(np.abs(joint.mix.A - b.mix.A).max()), "mixA_max": float(np.abs(b.mix.A).max()),
          "Sw_maxdiff": float(np.abs(joint.scatter.Sw - b.scatter.Sw).max()), "Sw_max": float(np.abs(b.scatter.Sw).max()),
          "Sb_maxdiff": float(np.abs(joint.scatter.Sb - b.scatter.Sb).max()), "Sb_max": float(np.abs(b.scatter.Sb).max())}
    wj, Wj = joint.solve(); ws, Ws = b.solve()
    eq["mix_weights_maxdiff"] = float(np.abs(wj - ws).max())
    eq["adapter_subspace_maxdiff"] = float(np.abs(np.abs(Wj @ Ws.T / (np.linalg.norm(Wj, axis=1)[:, None] * np.linalg.norm(Ws, axis=1)[None])) - np.eye(len(Wj))).diagonal().__abs__().max())
    eq["joint_acc"] = [evaluate(joint, test[e]) for e in doms]
    eq["seq_acc"] = R["both"][-1]
    # identical predictions on every test query?
    agree = tot = 0
    for e in doms:
        for sup, sl, qry, ql in test[e][:40]:
            p1, _ = joint.classify(sup, sl, qry); p2, _ = b.classify(sup, sl, qry)
            agree += sum(int(x == y) for x, y in zip(p1, p2)); tot += len(p1)
    eq["prediction_agreement"] = agree / tot
    print("equivalence", eq, flush=True)
    res["equivalence"] = eq
    # cross-domain: adapter + mixture from one domain only, evaluated on each domain
    cross = []
    for d in doms:
        L = CategoryLearner(use_adapter=True, use_mix=True)
        for sup, sl, _, _ in train[d]:
            L.update(sup, sl)
        cross.append([evaluate(L, test[e]) for e in doms])
        print("cross from", d, [round(x, 3) for x in cross[-1]], flush=True)
    res["cross"] = cross
    res["gate_log"] = gate_log
    res["R"] = R
    T = len(doms)
    met = {}
    for k in R:
        M = np.array(R[k])
        met[k] = {"ACC": float(M[-1].mean()), "BWT": float(np.mean([M[-1][j] - M[j][j] for j in range(T - 1)])),
                  "FWT": float(np.mean([M[j - 1][j] - base[doms[j]] for j in range(1, T)]))}
    res["metrics"] = met
    res["frozen_mean"] = float(np.mean(list(base.values())))
    print(json.dumps(met, indent=1), "frozen mean", res["frozen_mean"], flush=True)
    json.dump(res, open(os.path.join(out, "weights_A%s.json" % ("" if level == 1 else level)), "w"), indent=1)


# ---------------------------------------------------------------- part B
PENLOGIC_WEIGHTS = "/home/trevor/Projects/Research/penlogic/glimmer-v1"


def ridge_stats(X, y):
    """astra's fit(): centred per question, one-hot minus 1/4 targets. Returns (gram, Xᵀz)."""
    Xc = X - X.mean(axis=1, keepdims=True)
    Xc = Xc.reshape(-1, X.shape[2])
    z = (np.eye(4)[y] - 0.25).ravel()
    return Xc.T @ Xc, Xc.T @ z


def ridge_solve(gram, xz):
    return np.linalg.solve(gram + np.diag(np.maximum(np.diag(gram) * 0.03, 0.001)), xz)


def bank_stats(q, a, y):
    contrast = a - a.mean(1, keepdims=True)
    return q.T @ contrast[np.arange(len(contrast)), y]


def acc(X, y, w, q=None, a=None, m=None, gamma=0.0):
    s = X @ w
    if m is not None:
        s = s + gamma * np.einsum("ij,ikj->ik", q @ m, a)
    return float((s.argmax(1) == y).mean())


def part_b(out):
    f = np.load(os.path.join(PENLOGIC_WEIGHTS, "features.npz"))
    X, Y, part = f["X"], f["Y"], f["part"]
    g = np.load(os.path.join(PENLOGIC_WEIGHTS, "pooled.npz"))
    q, a = g["q"], g["a"]
    train = part >= 1
    test = part == 0
    # topic clusters (k-means on question vectors, fixed seed) = stream stages
    rng = np.random.default_rng(0)
    Q = q[train]
    C = Q[rng.choice(len(Q), 5, replace=False)]
    for _ in range(25):
        lab = np.argmax(Q @ C.T, 1)
        C = np.stack([Q[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(5)])
        C /= np.linalg.norm(C, axis=1, keepdims=True)
    tr_idx = np.nonzero(train)[0]
    te_idx = np.nonzero(test)[0]
    tr_lab = lab
    te_lab = np.argmax(q[te_idx] @ C.T, 1)
    print("chunks", np.bincount(tr_lab), np.bincount(te_lab), flush=True)
    gram = np.zeros((38, 38)); xz = np.zeros(38); M = np.zeros((512, 512)); nseen = 0
    Rs, Rl = [], []
    gamma = 0.5
    for k in range(5):
        idx = tr_idx[tr_lab == k]
        G, v = ridge_stats(X[idx], Y[idx])
        gram += G; xz += v; M += bank_stats(q[idx], a[idx], Y[idx]); nseen += len(idx)
        w = ridge_solve(gram, xz)
        wl = ridge_solve(G, v)
        Ml = bank_stats(q[idx], a[idx], Y[idx])
        rs, rl = [], []
        for j in range(5):
            t = te_idx[te_lab == j]
            rs.append(acc(X[t], Y[t], w, q[t], a[t], M, gamma / nseen))
            rl.append(acc(X[t], Y[t], wl, q[t], a[t], Ml, gamma / len(idx)))
        Rs.append(rs); Rl.append(rl)
        print(k, [round(x, 3) for x in rs], [round(x, 3) for x in rl], flush=True)
    Gj, vj = ridge_stats(X[tr_idx], Y[tr_idx])
    wj = ridge_solve(Gj, vj)
    Mj = bank_stats(q[tr_idx], a[tr_idx], Y[tr_idx])
    eq = {"gram_maxdiff": float(np.abs(Gj - gram).max()), "gram_max": float(np.abs(Gj).max()),
          "w_maxdiff": float(np.abs(wj - w).max()), "bank_maxdiff": float(np.abs(Mj - M).max()),
          "bank_max": float(np.abs(Mj).max())}
    sj = X[te_idx] @ wj + gamma / len(tr_idx) * np.einsum("ij,ikj->ik", q[te_idx] @ Mj, a[te_idx])
    ss = X[te_idx] @ w + gamma / len(tr_idx) * np.einsum("ij,ikj->ik", q[te_idx] @ M, a[te_idx])
    eq["same_argmax"] = float((sj.argmax(1) == ss.argmax(1)).mean())
    print("equivalence", eq, flush=True)
    res = {"R_sequential": Rs, "R_latest_only": Rl, "equivalence": eq, "gamma": gamma}
    for name, R_ in (("sequential", Rs), ("latest_only", Rl)):
        R_ = np.array(R_)
        res[name] = {"ACC": float(R_[-1].mean()), "BWT": float(np.mean([R_[-1][j] - R_[j][j] for j in range(4)]))}
    print(json.dumps({k: res[k] for k in ("sequential", "latest_only")}), flush=True)
    json.dump(res, open(os.path.join(out, "weights_B.json"), "w"), indent=1)


if __name__ == "__main__":
    if os.environ.get("CONTINUAL_GPUD") == "1":
        # optional: nonneural-gpu's drop-in Scatter (gpu-freeze-2, 4aff9b3); same results to ~1e-13, 4.4x faster on
        # part A per its owner; falls back to the CPU by itself when the GPU is busy
        sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-gpu")
        from gpud.adapters import continual as gpu_continual
        gpu_continual.install()
    os.makedirs(sys.argv[2], exist_ok=True)
    {"A": part_a, "A2": lambda o: part_a(o, 2), "B": part_b}[sys.argv[1]](sys.argv[2])
