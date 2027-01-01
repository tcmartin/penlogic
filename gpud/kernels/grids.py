"""(b) Batched evaluation of grid programs: breadth-first search over compositions of the ARC agent's 46 ops,
for many tasks at once, with the same semantics as the agent's CPU search (arcsolve/search.py with its
default TRAIN_EQUIV and the learned VALUE ordering switched off):

  * a state is the tuple of a program's outputs on every input of a task (demonstrations, then tests);
  * a child whose state was seen before in its task is dropped (observational equivalence; the first path in
    breadth-first order wins: parent order, then op order);
  * train_equiv: a child whose demonstration outputs alone were seen before is still checked as a solution
    but not expanded;
  * a solution fits every demonstration under one consistent colour map (state colour -> target colour) and
    maps every test output to colours 0-9; cost = depth + 0.5·(colours changed) + 1.5 if there are >= 2
    demonstrations and the map fails leave-one-demonstration-out;
  * a task stops after the first depth that has a solution, or once it has max_solutions (in breadth-first order).

One chunk of frontier states is processed as whole-array work: every op on every grid of every state, two
independent 64-bit hashes per state (duplicates are exact up to probability ~2^-120), the colour-map check
and leave-one-out for all states, and duplicate detection on the GPU by sorting. The host sees only the
surviving children's indices. Grids are flat rows with a state index, so tasks with different numbers of
grids share a chunk without padding.
"""
import numpy as np
import torch

from ..registry import kernel
from . import arcops

S, PAD = arcops.S, arcops.PAD
OPS = arcops.OPS
OP_NAMES = [n for n, _ in OPS]
_GEN = torch.Generator().manual_seed(20270101)
_R = torch.randint(-(1 << 62), 1 << 62, (2, S * S + 2), generator=_GEN, dtype=torch.long) | 1
_RG = torch.randint(-(1 << 62), 1 << 62, (2, 64), generator=_GEN, dtype=torch.long) | 1
_MIX = 0x9E3779B97F4A7C15 - (1 << 64)


def pack_tasks(tasks):
    """Client-side helper: ARC tasks (dicts with train/test lists of {input, output}) -> the kernel's arrays."""
    X, rtask, rdemo, rtgt, TX = [], [], [], [], []
    for t, task in enumerate(tasks):
        for p in task["train"]:
            rtask.append(t); rdemo.append(1); rtgt.append(len(TX))
            X.append(p["input"]); TX.append(p["output"])
        for p in task["test"]:
            rtask.append(t); rdemo.append(0); rtgt.append(-1)
            X.append(p["input"])

    def grids(gs):
        A = np.full((len(gs), S, S), PAD, np.uint8)
        hw = np.zeros((len(gs), 2), np.int64)
        for i, g in enumerate(gs):
            a = np.asarray(g, np.uint8)
            A[i, :a.shape[0], :a.shape[1]] = a
            hw[i] = a.shape
        return A, hw[:, 0].copy(), hw[:, 1].copy()
    Xa, Ha, Wa = grids(X)
    Ta, THa, TWa = grids(TX)
    return [Xa, Ha, Wa, np.array(rtask, np.int64), np.array(rdemo, np.bool_), np.array(rtgt, np.int64), Ta, THa, TWa]


def unpack_predictions(header, arrays):
    """Client-side helper: per task, list of (cost, program, [test predictions as tuples of tuples])."""
    P, PS, PI = arrays
    out = {}
    for i, s in enumerate(header["solutions"]):
        rows = np.flatnonzero(PI == i)
        preds = [tuple(tuple(int(v) for v in r) for r in P[j, :PS[j, 0], :PS[j, 1]]) for j in rows]
        out.setdefault(s["task"], []).append((s["cost"], tuple(s["program"]), preds))
    return out


class Tasks:
    def __init__(self, ctx, X, H, W, rtask, rdemo, rtgt, TX, TH, TW):
        rtask = np.asarray(rtask)
        self.T = int(rtask.max()) + 1 if len(rtask) else 0
        assert np.all(np.diff(rtask) >= 0), "rows must be grouped by task"
        self.nrows = np.bincount(rtask, minlength=self.T)
        self.ndemo = np.bincount(rtask, weights=np.asarray(rdemo), minlength=self.T).astype(np.int64)
        self.start = np.concatenate([[0], np.cumsum(self.nrows)[:-1]]).astype(np.int64)
        self.X, self.H, self.W = ctx.t(X), ctx.t(H), ctx.t(W)
        self.demo = ctx.t(np.asarray(rdemo, np.bool_))
        self.tgt = ctx.t(np.asarray(rtgt, np.int64))
        self.TX, self.TH, self.TW = ctx.t(TX), ctx.t(TH), ctx.t(TW)

    def layout(self, ctx, st_task):
        """Rows for a list of states (their task ids), each state's rows contiguous, in state order."""
        n = self.nrows[st_task]
        st_of_row = np.repeat(np.arange(len(st_task)), n)
        off = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)
        rpos = np.arange(len(st_of_row)) - np.repeat(off, n)
        task_row = self.start[st_task][st_of_row] + rpos
        tr = ctx.t(task_row)
        return {"sidx": ctx.t(st_of_row), "rpos": ctx.t(rpos), "task_row": tr, "demo": self.demo[tr],
                "tgt": self.tgt[tr], "off": np.concatenate([off, [len(st_of_row)]]), "n": len(st_task)}


_DEVC = {}


def _consts(dev):
    c = _DEVC.get(dev)
    if c is None:
        c = _DEVC[dev] = (_R.to(dev), _RG.to(dev), torch.tensor(_MIX, device=dev))
    return c


def _hashes(X, H, W, L):
    """Per state: [full1, train1, full2, train2] (int64, wrapping arithmetic)."""
    dev = X.device
    R, RG, _ = _consts(dev)
    Xl = X.view(X.shape[0], -1).long()
    out = []
    n = L["n"]
    for k in range(2):
        hr = (Xl * R[k, :S * S]).sum(1) + H * R[k, S * S] + W * R[k, S * S + 1]
        hr = hr * RG[k, L["rpos"].clamp(max=63)]
        full = torch.zeros(n, dtype=torch.long, device=dev).index_add_(0, L["sidx"], hr)
        tr = torch.zeros(n, dtype=torch.long, device=dev).index_add_(0, L["sidx"], hr * L["demo"].long())
        out += [full, tr]
    return torch.stack(out, 1)


def _check(tk, X, H, W, ok, L, full=False):
    """Per state: solution flag (and with full=True also colour map [16], map cost, leave-one-out ok)."""
    dev = X.device
    R = X.shape[0]
    n = L["n"]
    sidx, demo = L["sidx"], L["demo"]
    tg = L["tgt"].clamp(min=0)
    TH, TW = tk.TH[tg], tk.TW[tg]
    shape_ok = ok & (H == TH) & (W == TW)
    bad = torch.zeros(n, dtype=torch.long, device=dev)
    bad.index_add_(0, sidx, (demo & ~shape_ok).long() + (~demo & ~ok).long())
    use = (demo & shape_ok).view(R, 1, 1) & arcops.valid_mask(TH, TW)
    a = X.long().clamp(max=15)
    TXr = tk.TX[tg]
    b = TXr.long().clamp(max=9)
    key = torch.where(use, sidx.view(R, 1, 1) * 160 + a * 10 + b, torch.full_like(a, n * 160))
    sh = torch.zeros(n * 160 + 1, dtype=torch.int32, device=dev)
    sh.index_add_(0, key.view(-1), torch.ones(key.numel(), dtype=torch.int32, device=dev))
    sh = sh[:-1].view(n, 16, 10)
    present = sh > 0
    consistent = (present.sum(-1) <= 1).all(-1)
    ar16 = torch.arange(16, device=dev).view(1, 16)
    mp = torch.where(present.any(-1), present.int().argmax(-1), ar16)
    tm = torch.gather(mp[sidx], 1, X.view(R, -1).long().clamp(max=15))
    vm = arcops.valid_mask(H.clamp(0, S), W.clamp(0, S)).view(R, -1)
    tbad = ((tm > 9) & vm).any(1) & ~demo & ok
    bad.index_add_(0, sidx, tbad.long())
    sol = consistent & (bad == 0)
    if not full:
        return sol
    cost = (present.any(-1) & (mp != ar16)).sum(-1)
    # leave one demonstration out: the map fitted on the other demonstrations must reproduce this one
    rkey = torch.where(use, torch.arange(R, device=dev).view(R, 1, 1) * 160 + a * 10 + b, torch.full_like(a, R * 160))
    rh = torch.zeros(R * 160 + 1, dtype=torch.int32, device=dev)
    rh.index_add_(0, rkey.view(-1), torch.ones(rkey.numel(), dtype=torch.int32, device=dev))
    rh = rh[:-1].view(R, 16, 10)
    pm = (sh[sidx] - rh) > 0
    cons_m = (pm.sum(-1) <= 1).all(-1)
    mp_m = torch.where(pm.any(-1), pm.int().argmax(-1), ar16)
    zm = torch.gather(mp_m, 1, X.view(R, -1).long().clamp(max=15))
    tv = arcops.valid_mask(TH, TW).view(R, -1)
    same = ((zm == TXr.view(R, -1).long()) | ~tv).all(1)
    loo_bad = demo & ~(cons_m & same & shape_ok)
    lb = torch.zeros(n, dtype=torch.long, device=dev).index_add_(0, sidx, loo_bad.long())
    return sol, mp, cost, lb == 0, tm


def _cand(tk, X, H, W, ok, tg):
    """Per row (one per parent): output has the target's shape and a consistent colour map to it."""
    dev = X.device
    R = X.shape[0]
    TH, TW = tk.TH[tg], tk.TW[tg]
    shape_ok = ok & (H == TH) & (W == TW)
    use = shape_ok.view(R, 1, 1) & arcops.valid_mask(TH, TW)
    key = torch.where(use, torch.arange(R, device=dev).view(R, 1, 1) * 160 + X.long().clamp(max=15) * 10 +
                      tk.TX[tg].long().clamp(max=9), torch.full((R, S, S), R * 160, dtype=torch.long, device=dev))
    h = torch.zeros(R * 160 + 1, dtype=torch.int32, device=dev)
    h.index_add_(0, key.view(-1), torch.ones(key.numel(), dtype=torch.int32, device=dev))
    cons = ((h[:-1].view(R, 16, 10) > 0).sum(-1) <= 1).all(-1)
    return shape_ok & cons


class SeenSet:
    """Keys seen so far, as a few sorted blocks (merged when there are too many). Keys are (c1, c2) int64."""

    def __init__(self, dev):
        self.blocks = []
        self.dev = dev
        self.collisions = 0

    def contains(self, c1, c2):
        hit = torch.zeros(len(c1), dtype=torch.bool, device=self.dev)
        for b1, b2 in self.blocks:
            pos = torch.searchsorted(b1, c1).clamp(max=len(b1) - 1)
            eq1 = b1[pos] == c1
            eq2 = b2[pos] == c2
            hit |= eq1 & eq2
        return hit

    def add(self, c1, c2):
        if len(c1) == 0:
            return
        o = torch.argsort(c1)
        self.blocks.append((c1[o], c2[o]))
        if len(self.blocks) > 6:
            a1 = torch.cat([b for b, _ in self.blocks]); a2 = torch.cat([b for _, b in self.blocks])
            o = torch.argsort(a1)
            self.blocks = [(a1[o], a2[o])]

    def nbytes(self):
        return sum(b.numel() * 16 for b, _ in self.blocks)


def _first_new(c1, c2, valid, seen):
    """For keys in breadth-first order: True where valid, not in `seen`, and the first occurrence in this batch."""
    dev = c1.device
    n = len(c1)
    big = torch.iinfo(torch.long).max
    k1 = torch.where(valid, c1, torch.full_like(c1, big))
    o = torch.sort(k1, stable=True).indices          # stable: equal keys keep breadth-first order
    s1, s2 = k1[o], c2[o]
    first = torch.ones(n, dtype=torch.bool, device=dev)
    first[1:] = ~((s1[1:] == s1[:-1]) & (s2[1:] == s2[:-1]))
    isfirst = torch.zeros(n, dtype=torch.bool, device=dev)
    isfirst[o] = first
    return valid & isfirst & ~seen.contains(c1, c2)


def fused_step(tk, ops, names, PX, PH_, PW, L, fr, tg0, store=None):
    """Every op on every row of a chunk, with per-state results: V valid, HS hashes, SO solves, CA passes the
    CPU search's first-demonstration test. If `store` is given ([nops, R, S, S] X, [nops, R] H, W), the outputs
    are kept there too. No host synchronisation, so it can be captured in a CUDA graph. Returns also a flag
    that is True if fill_enclosed's fixed flood was still spreading somewhere (then redo the chunk eagerly)."""
    nst = L["n"]
    V, HS, SO, CA = [], [], [], []
    spreading = torch.zeros((), dtype=torch.bool, device=PX.device)
    for k, fn in enumerate(ops):
        if names[k] == "fill_enclosed":
            Xo, Ho, Wo, oko, spr = arcops.fill_enclosed_fixed(PX, PH_, PW)
            spreading = spreading | spr.any()
        else:
            Xo, Ho, Wo, oko = fn(PX, PH_, PW)
        if L.get("off_t") is not None:        # fused kernel: one pass per state for all four results
            from .fusedgrid import fused_check
            v, hs, so, ca = fused_check(tk, Xo, Ho, Wo, oko, L)
            V.append(v); HS.append(hs); SO.append(so); CA.append(ca)
        else:
            V.append(torch.zeros(nst, dtype=torch.long, device=PX.device).index_add_(0, L["sidx"], (~oko).long()) == 0)
            HS.append(_hashes(Xo, Ho, Wo, L))
            SO.append(_check(tk, Xo, Ho, Wo, oko, L))
            CA.append(_cand(tk, Xo[fr], Ho[fr], Wo[fr], oko[fr], tg0.clamp(min=0)) & (tg0 >= 0))
        if store is not None:
            store[0][k].copy_(Xo); store[1][k].copy_(Ho); store[2][k].copy_(Wo)
    return torch.stack(V, 1), torch.stack(HS, 1), torch.stack(SO, 1), torch.stack(CA, 1), spreading


class GraphRunner:
    """fused_step captured once as a CUDA graph for a fixed chunk shape (R rows, up to R states): one launch per
    chunk instead of thousands. Chunks are padded: extra rows belong to a dummy state that is ignored."""

    def __init__(self, ctx, tk, ops, names, R, store, fused=False):
        dev = ctx.device
        self.R, self.dev = R, dev
        self.PX = torch.full((R, S, S), PAD, dtype=torch.uint8, device=dev)
        self.PH = torch.ones(R, dtype=torch.long, device=dev)
        self.PW = torch.ones(R, dtype=torch.long, device=dev)
        self.sidx = torch.full((R,), R, dtype=torch.long, device=dev)       # state R = the dummy
        self.rpos = torch.zeros(R, dtype=torch.long, device=dev)
        self.demo = torch.zeros(R, dtype=torch.bool, device=dev)
        self.tgt = torch.full((R,), -1, dtype=torch.long, device=dev)
        self.fr = torch.zeros(R + 1, dtype=torch.long, device=dev)
        self.tg0 = torch.full((R + 1,), -1, dtype=torch.long, device=dev)
        self.store = (torch.empty(len(ops), R, S, S, dtype=torch.uint8, device=dev),
                      torch.empty(len(ops), R, dtype=torch.long, device=dev),
                      torch.empty(len(ops), R, dtype=torch.long, device=dev)) if store else None
        self.off = torch.full((R + 2,), 0, dtype=torch.long, device=dev) if fused else None
        L = {"sidx": self.sidx, "rpos": self.rpos, "demo": self.demo, "tgt": self.tgt, "n": R + 1, "off_t": self.off,
             "off": None}
        args = (tk, ops, names, self.PX, self.PH, self.PW, L, self.fr, self.tg0, self.store)
        st = torch.cuda.Stream(dev)
        st.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(st):
            fused_step(*args)                                 # warm-up outside the graph
        torch.cuda.current_stream(dev).wait_stream(st)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = fused_step(*args)

    def run(self, ctx, PX, PH_, PW, L, fr, tg0):
        r, n = PX.shape[0], L["n"]
        self.PX[:r].copy_(PX); self.PX[r:].fill_(PAD)
        self.PH[:r].copy_(PH_); self.PH[r:].fill_(1)
        self.PW[:r].copy_(PW); self.PW[r:].fill_(1)
        self.sidx[:r].copy_(L["sidx"]); self.sidx[r:].fill_(self.R)
        self.rpos[:r].copy_(L["rpos"]); self.rpos[r:].fill_(0)
        self.demo[:r].copy_(L["demo"]); self.demo[r:].fill_(False)
        self.tgt[:r].copy_(L["tgt"]); self.tgt[r:].fill_(-1)
        self.fr[:n].copy_(fr); self.fr[n:].fill_(0)
        self.tg0[:n].copy_(tg0); self.tg0[n:].fill_(-1)
        if self.off is not None:     # padding states own no rows; the dummy state R owns the padding rows
            self.off[:n + 1].copy_(torch.as_tensor(L["off"], dtype=torch.long, device=self.dev))
            self.off[n + 1:self.R + 1].fill_(r)
            self.off[self.R + 1] = self.R
        self.graph.replay()
        V, HS, SO, CA, spreading = self.out
        return V[:n], HS[:n], SO[:n], CA[:n], spreading


class EagerRunner:
    """fused_step without a graph (same interface as GraphRunner): for testing the fused path on the CPU."""

    def __init__(self, ctx, tk, ops, names, R, store, fused=False):
        self.tk, self.ops, self.names, self.R, self.want_store, self.fused = tk, ops, names, R, store, fused
        self.store = None

    def run(self, ctx, PX, PH_, PW, L, fr, tg0):
        r = PX.shape[0]
        nops = len(self.ops)
        self.store = (torch.empty(nops, r, S, S, dtype=torch.uint8, device=PX.device),
                      torch.empty(nops, r, dtype=torch.long, device=PX.device),
                      torch.empty(nops, r, dtype=torch.long, device=PX.device)) if self.want_store else None
        if self.fused:
            L = dict(L, off_t=torch.as_tensor(L["off"], dtype=torch.long, device=PX.device))
        return fused_step(self.tk, self.ops, self.names, PX, PH_, PW, L, fr, tg0, self.store)


@kernel("grids.search")
def search(ctx, p, X, H, W, rtask, rdemo, rtgt, TX, TH, TW):
    """Breadth-first program search over the ARC ops for many tasks at once (semantics in the module doc).

    inputs: gpud.kernels.grids.pack_tasks(tasks). params: depth (2), ops (names, default all 46), max_solutions
    (6 per task), train_equiv (true), max_frontier (per task, default 100000; tasks hitting it are reported).
    returns header {solutions: [{task, depth, program, cost, map_cost, loo, map}], frontier, truncated, ops};
    arrays: predictions uint8 [m, 30, 30] (colour map applied), their shapes [m, 2], solution index [m]."""
    dev = ctx.device
    names = p.get("ops") or OP_NAMES
    opd = dict(OPS)
    ops = [opd[n] for n in names]
    nops = len(ops)
    depth = int(p.get("depth", 2))
    max_sol = int(p.get("max_solutions", 6))
    train_equiv = bool(p.get("train_equiv", True))
    max_front = int(p.get("max_frontier", 100000))
    from .fusedgrid import fused_check, available as fused_ok
    fused = bool(p.get("fused", True)) and fused_ok(ctx.device)
    ctx.notes["fused"] = fused
    use_graph = (bool(p.get("graph", False)) and ctx.device.type == "cuda") or p.get("graph") == "eager"
    Runner = EagerRunner if p.get("graph") == "eager" else GraphRunner
    tk = Tasks(ctx, X, H, W, rtask, rdemo, rtgt, TX, TH, TW)
    T = tk.T
    sols = [[] for _ in range(T)]
    preds = []                                    # (solution global order key, task, local idx, grid, h, w)
    done = np.zeros(T, bool)
    truncated = set()
    seen_full, seen_train = SeenSet(dev), SeenSet(dev)
    hist = []                                     # per depth: (task, parent, op) arrays of the stored states
    mixT = torch.tensor(_MIX, device=dev)

    def keys(hs, task_t):
        tm = task_t * mixT
        return hs[:, 0] ^ tm, hs[:, 2], hs[:, 1] ^ tm, hs[:, 3]

    def program(d, i):
        out = []
        while d > 0:
            t_, par, op = hist[d]
            out.append(names[op[i]])
            i = par[i]
            d -= 1
        return list(reversed(out))

    def add_solutions(d, task_of, par_of, op_of, Xs, Hs, Ws, L):
        """States (already known new and solving) in breadth-first order: record up to max_sol per task."""
        sol, mp, cost, loo, tm = _check(tk, Xs, Hs, Ws, torch.ones(len(Xs), dtype=torch.bool, device=dev), L, full=True)
        mp, cost, loo = ctx.np(mp), ctx.np(cost), ctx.np(loo)
        tmn, demo, off = ctx.np(tm), ctx.np(L["demo"]), L["off"]
        Hn, Wn = ctx.np(Hs), ctx.np(Ws)
        for j in range(L["n"]):
            t = int(task_of[j])
            if len(sols[t]) >= max_sol:
                continue
            nd = int(tk.ndemo[t])
            c = d + 0.5 * int(cost[j]) + (1.5 if nd >= 2 and not bool(loo[j]) else 0.0)
            prog = (program(d - 1, int(par_of[j])) + [names[int(op_of[j])]]) if d > 0 else []
            sols[t].append({"task": t, "depth": d, "program": prog, "cost": c, "map_cost": int(cost[j]),
                            "loo": bool(loo[j]), "map": mp[j].tolist()})
            for r in range(off[j], off[j + 1]):
                if not demo[r]:
                    preds.append((t, len(sols[t]) - 1, tmn[r].reshape(S, S).astype(np.uint8), int(Hn[r]), int(Wn[r])))

    # ---------------- depth 0: the inputs themselves (tasks in chunks)
    st_task = np.arange(T)
    hist.append((st_task, np.full(T, -1), np.full(T, -1)))
    snap0 = {}

    def body0(t0, t1):
        snap0.update(sf=list(seen_full.blocks), st=list(seen_train.blocks), sols=[len(x) for x in sols], preds=len(preds))
        ts = st_task[t0:t1]
        L = tk.layout(ctx, ts)
        FX, FH, FW = tk.X[L["task_row"]], tk.H[L["task_row"]], tk.W[L["task_row"]]
        ok0 = torch.ones(len(FX), dtype=torch.bool, device=dev)
        c1, c2, d1, d2 = keys(_hashes(FX, FH, FW, L), ctx.t(ts))
        seen_full.add(c1, c2)
        seen_train.add(d1, d2)
        sol0 = ctx.np(_check(tk, FX, FH, FW, ok0, L))
        if sol0.any():
            js = np.flatnonzero(sol0)
            Lj = tk.layout(ctx, ts[js])
            rows = ctx.t(np.concatenate([np.arange(L["off"][j], L["off"][j + 1]) for j in js]))
            add_solutions(0, ts[js], np.full(len(js), -1), np.full(len(js), -1), FX[rows], FH[rows], FW[rows], Lj)

    def undo0():
        seen_full.blocks[:] = snap0["sf"]; seen_train.blocks[:] = snap0["st"]
        for t, n_ in enumerate(snap0["sols"]):
            del sols[t][n_:]
        del preds[snap0["preds"]:]
    ctx.run_chunks(T, body0, est=float(tk.nrows.mean()) * S * S * 150 if T else 1, on_oom=undo0)
    # like the CPU search, depth 1 is always explored (it stops after the first depth >= 1 with a solution)
    done |= np.array([len(x) >= max_sol for x in sols], bool)
    f_task = st_task[~done]
    f_ids = np.flatnonzero(~done)              # index of each frontier state in hist[d]
    rows0 = np.concatenate([np.arange(tk.start[t], tk.start[t] + tk.nrows[t]) for t in f_task]) if len(f_task) else \
        np.zeros(0, np.int64)
    Xall, Hall, Wall = ctx.np(tk.X), ctx.np(tk.H), ctx.np(tk.W)
    FXn, FHn, FWn = Xall[rows0], Hall[rows0], Wall[rows0]
    fronts = [int(len(f_task))]
    evals = 0

    # the frontier lives on the host (numpy) and goes to the GPU a chunk at a time
    ev = {"n": 0}
    for d in range(1, depth + 1):
        last = d == depth
        n_par = len(f_task)
        if n_par == 0:
            break
        prow = tk.nrows[f_task]
        poff = np.concatenate([[0], np.cumsum(prow)]).astype(np.int64)
        acc = {"task": [], "par": [], "op": [], "X": [], "H": [], "W": []}
        snap = {}

        def take_snapshot():
            snap.update(sf=list(seen_full.blocks), st=list(seen_train.blocks), sols=[len(x) for x in sols],
                        preds=len(preds), acc={k: len(v) for k, v in acc.items()}, ev=ev["n"])

        def rollback():
            seen_full.blocks[:] = snap["sf"]; seen_train.blocks[:] = snap["st"]
            for t, n_ in enumerate(snap["sols"]):
                del sols[t][n_:]
            del preds[snap["preds"]:]
            for k, n_ in snap["acc"].items():
                del acc[k][n_:]
            ev["n"] = snap["ev"]

        def body(c0, c1_):
            take_snapshot()
            r0, r1 = int(poff[c0]), int(poff[c1_])
            PX, PH_, PW = ctx.t(FXn[r0:r1]), ctx.t(FHn[r0:r1]), ctx.t(FWn[r0:r1])
            ptask = f_task[c0:c1_]
            nst = c1_ - c0
            L = tk.layout(ctx, ptask)
            if last:
                # pass A (the CPU search's `cand` test): every op on each parent's first demonstration only;
                # a child can only solve if that output has the target's shape and a consistent colour map
                fr = ctx.t(poff[c0:c1_] - r0)
                tg0 = tk.tgt[ctx.t(tk.start[ptask])]
                CA = torch.empty(nst, nops, dtype=torch.bool, device=dev)
                if fused:
                    ar = torch.arange(nst, device=dev)
                    L1 = {"n": nst, "off": np.arange(nst + 1), "sidx": ar, "rpos": torch.zeros_like(ar),
                          "demo": tk.demo[ctx.t(tk.start[ptask])], "tgt": tg0}
                for k, fn in enumerate(ops):
                    xo, ho, wo, oko = fn(PX[fr], PH_[fr], PW[fr])
                    if fused:
                        CA[:, k] = fused_check(tk, xo, ho, wo, oko, L1)[3]
                    else:
                        CA[:, k] = _cand(tk, xo, ho, wo, oko, tg0.clamp(min=0)) & (tg0 >= 0)
                ev["n"] += nst * nops
                cidx = ctx.np(torch.nonzero(CA.view(-1)).flatten())     # row-major = breadth-first order
                nc = len(cidx)
                V = torch.zeros(nc, dtype=torch.bool, device=dev)
                HS = torch.zeros(nc, 4, dtype=torch.long, device=dev)
                SO = torch.zeros(nc, dtype=torch.bool, device=dev)
                cj, ck = cidx // nops, cidx % nops
                for k in np.unique(ck):
                    sel = np.flatnonzero(ck == k)
                    js = cj[sel]
                    rows = np.concatenate([np.arange(poff[c0 + j] - r0, poff[c0 + j + 1] - r0) for j in js])
                    rt = ctx.t(rows)
                    xo, ho, wo, oko = ops[k](PX[rt], PH_[rt], PW[rt])
                    Lk = tk.layout(ctx, ptask[js])
                    st = ctx.t(sel)
                    if fused:
                        V[st], HS[st], SO[st], _ = fused_check(tk, xo, ho, wo, oko, Lk)
                    else:
                        V[st] = torch.zeros(len(js), dtype=torch.long, device=dev).index_add_(0, Lk["sidx"], (~oko).long()) == 0
                        HS[st] = _hashes(xo, ho, wo, Lk)
                        SO[st] = _check(tk, xo, ho, wo, oko, Lk)
                    ev["n"] += len(rows)
                ctx.occupancy(nc, nst * nops)
                tt = ctx.t(ptask[cj])
                a1, a2, b1, b2 = keys(HS, tt)
                valid = V & ~ctx.t(done[ptask[cj]])
                newf = _first_new(a1, a2, valid, seen_full)
                seen_full.add(a1[newf], a2[newf])
                sol_idx = cidx[ctx.np(torch.nonzero(newf & SO).flatten())]
                exp_idx = np.zeros(0, np.int64)
            else:
                V = torch.empty(nst, nops, dtype=torch.bool, device=dev)
                HS = torch.empty(nst, nops, 4, dtype=torch.long, device=dev)
                SO = torch.empty(nst, nops, dtype=torch.bool, device=dev)
                for k, fn in enumerate(ops):
                    Xo, Ho, Wo, oko = fn(PX, PH_, PW)
                    if fused:
                        V[:, k], HS[:, k], SO[:, k], _ = fused_check(tk, Xo, Ho, Wo, oko, L)
                    else:
                        V[:, k] = torch.zeros(nst, dtype=torch.long, device=dev).index_add_(0, L["sidx"], (~oko).long()) == 0
                        HS[:, k] = _hashes(Xo, Ho, Wo, L)
                        SO[:, k] = _check(tk, Xo, Ho, Wo, oko, L)
                    del Xo, Ho, Wo, oko
                ev["n"] += (r1 - r0) * nops
                ctx.occupancy((r1 - r0) * nops, (r1 - r0) * nops)
                # duplicate detection in breadth-first order (row-major over [parent, op])
                tt = ctx.t(np.repeat(ptask, nops))
                a1, a2, b1, b2 = keys(HS.view(-1, 4), tt)
                valid = V.view(-1) & ~ctx.t(np.repeat(done[ptask], nops))
                newf = _first_new(a1, a2, valid, seen_full)
                seen_full.add(a1[newf], a2[newf])
                if train_equiv:
                    newt = _first_new(b1, b2, newf, seen_train)
                    seen_train.add(b1[newt], b2[newt])
                    expand = newt
                else:
                    expand = newf
                sol_idx = ctx.np(torch.nonzero(newf & SO.view(-1)).flatten())
                exp_idx = ctx.np(torch.nonzero(expand).flatten())
            # solutions (rare): recompute their op on their parent's rows and record them in order
            if len(sol_idx):
                sj, sk = sol_idx // nops, sol_idx % nops
                Xs, Hs, Ws = [], [], []
                for j, k in zip(sj, sk):
                    rr = slice(int(poff[c0 + j] - r0), int(poff[c0 + j + 1] - r0))
                    xo, ho, wo, _ = ops[k](PX[rr], PH_[rr], PW[rr])
                    Xs.append(xo); Hs.append(ho); Ws.append(wo)
                Ls = tk.layout(ctx, ptask[sj])
                add_solutions(d, ptask[sj], f_ids[c0 + sj], sk, torch.cat(Xs), torch.cat(Hs), torch.cat(Ws), Ls)
            # survivors for the next depth: recompute each op on just its surviving parents (pass 2), to the host
            if len(exp_idx):
                ej, ek = exp_idx // nops, exp_idx % nops
                pieces = {}
                for k in np.unique(ek):
                    js = ej[ek == k]
                    rows = ctx.t(np.concatenate([np.arange(poff[c0 + j] - r0, poff[c0 + j + 1] - r0) for j in js]))
                    xo, ho, wo, _ = ops[k](PX[rows], PH_[rows], PW[rows])
                    pieces[k] = (js, ctx.np(xo), ctx.np(ho), ctx.np(wo))
                # back to breadth-first order (parent, op): gather rows child by child
                cat_X = np.concatenate([pieces[k][1] for k in sorted(pieces)])
                cat_H = np.concatenate([pieces[k][2] for k in sorted(pieces)])
                cat_W = np.concatenate([pieces[k][3] for k in sorted(pieces)])
                base, start = 0, {}
                for k in sorted(pieces):
                    js = pieces[k][0]
                    n_r = prow[c0 + js]
                    st_ = base + np.concatenate([[0], np.cumsum(n_r)[:-1]])
                    for j, s_ in zip(js, st_):
                        start[(int(j), int(k))] = int(s_)
                    base += int(n_r.sum())
                rows = np.concatenate([np.arange(start[(int(j), int(k))], start[(int(j), int(k))] + prow[c0 + j])
                                       for j, k in zip(ej, ek)])
                acc["X"].append(cat_X[rows]); acc["H"].append(cat_H[rows]); acc["W"].append(cat_W[rows])
                acc["task"].append(ptask[ej]); acc["par"].append(f_ids[c0 + ej]); acc["op"].append(ek)
        def body_graph(runner, c0, c1_):
            """The same chunk through the captured graph. Returns False (nothing changed) if the chunk must be
            redone eagerly (fill_enclosed's fixed flood was still spreading)."""
            take_snapshot()
            r0, r1 = int(poff[c0]), int(poff[c1_])
            PX, PH_, PW = ctx.t(FXn[r0:r1]), ctx.t(FHn[r0:r1]), ctx.t(FWn[r0:r1])
            ptask = f_task[c0:c1_]
            nst = c1_ - c0
            L = tk.layout(ctx, ptask)
            fr = ctx.t(poff[c0:c1_] - r0)
            tg0 = tk.tgt[ctx.t(tk.start[ptask])]
            V, HS, SO, CA, spreading = runner.run(ctx, PX, PH_, PW, L, fr, tg0)
            if bool(spreading):
                return False
            ev["n"] += (r1 - r0) * nops
            ctx.occupancy(r1 - r0, runner.R)
            tt = ctx.t(np.repeat(ptask, nops))
            a1, a2, b1, b2 = keys(HS.reshape(-1, 4), tt)
            valid = V.reshape(-1) & ~ctx.t(np.repeat(done[ptask], nops))
            if last:
                valid = valid & CA.reshape(-1)      # the CPU search skips non-candidates at the last depth
            newf = _first_new(a1, a2, valid, seen_full)
            seen_full.add(a1[newf], a2[newf])
            if last:
                expand = None
            elif train_equiv:
                newt = _first_new(b1, b2, newf, seen_train)
                seen_train.add(b1[newt], b2[newt])
                expand = newt
            else:
                expand = newf
            sol_idx = ctx.np(torch.nonzero(newf & SO.reshape(-1)).flatten())
            if len(sol_idx):
                sj, sk = sol_idx // nops, sol_idx % nops
                Xs, Hs, Ws = [], [], []
                for j, k in zip(sj, sk):
                    rr = slice(int(poff[c0 + j] - r0), int(poff[c0 + j + 1] - r0))
                    xo, ho, wo, _ = ops[k](PX[rr], PH_[rr], PW[rr])
                    Xs.append(xo); Hs.append(ho); Ws.append(wo)
                add_solutions(d, ptask[sj], f_ids[c0 + sj], sk, torch.cat(Xs), torch.cat(Hs), torch.cat(Ws),
                              tk.layout(ctx, ptask[sj]))
            if expand is not None:
                fl = ctx.np(torch.nonzero(expand).flatten())
                if len(fl):
                    ej, ek = fl // nops, fl % nops
                    rows = np.concatenate([np.arange(poff[c0 + j] - r0, poff[c0 + j + 1] - r0) for j in ej])
                    kk = np.repeat(ek, prow[c0 + ej])
                    sx, sh, sw = runner.store
                    rk, rr_ = ctx.t(kk), ctx.t(rows)
                    acc["X"].append(ctx.np(sx[rk, rr_])); acc["H"].append(ctx.np(sh[rk, rr_]))
                    acc["W"].append(ctx.np(sw[rk, rr_]))
                    acc["task"].append(ptask[ej]); acc["par"].append(f_ids[c0 + ej]); acc["op"].append(ek)
            return True

        runner = None
        # the graph evaluates every child in full; at the last depth the eager path's first-demonstration filter
        # (CPU search's `cand`) cuts the work about 4x, which measured faster (Jan 1: 60 tasks d3 18 s vs 31 s)
        if use_graph and (not last or p.get("graph_last", fused)):
            # rows per graph chunk from the room we have: ~110 kB per row for the ops' temporaries, plus the
            # stored outputs of every op when the next depth needs them
            # measured on the 3090 (Jan 1): a 1,024-row graph peaked at ~10 MB plus the stored outputs
            per_row = 16_000 + (nops * (S * S + 16) if not last else 0)
            R = int(min(int(p.get("graph_rows", 8192)), max(64, ctx.headroom() * 0.6 // per_row)))
            R = 1 << (R.bit_length() - 1)
            while R >= 64 and runner is None:
                try:
                    runner = Runner(ctx, tk, ops, names, R, store=not last, fused=fused)
                except torch.OutOfMemoryError:
                    runner = None
                    ctx.mem.release()
                    R //= 2
                except RuntimeError as e:          # capture refused something: use the eager path
                    ctx.notes["graph_error"] = repr(e)[:300]
                    break
            ctx.notes.setdefault("graph_rows", []).append(R if runner else 0)
        if runner is not None:
            c0 = 0
            while c0 < n_par:
                ctx.checkpoint()
                c1_ = int(np.searchsorted(poff, poff[c0] + runner.R, side="right")) - 1
                c1_ = min(max(c1_, c0 + 1), n_par)
                if poff[c1_] - poff[c0] > runner.R:        # one state bigger than the bucket: eager
                    body(c0, c1_)
                elif not body_graph(runner, c0, c1_):
                    ctx.notes["eager_redo"] = ctx.notes.get("eager_redo", 0) + 1
                    body(c0, c1_)
                c0 = c1_
            del runner
            ctx.mem.release()
        else:
            # bytes per parent: each op's temporaries over its rows (the op, hashing and check: ~150 B per cell)
            ctx.run_chunks(n_par, body, est=float(prow.mean()) * S * S * 150 * (0.3 if last else 1.0),
                           fixed=seen_full.nbytes() * 3 + seen_train.nbytes() * 3, on_oom=rollback)
        done |= np.array([len(x) > 0 for x in sols], bool)
        if last or not acc["task"]:
            break
        nt = np.concatenate(acc["task"]); npar = np.concatenate(acc["par"]); nop = np.concatenate(acc["op"])
        NX, NH, NW = np.concatenate(acc["X"]), np.concatenate(acc["H"]), np.concatenate(acc["W"])
        hist.append((nt, npar, nop))
        # drop finished tasks and cap each task's frontier (reported)
        keep = ~done[nt]
        rank = np.zeros(len(nt), np.int64)
        for t in np.unique(nt):
            m = nt == t
            rank[m] = np.arange(m.sum())
        over = rank >= max_front
        if (over & keep).any():
            truncated.update(int(t) for t in np.unique(nt[over & keep]))
        keep &= ~over
        roff = np.concatenate([[0], np.cumsum(tk.nrows[nt])]).astype(np.int64)
        kr = np.flatnonzero(keep)
        rows = np.concatenate([np.arange(roff[j], roff[j + 1]) for j in kr]) if len(kr) else np.zeros(0, np.int64)
        FXn, FHn, FWn = NX[rows], NH[rows], NW[rows]
        f_task, f_ids = nt[kr], kr
        fronts.append(int(len(f_task)))
        del NX, NH, NW
    evals += ev["n"]
    ctx.items += int(evals)
    ctx.notes["grid_evals"] = int(evals)
    ctx.notes["frontier"] = fronts
    out = [s for t in range(T) for s in sols[t]]
    gidx = {}
    i = 0
    for t in range(T):
        for li in range(len(sols[t])):
            gidx[(t, li)] = i
            i += 1
    P = np.zeros((len(preds), S, S), np.uint8)
    PS = np.zeros((len(preds), 2), np.int64)
    PI = np.zeros(len(preds), np.int64)
    for q, (t, li, z, h, w) in enumerate(preds):
        P[q], PS[q], PI[q] = z, (h, w), gidx[(t, li)]
    return {"solutions": out, "frontier": fronts, "truncated": sorted(truncated), "ops": names,
            "grid_evals": int(evals)}, [P, PS, PI]


@kernel("grids.apply")
def apply(ctx, p, X, H, W):
    """Apply one op (params op) to many grids: inputs X uint8 [n, 30, 30] (15 outside the grid), H, W [n].
    returns X', H', W', ok (ok False where the CPU transform returns None or a grid over 30 x 30)."""
    fn = dict(OPS)[p["op"]]
    n = len(X)
    outs = []

    def body(s, e):
        r = fn(ctx.t(X[s:e]), ctx.t(H[s:e]), ctx.t(W[s:e]))
        outs.append([ctx.np(x) for x in r])
    ctx.run_chunks(n, body, est=S * S * 64)
    ctx.items += n
    return {}, [np.concatenate([o[i] for o in outs]) for i in range(4)]


@kernel("grids.fused_selftest")
def fused_selftest(ctx, p, X, H, W, rtask, rdemo, rtgt, TX, TH, TW):
    """Compiled-kernel identity check inside the service: every op on every task's inputs, fused_check against
    the tensor path (_hashes/_check/_cand; ICL mode against the same closeness and reach computed with tensors).
    returns header {ops, states, mismatches: {op: [fields]}}."""
    from .fusedgrid import fused_check
    dev = ctx.device
    tk = Tasks(ctx, X, H, W, rtask, rdemo, rtgt, TX, TH, TW)
    L = tk.layout(ctx, np.arange(tk.T))
    X0, H0, W0 = tk.X[L["task_row"]], tk.H[L["task_row"]], tk.W[L["task_row"]]
    bad = {}
    fr = torch.as_tensor(L["off"][:-1], device=dev)
    tg0 = tk.tgt[fr]
    for name, fn in OPS:
        Xo, Ho, Wo, oko = fn(X0, H0, W0)
        V = torch.zeros(L["n"], dtype=torch.long, device=dev).index_add_(0, L["sidx"], (~oko).long()) == 0
        HS = _hashes(Xo, Ho, Wo, L)
        SO = _check(tk, Xo, Ho, Wo, oko, L)
        CA = _cand(tk, Xo[fr], Ho[fr], Wo[fr], oko[fr], tg0.clamp(min=0)) & (tg0 >= 0)
        v2, hs2, so2, ca2 = fused_check(tk, Xo, Ho, Wo, oko, L)
        # ICL: reach = all demonstrations equal their targets (shape and cells), every row ok
        tg = L["tgt"].clamp(min=0)
        same_shape = oko & (Ho == tk.TH[tg]) & (Wo == tk.TW[tg])
        eqc = ((Xo == tk.TX[tg]) | ~arcops.valid_mask(tk.TH[tg], tk.TW[tg])).flatten(1).all(1) & same_shape
        notreach = torch.zeros(L["n"], dtype=torch.long, device=dev).index_add_(0, L["sidx"], (L["demo"] & ~eqc).long())
        RE = (notreach == 0) & V
        v3, hs3, re3, cl3 = fused_check(tk, Xo, Ho, Wo, oko, L, icl=True)
        f = [k for k, ok in (("V", torch.equal(V, v2)), ("HS", torch.equal(HS, hs2)), ("SO", torch.equal(SO & V, so2 & v2)),
                             ("CA", torch.equal(CA, ca2)), ("RE", torch.equal(RE, re3)), ("HS_icl", torch.equal(HS, hs3)))
             if not ok]
        if f:
            bad[name] = f
        ctx.items += L["n"]
    return {"ops": len(OPS), "states": int(L["n"]), "mismatches": bad}, []


@kernel("grids.profile")
def profile(ctx, p, *inputs):
    """grids.search under torch.profiler: where the time goes (CUDA kernel time by op, host time, launches)."""
    from torch.profiler import profile as tprof, ProfilerActivity
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if ctx.device.type == "cuda" else [])
    import time as _t
    t0 = _t.time()
    with tprof(activities=acts) as pr:
        h, _ = search(ctx, p, *inputs)
        ctx.sync()
    wall = _t.time() - t0
    ev = pr.key_averages()
    dev_attr = "device_time_total" if hasattr(ev[0], "device_time_total") else "cuda_time_total"
    gpu_total = sum(getattr(e, "self_device_time_total", 0) or 0 for e in ev) / 1e6
    top = sorted(ev, key=lambda e: -(getattr(e, "self_device_time_total", 0) or 0))[:15]
    launches = sum(e.count for e in ev if e.key.startswith("cuda") and "Launch" in e.key)
    return {"wall_s": wall, "gpu_busy_s": gpu_total, "kernel_launches": launches,
            "top_gpu": [(e.key[:60], round((getattr(e, "self_device_time_total", 0) or 0) / 1e6, 3), e.count) for e in top],
            "solutions": len(h["solutions"])}, []
