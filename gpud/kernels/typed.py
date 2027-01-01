"""(c) Batched typed-program evaluation for the ICL library: many candidate compositions over many example sets
of numbers or lists of numbers, with the semantics of icl.compose.ComposeSolver.states() (nonneural-icl):

  * a state is what a partial program outputs on every example input and on the query;
  * an op applies only when every example value has its input kind (int or list); it fails (no state) when it
    returns None on any value, example or query; it is skipped when it leaves the example values unchanged;
  * only the first path (breadth-first: parent order, then op order) to each tuple of example values is kept
    (the DP's "cheapest path", since every op here has the same cost);
  * the search stops after the first depth at which the example values equal the targets; the answer is that
    path's value on the query.

Values live on the GPU as rows: kind (0 int, 1 list), an int64 scalar, and a zero-padded int64 list with its
length. Python ints are unbounded and int64 is not, so any value whose magnitude would pass 2^50 (or a
primality test above 2^24) cannot be represented. Such a state can never equal the (representable)
targets, so at the last depth it is simply dropped; if it would have been expanded (an earlier depth), its
task is marked `overflow` and should be re-run on the CPU. Covered ops: icl.compose.base_ops() num:* and list:* (all but tostr and join, which
produce strings).
"""
import numpy as np
import torch

from ..registry import kernel
from .grids import SeenSet, _first_new, _MIX

BIG = 1 << 62
I64MAX = (1 << 63) - 1


# ---------------------------------------------------------------- value batches
class V:
    """A batch of values: k kind [R] (0 int, 1 list), iv [R], L [R, M], n [R]."""
    __slots__ = ("k", "iv", "L", "n")

    def __init__(self, k, iv, L, n):
        self.k, self.iv, self.L, self.n = k, iv, L, n


def _pos(L):
    return torch.arange(L.shape[1], device=L.device).view(1, -1)


def _mask(v):
    return _pos(v.L) < v.n.view(-1, 1)


def _as_int(v, x, ok, ovf):
    z = torch.zeros_like(v.n)
    return V(z, x, torch.zeros_like(v.L), z), ok, ovf | (ok & (x.abs() > BIG))


def _as_list(v, L, n, ok, ovf):
    m = _pos(L) < n.view(-1, 1)
    L = torch.where(m, L, torch.zeros_like(L))
    ovf = ovf | (ok & ((L.abs() > BIG) & m).any(1))
    return V(torch.ones_like(n), torch.zeros_like(n), L, n), ok, ovf


def _compact(L, keep):
    """Stable compaction of kept positions to the front; returns (L', n')."""
    M = L.shape[1]
    key = torch.where(keep, _pos(L).expand_as(L), M + _pos(L).expand_as(L))
    o = torch.argsort(key, dim=1)
    return torch.gather(L, 1, o), keep.sum(1)


def _pyrem(x, m):
    return torch.remainder(x, m)


def _floordiv(x, m):
    return torch.div(x, m, rounding_mode="floor")


def _digits(x):
    """digit sum, reversed-digits value, number of digits of |x| (|x| <= 2^50 < 10^16)."""
    a = x.abs()
    s = torch.zeros_like(a)
    r = torch.zeros_like(a)
    nd = torch.zeros_like(a)
    for _ in range(20):
        nz = a > 0
        d = a % 10
        s = s + d
        r = torch.where(nz, r * 10 + d, r)
        nd = nd + nz.long()
        a = a // 10
    return s, r, torch.clamp(nd, min=1)


_SIEVE = {}


def _isprime(x, dev):
    lim = 1 << 24
    sv = _SIEVE.get(dev)
    if sv is None:
        sv = torch.ones(lim + 1, dtype=torch.bool, device=dev)
        sv[:2] = False
        for p in range(2, int(lim ** 0.5) + 1):
            if sv[p]:
                sv[p * p::p] = False
        _SIEVE[dev] = sv
    inside = x <= lim
    return torch.where(inside & (x >= 0), sv[x.clamp(0, lim)], torch.zeros_like(inside)), ~inside


def _num(fn):
    def op(v, dev):
        x = v.iv
        ok = v.k == 0
        ovf = torch.zeros_like(ok)
        out, ok2, ovf2 = fn(x, dev)
        return _as_int(v, out, ok & ok2, ovf | (ok & ovf2))
    op.kind = 0
    return op


def _lst(fn, out_kind):
    def op(v, dev):
        ok = v.k == 1
        r = fn(v, dev)
        if out_kind == 0:
            x, ok2, ovf2 = r
            return _as_int(v, x, ok & ok2, ok & ovf2)
        L, n, ok2, ovf2 = r
        return _as_list(v, L, n, ok & ok2, ok & ovf2)
    op.kind = 1
    return op


T_ = lambda x: torch.ones_like(x, dtype=torch.bool)   # noqa: E731
F_ = lambda x: torch.zeros_like(x, dtype=torch.bool)  # noqa: E731


def _fact(x, dev):
    tab = torch.tensor([1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600], device=dev)
    ok = (x >= 0) & (x <= 12)
    return tab[x.clamp(0, 12)], ok, F_(x)


def _prime(x, dev):
    p, big = _isprime(x, dev)
    return p.long(), T_(x), big


NUM = {
    "neg": lambda x, d: (-x, T_(x), F_(x)),
    "abs": lambda x, d: (x.abs(), T_(x), F_(x)),
    "square": lambda x, d: (x * x, T_(x), x.abs() > (1 << 31)),
    "cube": lambda x, d: (x * x * x, T_(x), x.abs() > (1 << 20)),
    "double": lambda x, d: (2 * x, T_(x), x.abs() > (1 << 61)),
    "half": lambda x, d: (_floordiv(x, 2), _pyrem(x, 2) == 0, F_(x)),
    "succ": lambda x, d: (x + 1, T_(x), F_(x)),
    "pred": lambda x, d: (x - 1, T_(x), F_(x)),
    "digitsum": lambda x, d: (_digits(x)[0], T_(x), F_(x)),
    "revdigits": lambda x, d: (_digits(x)[1] * torch.where(x >= 0, 1, -1), T_(x), x.abs() >= 10 ** 18),
    "ndigits": lambda x, d: (_digits(x)[2], T_(x), F_(x)),
    "factorial": _fact,
    "isprime": _prime,
    "parity": lambda x, d: (_pyrem(x, 2), T_(x), F_(x)),
    "triangular": lambda x, d: (_floordiv(x * (x + 1), 2), T_(x), x.abs() > (1 << 31) - 1),
}


def _rev(v, d):
    idx = (v.n.view(-1, 1) - 1 - _pos(v.L)).clamp(min=0)
    return torch.gather(v.L, 1, idx), v.n, T_(v.n), F_(v.n)


def _sort(desc):
    def f(v, d):
        m = _mask(v)
        fill = torch.full_like(v.L, -I64MAX - 1 if desc else I64MAX)
        s = torch.sort(torch.where(m, v.L, fill), dim=1, descending=desc).values
        return s, v.n, T_(v.n), F_(v.n)
    return f


def _firsts(v):
    m = _mask(v)
    eq = (v.L.unsqueeze(2) == v.L.unsqueeze(1)) & m.unsqueeze(1) & m.unsqueeze(2)
    earlier = torch.tril(torch.ones(v.L.shape[1], v.L.shape[1], dtype=torch.bool, device=v.L.device), -1)
    return m & ~(eq & earlier).any(2)


def _unique(v, d):
    L, n = _compact(v.L, _firsts(v))
    return L, n, T_(n), F_(n)


def _filter(pred):
    def f(v, d):
        L, n = _compact(v.L, _mask(v) & pred(v.L))
        return L, n, T_(n), F_(n)
    return f


def _mred(kind):
    def f(v, d):
        m = _mask(v)
        ne = v.n > 0
        if kind == "max":
            x = torch.where(m, v.L, torch.full_like(v.L, -I64MAX - 1)).max(1).values
        elif kind == "min":
            x = torch.where(m, v.L, torch.full_like(v.L, I64MAX)).min(1).values
        elif kind == "first":
            x = v.L[:, 0]
        else:
            x = torch.gather(v.L, 1, (v.n - 1).clamp(min=0).view(-1, 1)).view(-1)
        return torch.where(ne, x, torch.zeros_like(x)), ne, F_(ne)
    return f


def _shift(v, d):       # tail
    L = torch.roll(v.L, -1, 1)
    return L, (v.n - 1).clamp(min=0), T_(v.n), F_(v.n)


def _init(v, d):
    return v.L, (v.n - 1).clamp(min=0), T_(v.n), F_(v.n)


def _abssum(v):
    return torch.where(_mask(v), v.L, torch.zeros_like(v.L)).abs().double().sum(1)


def _cumsum(v, d):
    return torch.cumsum(torch.where(_mask(v), v.L, torch.zeros_like(v.L)), 1), v.n, T_(v.n), _abssum(v) > 4e18


def _diff(v, d):
    L = torch.roll(v.L, -1, 1) - v.L
    return L, (v.n - 1).clamp(min=0), T_(v.n), ((v.L.abs() > (1 << 61)) & _mask(v)).any(1)


def _map(fn, guard=None):
    def f(v, d):
        m = _mask(v)
        ovf = ((v.L.abs() > guard) & m).any(1) if guard else F_(v.n)
        return fn(v.L), v.n, T_(v.n), ovf
    return f


def _stride(start):
    def f(v, d):
        idx = (start + 2 * _pos(v.L)).clamp(max=v.L.shape[1] - 1).expand_as(v.L)
        n = (v.n + 1 - start) // 2
        return torch.gather(v.L, 1, idx), n.clamp(min=0), T_(v.n), F_(v.n)
    return f


LST = {
    "reverse": (_rev, 1), "sort": (_sort(False), 1), "sortdesc": (_sort(True), 1), "unique": (_unique, 1),
    "sum": (lambda v, d: (torch.where(_mask(v), v.L, torch.zeros_like(v.L)).sum(1), T_(v.n), _abssum(v) > 4e18), 0),
    "len": (lambda v, d: (v.n.clone(), T_(v.n), F_(v.n)), 0),
    "max": (_mred("max"), 0), "min": (_mred("min"), 0), "first": (_mred("first"), 0), "last": (_mred("last"), 0),
    "tail": (_shift, 1), "init": (_init, 1),
    "evens": (_filter(lambda L: _pyrem(L, 2) == 0), 1), "odds": (_filter(lambda L: _pyrem(L, 2) != 0), 1),
    "cumsum": (_cumsum, 1), "diff": (_diff, 1),
    "map_square": (_map(lambda L: L * L, 1 << 31), 1), "map_double": (_map(lambda L: 2 * L, 1 << 61), 1),
    "map_succ": (_map(lambda L: L + 1), 1), "map_neg": (_map(lambda L: -L), 1),
    "count_distinct": (lambda v, d: (_firsts(v).sum(1), T_(v.n), F_(v.n)), 0),
    "evens_pos": (_stride(0), 1), "odds_pos": (_stride(1), 1),
}

OPS = [("num:" + k, _num(f)) for k, f in NUM.items()] + [("list:" + k, _lst(f, ok)) for k, (f, ok) in LST.items()]
OP_NAMES = [n for n, _ in OPS]


# ---------------------------------------------------------------- packing (client side)
def pack(tasks, M=None):
    """tasks: list of (examples [(x, y), ...], query) with ints or lists of ints. Returns the kernel's arrays:
    vals_k [R], vals_i [R], vals_L [R, M], vals_n [R], row_task [R], row_role [R] (0 example input, 1 query,
    2 target), plus a list of task indices that can't be packed (other kinds, mixed kinds): solve those on the CPU."""
    rows, skip = [], []
    for t, (ex, q) in enumerate(tasks):
        vals = [x for x, _ in ex] + [q]
        kinds = {_kind(v) for v in vals}
        if len(kinds) != 1 or None in kinds or any(_kind(y) is None for _, y in ex):
            skip.append(t)
            continue
        for x, _ in ex:
            rows.append((t, 0, x))
        rows.append((t, 1, q))
        for _, y in ex:
            rows.append((t, 2, y))
    if M is None:
        M = max([len(v) for _, _, v in rows if isinstance(v, (list, tuple))] + [1])
    R = len(rows)
    k = np.zeros(R, np.int64); iv = np.zeros(R, np.int64); L = np.zeros((R, M), np.int64); n = np.zeros(R, np.int64)
    rt = np.zeros(R, np.int64); rr = np.zeros(R, np.int64)
    for i, (t, role, v) in enumerate(rows):
        rt[i], rr[i] = t, role
        if isinstance(v, (list, tuple)):
            k[i] = 1
            n[i] = len(v)
            L[i, :len(v)] = v
        else:
            iv[i] = int(v)
    return [k, iv, L, n, rt, rr], skip


def _kind(v):
    if isinstance(v, bool):
        return "int"
    if isinstance(v, (int, np.integer)):
        return "int" if abs(int(v)) <= BIG else None
    if isinstance(v, (list, tuple)) and all(isinstance(x, (int, np.integer)) and not isinstance(x, bool)
                                           and abs(int(x)) <= BIG for x in v):
        return "list"
    return None


# ---------------------------------------------------------------- the search
_GEN = torch.Generator().manual_seed(7)
_RH = torch.randint(-(1 << 62), 1 << 62, (2, 4 + 256), generator=_GEN, dtype=torch.long) | 1
_RS = torch.randint(-(1 << 62), 1 << 62, (2, 64), generator=_GEN, dtype=torch.long) | 1


def _hash(v, slot, sidx, n_states, use):
    """Two hashes per state over the rows marked `use` (the example slots)."""
    dev = v.L.device
    R, RS = _RH.to(dev), _RS.to(dev)
    M = v.L.shape[1]
    out = []
    for j in range(2):
        h = v.k * R[j, 0] + v.iv * R[j, 1] + v.n * R[j, 2] + (v.L * R[j, 4:4 + M]).sum(1)
        h = h * RS[j, slot.clamp(max=63)] * use.long()
        out.append(torch.zeros(n_states, dtype=torch.long, device=dev).index_add_(0, sidx, h))
    return out


def _equal(a, b):
    return (a.k == b.k) & (a.iv == b.iv) & (a.n == b.n) & (a.L == b.L).all(1)


def _take(v, idx):
    return V(v.k[idx], v.iv[idx], v.L[idx], v.n[idx])


@kernel("typed.search")
def search(ctx, p, vk, vi, vL, vn, rtask, rrole):
    """Breadth-first composition search over int/list ops for many ICL tasks at once (see module doc).

    inputs: gpud.kernels.typed.pack(tasks)[0]. params: depth (2), ops (names; default all 38).
    returns header {results: [{task, reached, depth, program, answer} ...], overflow: [tasks], states: [...]}.
    program is in application order (first op first); icl writes it right to left joined by " . "."""
    dev = ctx.device
    names = p.get("ops") or OP_NAMES
    opd = dict(OPS)
    ops = [opd[nm] for nm in names]
    nops = len(ops)
    depth = int(p.get("depth", 2))
    want_states = bool(p.get("return_states", False))
    states1 = None
    rtask = np.asarray(rtask); rrole = np.asarray(rrole)
    tasks = np.unique(rtask)
    T = len(tasks)
    tix = {int(t): i for i, t in enumerate(tasks)}
    # per task: rows of example inputs + query (slots), and target rows
    slot_rows, tgt_rows = [], []
    for t in tasks:
        r = np.flatnonzero(rtask == t)
        slot_rows.append(r[rrole[r] != 2])
        tgt_rows.append(r[rrole[r] == 2])
    nslot = np.array([len(s) for s in slot_rows])
    nex = nslot - 1
    allv = V(ctx.t(vk), ctx.t(vi), ctx.t(vL), ctx.t(vn))
    # targets laid out like the example slots of one state per task
    tg = _take(allv, ctx.t(np.concatenate(tgt_rows)))
    tg_off = np.concatenate([[0], np.cumsum(nex)])
    results = [{"task": int(t), "reached": False, "depth": None, "program": None, "answer": None} for t in tasks]
    overflow = np.zeros(T, bool)
    done = np.zeros(T, bool)
    hist = [(np.arange(T), np.full(T, -1), np.full(T, -1))]
    seen = SeenSet(dev)
    mixT = torch.tensor(_MIX, device=dev)

    def layout(st_task):
        n = nslot[st_task]
        st_of_row = np.repeat(np.arange(len(st_task)), n)
        off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
        slot = np.arange(len(st_of_row)) - np.repeat(off[:-1], n)
        is_q = slot == np.repeat(nex[st_task], n)
        # the target row matching each example slot (query rows point anywhere; masked out)
        trow = np.where(is_q, 0, tg_off[st_task][st_of_row] + np.minimum(slot, np.repeat(nex[st_task], n) - 1))
        return {"sidx": ctx.t(st_of_row), "slot": ctx.t(slot), "isq": ctx.t(is_q), "trow": ctx.t(trow),
                "off": off, "n": len(st_task)}

    def program(d, i):
        out = []
        while d > 0:
            _, par, op = hist[d]
            out.append(names[op[i]])
            i = par[i]
            d -= 1
        return list(reversed(out))

    def reach_check(v, L, tasks_of):
        """Per state: example values equal the targets (exact, not hashed)."""
        eq = _equal(v, _take(tg, L["trow"])) | L["isq"]
        bad = torch.zeros(L["n"], dtype=torch.long, device=dev).index_add_(0, L["sidx"], (~eq).long())
        return bad == 0

    def host(v):
        return {"k": ctx.np(v.k), "iv": ctx.np(v.iv), "L": ctx.np(v.L), "n": ctx.np(v.n)}

    def dev_rows(h, r0, r1):
        return V(ctx.t(h["k"][r0:r1]), ctx.t(h["iv"][r0:r1]), ctx.t(h["L"][r0:r1]), ctx.t(h["n"][r0:r1]))

    # depth 0: the inputs
    st_task = np.arange(T)
    L0 = layout(st_task)
    F = _take(allv, ctx.t(np.concatenate(slot_rows)))
    r0 = ctx.np(reach_check(F, L0, st_task))
    for i in np.flatnonzero(r0):
        results[i].update(reached=True, depth=0, program=[], answer=None)
        done[i] = True
    h1, h2 = _hash(F, L0["slot"], L0["sidx"], T, ~L0["isq"])
    seen.add(h1 ^ (ctx.t(st_task) * mixT), h2)
    f_task = st_task if want_states else st_task[~done]     # the CPU DP always expands depth 1
    keep = np.concatenate([np.arange(L0["off"][j], L0["off"][j + 1]) for j in f_task]) if len(f_task) else np.zeros(0, np.int64)
    Fh = host(F)
    Fh = {k_: v_[keep] for k_, v_ in Fh.items()}         # the frontier lives on the host
    del F, allv
    f_ids = f_task.copy()
    fronts = [len(f_task)]
    ev = {"n": 0}
    M = vL.shape[1]
    for d in range(1, depth + 1):
        if len(f_task) == 0:
            break
        last = d == depth
        poff = np.concatenate([[0], np.cumsum(nslot[f_task])]).astype(np.int64)
        kind_all = Fh["k"][poff[:-1]] if len(f_task) else np.zeros(0, np.int64)
        acc = {"task": [], "par": [], "op": [], "rows": []}
        snap = {}

        def take_snapshot():
            snap.update(seen=list(seen.blocks), acc={k_: len(v_) for k_, v_ in acc.items()}, ev=ev["n"],
                        ovf=overflow.copy(), touched=[])

        def rollback():
            seen.blocks[:] = snap["seen"]
            for k_, n_ in snap["acc"].items():
                del acc[k_][n_:]
            ev["n"] = snap["ev"]
            overflow[:] = snap["ovf"]
            for ti in snap["touched"]:
                results[ti].update(reached=False, depth=None, program=None, answer=None)
                done[ti] = False

        def body(c0, c1):
            take_snapshot()
            ptask = f_task[c0:c1]
            nst = c1 - c0
            r0_, r1_ = int(poff[c0]), int(poff[c1])
            F = dev_rows(Fh, r0_, r1_)
            L = layout(ptask)
            kos = kind_all[c0:c1]
            child_valid, child_h1, child_h2, child_reach, child_ovf = [], [], [], [], []
            for k, fn in enumerate(ops):
                out, ok, ovf = fn(F, dev)
                bad = torch.zeros(nst, dtype=torch.long, device=dev).index_add_(0, L["sidx"], (~ok).long())
                sovf = torch.zeros(nst, dtype=torch.long, device=dev).index_add_(0, L["sidx"], ovf.long()) > 0
                same = _equal(out, F) | L["isq"]
                nsame = torch.zeros(nst, dtype=torch.long, device=dev).index_add_(0, L["sidx"], (~same).long())
                applies = ctx.t(kos == fn.kind)
                valid = applies & (bad == 0) & (nsame > 0) & ~sovf
                if not last:
                    a, b = _hash(out, L["slot"], L["sidx"], nst, ~L["isq"])
                    child_h1.append(a); child_h2.append(b)
                child_valid.append(valid)
                child_reach.append(reach_check(out, L, ptask) & valid)
                child_ovf.append(applies & sovf)
                del out, ok, ovf
            ev["n"] += (r1_ - r0_) * nops
            ctx.occupancy((r1_ - r0_) * nops, (r1_ - r0_) * nops)
            RC = ctx.np(torch.stack(child_reach, 1))
            if not last or (want_states and d == 1):   # unrepresentable states that would be used: CPU
                OV = ctx.np(torch.stack(child_ovf, 1))
                for j in np.flatnonzero(OV.any(1)):
                    overflow[int(ptask[j])] = True
            # the first reaching child in breadth-first order is the DP's path (it is always new: the targets
            # were not reached before, and the first occurrence of a tuple is the one the DP keeps)
            flat = np.flatnonzero(RC.ravel())
            if len(flat):
                tj = ptask[flat // nops]
                _, first = np.unique(tj, return_index=True)
                for f in flat[first]:
                    j, k = int(f // nops), int(f % nops)
                    ti = int(ptask[j])
                    if done[ti]:
                        continue
                    qrow = int(L["off"][j] + nex[ti])
                    out, _, _ = ops[k](_take(F, ctx.t(np.array([qrow]))), dev)
                    ans = int(out.iv[0]) if int(out.k[0]) == 0 else [int(x) for x in ctx.np(out.L[0, :int(out.n[0])])]
                    results[ti].update(reached=True, depth=d, program=program(d - 1, int(f_ids[c0 + j])) + [names[k]],
                                       answer=ans)
                    done[ti] = True
                    snap["touched"].append(ti)
            if not last or (want_states and d == 1):
                # breadth-first, first path wins (dedup on the example values, against every earlier depth)
                tt = ctx.t(np.repeat(ptask, nops))
                c1h = torch.stack(child_h1, 1).view(-1) ^ (tt * mixT)
                c2h = torch.stack(child_h2, 1).view(-1)
                valid = torch.stack(child_valid, 1).view(-1)
                if not (want_states and d == 1):     # depth-1 states of every task are wanted, finished or not
                    valid = valid & ~ctx.t(np.repeat(done[ptask], nops))
                newf = _first_new(c1h, c2h, valid, seen)
                seen.add(c1h[newf], c2h[newf])
                fl = ctx.np(torch.nonzero(newf).flatten())
                ej, ek = fl // nops, fl % nops
                # survivors: recompute each op on its surviving parents only, rows to the host, BFS order
                pieces = {}
                for k in np.unique(ek):
                    js = ej[ek == k]
                    rows = ctx.t(np.concatenate([np.arange(L["off"][j], L["off"][j + 1]) for j in js]))
                    out, _, _ = ops[k](_take(F, rows), dev)
                    pieces[k] = (js, host(out))
                if len(fl):
                    start, base = {}, 0
                    for k in sorted(pieces):
                        js = pieces[k][0]
                        n_r = nslot[ptask[js]]
                        st_ = base + np.concatenate([[0], np.cumsum(n_r)[:-1]])
                        for j, s_ in zip(js, st_):
                            start[(int(j), int(k))] = int(s_)
                        base += int(n_r.sum())
                    cat = {key: np.concatenate([pieces[k][1][key] for k in sorted(pieces)]) for key in ("k", "iv", "L", "n")}
                    rows = np.concatenate([np.arange(start[(int(j), int(k))], start[(int(j), int(k))] + nslot[ptask[j]])
                                           for j, k in zip(ej, ek)])
                    acc["rows"].append({key: v_[rows] for key, v_ in cat.items()})
                    acc["task"].append(ptask[ej]); acc["par"].append(f_ids[c0 + ej]); acc["op"].append(ek)
        # bytes per parent state: each op over its rows (values are M int64 plus temporaries)
        ctx.run_chunks(len(f_task), body, est=float(nslot[f_task].mean()) * (M * 8 * 12 + 256) + 64,
                       fixed=seen.nbytes() * 3, on_oom=rollback)
        if want_states and d == 1:
            if acc["task"]:
                states1 = (np.concatenate(acc["task"]), np.concatenate(acc["op"]),
                           {key: np.concatenate([r[key] for r in acc["rows"]]) for key in ("k", "iv", "L", "n")})
        if last or not acc["task"]:
            break
        nt = np.concatenate(acc["task"]); npar = np.concatenate(acc["par"]); nop = np.concatenate(acc["op"])
        allrows = {key: np.concatenate([r[key] for r in acc["rows"]]) for key in ("k", "iv", "L", "n")}
        hist.append((nt, npar, nop))
        keep = ~done[nt]                     # states of unfinished tasks only
        roff = np.concatenate([[0], np.cumsum(nslot[nt])]).astype(np.int64)
        kr = np.flatnonzero(keep)
        rows = np.concatenate([np.arange(roff[j], roff[j + 1]) for j in kr]) if len(kr) else np.zeros(0, np.int64)
        Fh = {key: v_[rows] for key, v_ in allrows.items()}
        f_task, f_ids = nt[kr], kr
        fronts.append(len(f_task))
    evals = ev["n"]
    for i, t in enumerate(tasks):
        if results[i]["reached"] and results[i]["depth"] == 0:
            q = slot_rows[i][-1]
            results[i]["answer"] = int(vi[q]) if vk[q] == 0 else [int(x) for x in vL[q, :vn[q]]]
    ctx.items += evals
    ctx.notes["value_evals"] = evals
    ctx.notes["frontier"] = fronts
    out_arrays = []
    if want_states:
        # depth-1 states in breadth-first order: task position, op index, and their slot values (examples + query)
        if states1 is None:
            z = np.zeros(0, np.int64)
            states1 = (z, z, {"k": z, "iv": z, "L": np.zeros((0, M), np.int64), "n": z})
        t1, o1, r1 = states1
        out_arrays = [tasks[t1].astype(np.int64), o1.astype(np.int64), r1["k"], r1["iv"], r1["L"], r1["n"],
                      nslot[t1].astype(np.int64)]
    return {"results": results, "overflow": [int(tasks[i]) for i in np.flatnonzero(overflow)], "frontier": fronts,
            "ops": names}, out_arrays
