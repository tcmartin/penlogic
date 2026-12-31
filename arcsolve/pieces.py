"""Greedy composition of partial programs ("pieces"), after icecuber's 2020 ARC solver.

A piece is a search state whose train outputs already have the target shapes. Each piece is right on
some cells and silent (background) on others. The output is built in layers: the first piece that is
not background at a cell decides it; cells no piece claims come from a base grid (all background, or
any full piece such as the input). Pieces are chosen greedily: a piece may only be added if every cell
it newly claims is right on every demonstration, and it must fix at least one wrong cell.

Everything is done with Python integers as bitmasks over the flattened cells of each demonstration.
"""
import time
from collections import Counter
from .g import shape


def _masks(state_grids, targets, bgc, only=None):
    """Per demonstration: (claimed-cell mask, equal-to-target mask). A piece claims its non-background
    cells, or only the cells of colour `only`."""
    out = []
    for z, t, b in zip(state_grids, targets, bgc):
        nz = eq = 0
        bit = 1
        for rz, rt in zip(z, t):
            for a, c in zip(rz, rt):
                if (a != b) if only is None else (a == only):
                    nz |= bit
                if a == c:
                    eq |= bit
                bit <<= 1
        out.append((nz, eq))
    return out


def _bg_colours(targets):
    cs = []
    for t in targets:
        c = Counter(v for r in t for v in r)
        cs.append(c.most_common(1)[0][0])
    return cs


def _layer(grids, base, bgc):
    """grids: list of (grid, colour or None); the first claiming layer decides each cell."""
    h, w = shape(base)
    out = [list(r) for r in base]
    done = [[False] * w for _ in range(h)]
    for g, only in grids:
        for y in range(h):
            r, o, d = g[y], out[y], done[y]
            for x in range(w):
                if not d[x] and ((r[x] != bgc) if only is None else (r[x] == only)):
                    o[x] = r[x]
                    d[x] = True
    return tuple(tuple(r) for r in out)


def _greedy(P, bases, n, full, max_pieces, deadline):
    """P: list of per-demo masks for pieces (indices into the piece list), bases: list of (index, eq masks).
    Returns (base index, [piece indices]) or None."""
    for bi, beq in bases:
        wrong = [full[i] & ~beq[i] for i in range(n)]
        covered = [0] * n
        chosen = []
        while any(wrong[i] & ~covered[i] for i in range(n)) and len(chosen) < max_pieces:
            if time.process_time() > deadline:
                return None
            best, bgain = None, 0
            for pi, ms in enumerate(P):
                gain = 0
                okp = True
                for i in range(n):
                    nz, eq = ms[i]
                    new = nz & ~covered[i]
                    if new & ~eq:
                        okp = False
                        break
                    gain += bin(new & wrong[i]).count("1")
                if okp and gain > bgain:
                    best, bgain = pi, gain
            if best is None:
                break
            chosen.append(best)
            for i in range(n):
                covered[i] |= P[best][i][0]
        if not any(wrong[i] & ~covered[i] for i in range(n)):
            return bi, chosen
    return None


def compose(collected, tin, tout, n_test, deadline, max_pieces=3):
    """collected: list of (path, state) with state = train outputs + test outputs (target-shaped on train).
    Yields (cost, method, predictions)."""
    n = len(tout)
    if n < 2 or not collected:
        return
    bgc = _bg_colours(tout)
    if len(set(bgc)) != 1:
        return
    b = bgc[0]
    full = []
    for t in tout:
        full.append((1 << (len(t) * len(t[0]))) - 1)
    pieces, P, bases = [], [], []
    seen = set()
    for path, st in collected:
        if time.process_time() > deadline:
            return
        if st in seen:
            continue
        seen.add(st)
        if any(v > 9 for z in st for r in z for v in r):
            continue
        cols = {v for z in st[:n] for r in z for v in r} - {b}
        for only in [None] + sorted(cols) if len(cols) > 1 else [None]:
            ms = _masks(st[:n], tout, [b] * n, only)
            # a useful piece: some correct claimed cells in every demonstration
            if all(nz & eq for nz, eq in ms):
                P.append(ms)
                pieces.append((path, st, only))
    if not P:
        return
    # base candidates: all-background grid, the identity, and the pieces closest to the target
    base_list = [("bg", None, [0] * n)]
    ident = [i for i, (path, st, only) in enumerate(pieces) if path == () and only is None]
    scored = sorted(range(len(pieces)), key=lambda i: -sum(bin(P[i][d][1]).count("1") for d in range(n)))
    for i in ident + [i for i in scored if pieces[i][2] is None][:6]:
        base_list.append((">".join(pieces[i][0]) or "id", i, [P[i][d][1] for d in range(n)]))
    # the all-background base: equal wherever the target is background
    bg_eq = []
    for t in tout:
        m, bit = 0, 1
        for r in t:
            for v in r:
                if v == b:
                    m |= bit
                bit <<= 1
        bg_eq.append(m)
    base_list[0] = ("bg", None, bg_eq)
    for bname, bidx, beq in base_list:
        r = _greedy(P, [(bidx, beq)], n, full, max_pieces, deadline)
        if not r:
            continue
        _, chosen = r
        if not chosen:
            continue
        # leave-one-demonstration-out check: the same pieces, chosen without demo j, must still explain j
        loo_ok = True
        if n >= 3:
            for j in range(n):
                keep = [i for i in range(n) if i != j]
                Pj = [[ms[i] for i in keep] for ms in P]
                rj = _greedy(Pj, [(bidx, [beq[i] for i in keep])], n - 1, [full[i] for i in keep], max_pieces, deadline)
                if not rj:
                    loo_ok = False
                    break
                cov = 0
                for pi in rj[1]:
                    nz, eq = P[pi][j]
                    if nz & ~cov & ~eq:
                        loo_ok = False
                        break
                    cov |= nz
                if not loo_ok or (full[j] & ~beq[j] & ~cov):
                    loo_ok = False
                    break
        preds = []
        for k in range(n_test):
            grids = [(pieces[pi][1][n + k], pieces[pi][2]) for pi in chosen]
            if bidx is None:
                h, w = shape(grids[0][0])
                base = tuple((b,) * w for _ in range(h))
            else:
                base = pieces[bidx][1][n + k]
            if any(shape(g) != shape(base) for g, _ in grids):
                preds = None
                break
            preds.append(_layer(grids, base, b))
        if preds is None:
            continue
        name = "+".join(">".join(pieces[pi][0]) + ("" if pieces[pi][2] is None else "@%d" % pieces[pi][2]) for pi in chosen) + "|" + bname
        cost = 2 * len(chosen) + sum(len(pieces[pi][0]) for pi in chosen) + (0 if loo_ok else 8)
        cost += 0 if bidx is None else len(pieces[bidx][0])
        yield cost, "pieces:" + name, preds
