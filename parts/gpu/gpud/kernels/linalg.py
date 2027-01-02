"""(a) Dense linear algebra for learners that keep sufficient statistics.

All kernels are pure functions of their inputs (the client keeps the state), so a restarted service can take
the same request again. Default precision is float64 with TF32 off, which reproduces numpy to rounding
(about 1e-12 relative); pass dtype="float32" for speed when that precision is enough.
"""
import numpy as np
import torch

from ..registry import kernel

DT = {"float64": torch.float64, "float32": torch.float32}


def _dt(p):
    return DT[p.get("dtype", "float64")]


# ---------------------------------------------------------------- sufficient statistics
@kernel("linalg.gram")
def gram(ctx, p, X, Y=None, w=None):
    """XᵀX and XᵀY (optionally row-weighted): the sufficient statistics of least squares.

    inputs X [n, d], optional Y [n, k] or [n], optional row weights w [n]. params dtype.
    returns A [d, d], B [d, k] (if Y). Rows stream through in chunks sized from the live allowance."""
    dt = _dt(p)
    n, d = X.shape
    Y2 = None if Y is None else np.asarray(Y).reshape(n, -1)
    k = 0 if Y2 is None else Y2.shape[1]
    isz = torch.tensor([], dtype=dt).element_size()
    A = torch.zeros(d, d, dtype=dt, device=ctx.device)
    B = torch.zeros(d, max(k, 1), dtype=dt, device=ctx.device)

    def body(s, e):
        Xc = ctx.t(X[s:e], dt)
        if w is not None:
            wc = ctx.t(w[s:e], dt).sqrt_().unsqueeze(1)
            Xc = Xc * wc
        tA = Xc.T @ Xc                       # temporaries first, then add: a chunk that fails adds nothing
        tB = None
        if k:
            Yc = ctx.t(Y2[s:e], dt)
            if w is not None:
                Yc = Yc * wc
            tB = Xc.T @ Yc
        A.add_(tA)
        if tB is not None:
            B[:, :k].add_(tB)
        ctx.occupancy(e - s, e - s)
    ctx.run_chunks(n, body, est=(X.itemsize + 3 * isz) * d + 3 * k * isz, fixed=d * d * isz * 2, lo=16)
    ctx.items += n
    out = [A]
    if k:
        out.append(B[:, :k])
    return {"n": int(n)}, out


@kernel("linalg.scatter")
def scatter(ctx, p, X, labels, groups=None):
    """Within-class and between-class scatter for many labelled episodes at once (the continual agent's Scatter).

    inputs X [n, d], labels [n] (int), optional groups [n] (episode id; default one episode).
    Per episode and class c with n_c rows: Sw += Σ (x - mean_c)(x - mean_c)ᵀ if n_c >= 2 (nw += n_c - 1);
    Sb += Σ_{i<j} (m_i - m_j)(m_i - m_j)ᵀ over the episode's class means (nb += pairs).
    Episodes stream through in chunks. returns Sw [d, d], Sb [d, d]; header nw, nb."""
    dt = _dt(p)
    n, d = X.shape
    isz = torch.tensor([], dtype=dt).element_size()
    labels = np.asarray(labels).astype(np.int64)
    groups = np.zeros(n, np.int64) if groups is None else np.asarray(groups).astype(np.int64)
    order = np.argsort(groups, kind="stable")
    eps, ep_start = np.unique(groups[order], return_index=True)
    ep_off = np.concatenate([ep_start, [n]])
    Sw = torch.zeros(d, d, dtype=dt, device=ctx.device)
    Sb = torch.zeros(d, d, dtype=dt, device=ctx.device)
    tot = {"nw": 0, "nb": 0}
    L = int(labels.max()) + 1 if n else 1

    def body(e0, e1):
        rows = order[ep_off[e0]:ep_off[e1]]
        g, lab = groups[rows], labels[rows]
        uniq, cls = np.unique(g * L + lab, return_inverse=True)
        ncls = len(uniq)
        cntn = np.bincount(cls, minlength=ncls)
        Xt = ctx.t(X[rows], dt)
        ci = ctx.t(cls.astype(np.int64))
        cnt = ctx.t(cntn.astype(np.float64), dt)
        means = torch.zeros(ncls, d, dtype=dt, device=ctx.device).index_add_(0, ci, Xt) / cnt.unsqueeze(1)
        Xt -= means[ci]
        Xt *= (cnt[ci] >= 2).to(dt).unsqueeze(1)
        tw = Xt.T @ Xt                            # one d x d temporary; the between part goes straight into Sb
        del Xt
        # Σ_{i<j}(m_i - m_j)(m_i - m_j)ᵀ = C Σ m mᵀ - (Σ m)(Σ m)ᵀ within each episode
        _, ep_idx, c_per_ep = np.unique(uniq // L, return_inverse=True, return_counts=True)
        ei = ctx.t(ep_idx.astype(np.int64))
        C = ctx.t(c_per_ep.astype(np.float64), dt)
        Msum = torch.zeros(len(c_per_ep), d, dtype=dt, device=ctx.device).index_add_(0, ei, means)
        MC = (means * C[ei].unsqueeze(1)).T
        Sw.add_(tw)
        del tw
        Sb.addmm_(MC, means)
        Sb.addmm_(Msum.T, Msum, alpha=-1.0)
        tot["nw"] += int(np.sum(cntn[cntn >= 2] - 1))
        tot["nb"] += int(np.sum(c_per_ep * (c_per_ep - 1) // 2))
    rows_per_ep = max(1, n // max(1, len(eps)))
    ctx.run_chunks(len(eps), body, est=rows_per_ep * d * (X.itemsize + 3 * isz), fixed=d * d * isz)
    ctx.items += n
    return {"nw": tot["nw"], "nb": tot["nb"]}, [Sw, Sb]


# ---------------------------------------------------------------- solves
def _ridge_batch(ctx, p, As, Bs, lams):
    """Solve (A_i + λ_i I) W_i = B_i for every i, a chunk of systems at a time. As may be a broadcast view."""
    dt = _dt(p)
    m, d = len(lams), As.shape[-1]
    isz = torch.tensor([], dtype=dt).element_size()
    outs = [None] * m

    def body(s, e):
        A = ctx.t(np.ascontiguousarray(As[s:e]), dt)
        A.diagonal(dim1=-2, dim2=-1).add_(ctx.t(np.asarray(lams[s:e], np.float64), dt).view(-1, 1))
        B = ctx.t(np.ascontiguousarray(Bs[s:e]), dt)
        if p.get("method", "solve") == "cholesky":
            L, info = torch.linalg.cholesky_ex(A)
            W = torch.cholesky_solve(B, L)
            bad = info != 0
            if bool(bad.any()):
                W[bad] = torch.linalg.solve(A[bad], B[bad])
        else:
            W = torch.linalg.solve(A, B)
        for i in range(e - s):
            outs[s + i] = W[i]
    ctx.run_chunks(m, body, est=4 * d * d * isz + 3 * d * Bs.shape[-1] * isz)
    return torch.stack(outs)


@kernel("linalg.ridge")
def ridge(ctx, p, A, B):
    """Ridge solve w = (A + λI)⁻¹ B for one or many systems (and one or many λ).

    inputs A [d, d] or [m, d, d], B [d, k] or [m, d, k]. params lam (number or list, one per system or per λ
    sweep), method "solve" (LU, default, matches numpy.linalg.solve) or "cholesky".
    Small jobs with the same d and dtype queued together run as one batched solve."""
    A = np.asarray(A)
    B = np.asarray(B)
    single = A.ndim == 2
    B2 = B.reshape(B.shape[0], -1) if single else B.reshape(B.shape[0], B.shape[1], -1)
    lam = p.get("lam", 1.0)
    lams = np.atleast_1d(np.asarray(lam, np.float64))
    if single:
        As = np.broadcast_to(A, (len(lams),) + A.shape)
        Bs = np.broadcast_to(B2, (len(lams),) + B2.shape)
    else:
        As, Bs = A, B2
        if len(lams) == 1:
            lams = np.repeat(lams, len(As))
    W = _ridge_batch(ctx, p, As, Bs, lams)
    ctx.items += len(lams)
    W = ctx.np(W)
    if single and np.ndim(lam) == 0:
        W = W[0]
    return {}, [W]


def _ridge_key(p, inputs):
    A, B = inputs[0], inputs[1]
    if A is None or np.ndim(A) != 2 or np.ndim(p.get("lam", 1.0)) != 0 or A.shape[0] > 512:
        return None
    return ("ridge", A.shape[0], np.asarray(B).reshape(A.shape[0], -1).shape[1], p.get("dtype", "float64"),
            p.get("method", "solve"))


def _ridge_run_batch(ctx, jobs):
    p0 = jobs[0][0]
    As = np.stack([np.asarray(i[0]) for _, i in jobs])
    Bs = np.stack([np.asarray(i[1]).reshape(As.shape[1], -1) for _, i in jobs])
    lams = [float(p.get("lam", 1.0)) for p, _ in jobs]
    W = ctx.np(_ridge_batch(ctx, p0, As, Bs, lams))
    ctx.items += len(jobs)
    ctx.occupancy(len(jobs), len(jobs))
    return [({}, [W[i]]) for i in range(len(jobs))]


from ..registry import KERNELS  # noqa: E402
KERNELS["linalg.ridge"].batch_key = _ridge_key
KERNELS["linalg.ridge"].run_batch = _ridge_run_batch


@kernel("linalg.rls")
def rls(ctx, p, P, W, X, Y):
    """Recursive least squares, one block of rows at a time (Woodbury): exact ridge on all rows seen so far.

    state P = (λI + Σ xxᵀ)⁻¹ [d, d] and W [d, k]; new rows X [m, d], Y [m, k].
      K = P Xᵀ (I + X P Xᵀ)⁻¹;  W += K (Y - X W);  P -= K X P
    Start from P = I/λ, W = 0. params block (rows per Woodbury step, default 256). returns P, W."""
    dt = _dt(p)
    Pt = ctx.t(P, dt).clone()
    Wt = ctx.t(np.asarray(W).reshape(P.shape[0], -1), dt).clone()
    X = np.asarray(X)
    Y = np.asarray(Y).reshape(len(X), -1)
    blk = int(p.get("block", 256))
    for s in range(0, len(X), blk):
        ctx.checkpoint()
        Xc = ctx.t(X[s:s + blk], dt)
        Yc = ctx.t(Y[s:s + blk], dt)
        PX = Pt @ Xc.T                                     # d x m
        S = Xc @ PX + torch.eye(len(Xc), dtype=dt, device=ctx.device)
        K = torch.linalg.solve(S, PX.T).T                  # d x m   (S symmetric)
        Wt += K @ (Yc - Xc @ Wt)
        Pt -= K @ PX.T
        Pt = (Pt + Pt.T) * 0.5                             # keep P symmetric against rounding drift
    ctx.items += len(X)
    return {}, [ctx.np(Pt), ctx.np(Wt)]


@kernel("linalg.adapter")
def adapter(ctx, p, Sw, Sb):
    """The continual agent's scatter adapter (Scatter.adapter) in closed form on the GPU.

    inputs Sw, Sb [d, d] (sums); params nw, nb, r (32), shrink (0.5). Mirrors the numpy steps exactly:
    shrink Sw/nw towards its trace, whiten with eigh, eigh of the whitened Sb/nb, top-r directions, rescale.
    returns W [r, d], e2 [r]."""
    dt = _dt(p)
    d = Sw.shape[0]
    r = int(p.get("r", 32))
    shrink = float(p.get("shrink", 0.5))
    # in-place and freed as soon as possible: peak is about five d x d matrices plus the eigh workspace
    A = ctx.t(Sw, dt)
    A /= float(p["nw"])
    tr = float(torch.trace(A))
    A *= (1 - shrink)
    A.diagonal().add_(shrink * tr / d)
    ev, U = torch.linalg.eigh(A)
    del A
    U /= ev.clamp(min=1e-9).sqrt()                      # Wh (whitening)
    Sbt = ctx.t(Sb, dt)
    Sbt /= float(p["nb"])
    T = Sbt @ U
    M = U.T @ T
    del T
    e2, V = torch.linalg.eigh(M)
    del M
    idx = torch.argsort(-e2)[:r]
    W = (U @ V[:, idx]).T
    del U, V
    Sbt.diagonal().add_(1e-9)
    Lc = torch.linalg.cholesky(Sbt)
    del Sbt
    W = W * (1.0 / max(1e-9, float(torch.sqrt(torch.mean(torch.sum((W @ Lc) ** 2, 1))))))
    ctx.items += 1
    return {}, [ctx.np(W), ctx.np(e2[idx])]


@kernel("linalg.kernel_ridge")
def kernel_ridge(ctx, p, Fs, Y, Fq):
    """Few-shot kernel ridge for many episodes at once: S = Fq Fsᵀ (Fs Fsᵀ + ρI)⁻¹ Y.

    inputs Fs [B, ns, D], Y [B, ns, C] (one-hot or targets), Fq [B, nq, D]; params ridge (0.15).
    Padding rows: give them zero features and zero targets (they then only add ρ on the diagonal, which does
    not change the real rows' solution). returns S [B, nq, C]."""
    dt = _dt(p)
    rho = float(p.get("ridge", 0.15))
    B_, ns, D = Fs.shape
    nq = Fq.shape[1]
    C = Y.shape[2]
    isz = torch.tensor([], dtype=dt).element_size()
    outs = []
    I = torch.eye(ns, dtype=dt, device=ctx.device)

    def body(s, e):
        fs = ctx.t(Fs[s:e], dt)
        y = ctx.t(Y[s:e], dt)
        fq = ctx.t(Fq[s:e], dt)
        K = fs @ fs.transpose(1, 2) + rho * I
        outs.append(ctx.np(fq @ fs.transpose(1, 2) @ torch.linalg.solve(K, y)))
        ctx.occupancy(e - s, e - s)
    ctx.run_chunks(B_, body, est=((ns + nq) * D * (Fs.itemsize + 2 * isz) + (ns * ns * 4 + ns * C * 2 + nq * ns + nq * C) * isz))
    ctx.items += B_
    return {}, [np.concatenate(outs)]


@kernel("linalg.pool")
def pool(ctx, p, table, ids, offsets):
    """Bag-of-rows pooling: out[b] = Σ table[ids[offsets[b]:offsets[b+1]]], then L2-normalised (astra's encode()).

    inputs table [V, D] (int8 tables are scaled by params scale, e.g. 1/500), ids [N], offsets [B+1].
    params normalize (true), scale (1.0). Empty bags give zero rows. returns [B, D] float32."""
    scale = float(p.get("scale", 1.0))
    T = table if isinstance(table, torch.Tensor) else ctx.t(table)
    off = np.asarray(offsets, np.int64)
    ids = np.asarray(ids, np.int64)
    Bn = len(off) - 1
    outs = []

    def body(b0, b1):
        r0, r1 = off[b0], off[b1]
        bag = ctx.t(np.repeat(np.arange(b1 - b0), np.diff(off[b0:b1 + 1])).astype(np.int64))
        rows = T[ctx.t(ids[r0:r1])].to(torch.float32) * scale
        out = torch.zeros(b1 - b0, T.shape[1], dtype=torch.float32, device=ctx.device).index_add_(0, bag, rows)
        if p.get("normalize", True):
            out = out / out.norm(dim=1, keepdim=True).clamp(min=1e-7)
        outs.append(ctx.np(out))
    per_bag = max(1, len(ids) // max(1, Bn))
    ctx.run_chunks(Bn, body, est=per_bag * T.shape[1] * 12 + T.shape[1] * 8)
    ctx.items += len(ids)
    return {}, [np.concatenate(outs) if outs else np.zeros((0, T.shape[1]), np.float32)]


# ---------------------------------------------------------------- perceptrons
@kernel("linalg.perceptron_score")
def perceptron_score(ctx, p, W, X, b=None):
    """Dense multi-class scores S = X Wᵀ (+ b) and argmax. inputs W [C, d], X [n, d], optional b [C].
    params dtype (default float32 here). returns S [n, C] (if params return_scores) and argmax [n]."""
    dt = DT[p.get("dtype", "float32")]
    Wt = ctx.t(W, dt)
    n, d = X.shape
    S_all, am = [], []

    def body(s, e):
        S = ctx.t(X[s:e], dt) @ Wt.T
        if b is not None:
            S += ctx.t(b, dt)
        am.append(ctx.np(S.argmax(1)))
        if p.get("return_scores", False):
            S_all.append(ctx.np(S))
    ctx.run_chunks(n, body, est=(d * (X.itemsize + 4) + W.shape[0] * 8))
    ctx.items += n
    out = [np.concatenate(am)]
    if S_all:
        out.insert(0, np.concatenate(S_all))
    return {}, out


@kernel("linalg.perceptron_epoch")
def perceptron_epoch(ctx, p, W, X, y, U=None):
    """Mini-batch multi-class perceptron: for each batch of rows, predict with the current W, then add
    lr·(x to the gold row, -x to the predicted row) for every mistake, all at once (an averaged total in U
    if given: U += c·Δ with c = rows seen before the batch, the usual averaging trick).

    Batch size params batch (default 1 = the classic sequential perceptron, exact but slow on a GPU).
    inputs W [C, d] float32, X [n, d], y [n] int; params lr (1.0), epochs (1), c0 (counter start).
    returns W, U (if given), mistakes per epoch."""
    dt = DT[p.get("dtype", "float32")]
    st = {"W": ctx.t(W, dt).clone(), "U": None if U is None else ctx.t(U, torch.float64).clone(),
          "c": int(p.get("c0", 0)), "m": 0}
    lr = float(p.get("lr", 1.0))
    bs = int(p.get("batch", 1))
    n, d = X.shape
    y = np.asarray(y, np.int64)
    mistakes = []
    saved = {}

    def body(s, e):                          # s, e in units of mini-batches
        saved.update(W=st["W"].clone(), U=None if st["U"] is None else st["U"].clone(), c=st["c"], m=st["m"])
        Xb = ctx.t(X[s * bs:min(n, e * bs)], dt)
        yb_all = ctx.t(y[s * bs:min(n, e * bs)])
        Wt, Ut, c = st["W"], st["U"], st["c"]
        m = torch.zeros((), dtype=torch.long, device=ctx.device)
        for i in range(0, len(Xb), bs):
            xb, yb = Xb[i:i + bs], yb_all[i:i + bs]
            pred = (xb @ Wt.T).argmax(1)
            wrong = (pred != yb).to(dt).unsqueeze(1) * lr
            D = torch.zeros_like(Wt)
            D.index_add_(0, yb, xb * wrong)
            D.index_add_(0, pred, -xb * wrong)
            Wt += D
            if Ut is not None:
                Ut += c * D.to(torch.float64)
            m += (pred != yb).sum()
            c += len(xb)
        st["c"] = c
        st["m"] += int(m)

    def undo():
        st.update(W=saved["W"], U=saved["U"], c=saved["c"], m=saved["m"])
    nb = (n + bs - 1) // bs
    for ep in range(int(p.get("epochs", 1))):
        st["m"] = 0
        ctx.run_chunks(nb, body, est=bs * d * (X.itemsize + 12) + 1, fixed=4 * W.size * 8, on_oom=undo)
        mistakes.append(st["m"])
    ctx.items += n * int(p.get("epochs", 1))
    out = [st["W"]] + ([st["U"]] if st["U"] is not None else [])
    return {"mistakes": mistakes, "c": st["c"]}, out


# ---------------------------------------------------------------- hashed perceptron (the structure agent's core.c)
M1 = 0xff51afd7ed558ccd - (1 << 64)
M2 = 0xc4ceb9fe1a85ec53 - (1 << 64)


def _srl(x, k):
    """Logical right shift of int64 holding uint64 bits."""
    return (x >> k) & ((1 << (64 - k)) - 1)


def fin(x):
    """core.c fin() (the murmur3 finaliser) on int64 tensors holding uint64 bits (wrapping multiply)."""
    x = x ^ _srl(x, 33)
    x = x * M1
    x = x ^ _srl(x, 33)
    x = x * M2
    return x ^ _srl(x, 33)


@kernel("hashed.score")
def hashed_score(ctx, p, w, feats, nf=None):
    """Scores for hashed-feature perceptrons (nonneural-structure core.c score()): out[i, k] = Σ_f w[(fin(h_f) &
    mask) + k]. inputs w [(1<<bits) + nclass] float32 (keep it resident with put), feats [n, F] uint64 hashes,
    optional nf [n] (features used per row; the rest is padding). params bits, nclass. returns scores, argmax."""
    bits, K = int(p["bits"]), int(p["nclass"])
    mask = (1 << bits) - 1
    wt = w if isinstance(w, torch.Tensor) else ctx.t(w)
    n, F = feats.shape
    kk = torch.arange(K, device=ctx.device)
    S_all = []

    def body(s, e):
        f = ctx.t(feats[s:e].view(np.int64))
        base = fin(f) & mask                                          # [r, F]
        vals = wt[base.unsqueeze(2) + kk]                              # [r, F, K]
        if nf is not None:
            use = torch.arange(F, device=ctx.device).view(1, F) < ctx.t(np.asarray(nf[s:e], np.int64)).view(-1, 1)
            vals = vals * use.unsqueeze(2)
        S_all.append(ctx.np(vals.sum(1)))
        ctx.occupancy(e - s, e - s)
    ctx.run_chunks(n, body, est=F * (8 * 6 + K * 8 * 3))
    S = np.concatenate(S_all)
    ctx.items += n
    return {}, [S, S.argmax(1)]


@kernel("hashed.update")
def hashed_update(ctx, p, w, u, feats, cls, d, c, nf=None):
    """Apply many averaged-perceptron updates at once: for each row i and feature f,
    w[(fin(h)&mask) + cls_i] += d_i and u[...] += c_i·d_i (core.c update()). With d = ±1 and integer c the sums
    are exact in float32/float64, so the result equals applying the rows one by one. returns w, u."""
    mask = (1 << int(p["bits"])) - 1
    wt = ctx.t(w).clone()
    ut = ctx.t(u).clone()
    feats = np.asarray(feats).view(np.int64)
    n, F = feats.shape

    def body(s, e):
        f = ctx.t(feats[s:e])
        idx = (fin(f) & mask) + ctx.t(np.asarray(cls[s:e], np.int64)).view(-1, 1)
        dv = ctx.t(np.asarray(d[s:e], np.float32)).view(-1, 1).expand(e - s, F)
        cd = (ctx.t(np.asarray(c[s:e], np.float64)) * ctx.t(np.asarray(d[s:e], np.float64))).view(-1, 1).expand(e - s, F)
        if nf is not None:
            use = torch.arange(F, device=ctx.device).view(1, F) < ctx.t(np.asarray(nf[s:e], np.int64)).view(-1, 1)
            idx, dv, cd = idx[use], dv[use], cd[use]
        idx, dv, cd = idx.reshape(-1), dv.reshape(-1).contiguous(), cd.reshape(-1).contiguous()
        wt.index_add_(0, idx, dv)              # both adds are single ops after all allocations
        ut.index_add_(0, idx, cd)
    ctx.run_chunks(n, body, est=F * 8 * 10, fixed=(wt.numel() * 4 + ut.numel() * 8) // 4)
    ctx.items += n
    return {}, [wt, ut]
