"""CPU fallbacks (numpy) with the same inputs, params and outputs as the GPU kernels.

The client runs these when the service can't be reached in time. They are also the references the
qualification scripts compare the GPU results against (besides the agents' own implementations).
A fallback returns what GPU.call returns: one array, or a tuple of arrays.
"""
import numpy as np

FALLBACKS = {}


def fallback(name):
    def deco(fn):
        FALLBACKS[name] = fn
        return fn
    return deco


def _dt(p):
    return np.float64 if p.get("dtype", "float64") == "float64" else np.float32


@fallback("linalg.gram")
def gram(p, X, Y=None, w=None):
    dt = _dt(p)
    Xf = np.asarray(X, dt)
    if w is not None:
        Xf = Xf * np.sqrt(np.asarray(w, dt))[:, None]
    A = Xf.T @ Xf
    if Y is None:
        return A
    Yf = np.asarray(Y, dt).reshape(len(Xf), -1)
    if w is not None:
        Yf = Yf * np.sqrt(np.asarray(w, dt))[:, None]
    return A, Xf.T @ Yf


@fallback("linalg.scatter")
def scatter(p, X, labels, groups=None):
    dt = _dt(p)
    X = np.asarray(X, dt)
    d = X.shape[1]
    labels = np.asarray(labels)
    groups = np.zeros(len(X), np.int64) if groups is None else np.asarray(groups)
    Sw = np.zeros((d, d), dt)
    Sb = np.zeros((d, d), dt)
    nw = nb = 0
    for g in np.unique(groups):
        Xg, lg = X[groups == g], labels[groups == g]
        means = []
        for c in np.unique(lg):
            Z = Xg[lg == c]
            if len(Z) >= 2:
                D = Z - Z.mean(0)
                Sw += D.T @ D
                nw += len(Z) - 1
            means.append(Z.mean(0))
        means = np.array(means)
        for i in range(len(means)):
            for j in range(i + 1, len(means)):
                dd = means[i] - means[j]
                Sb += np.outer(dd, dd)
                nb += 1
    return Sw, Sb


@fallback("linalg.ridge")
def ridge(p, A, B):
    lam = p.get("lam", 1.0)
    A = np.asarray(A, np.float64)
    B = np.asarray(B, np.float64)
    if A.ndim == 2:
        B2 = B.reshape(len(A), -1)
        lams = np.atleast_1d(lam)
        W = np.stack([np.linalg.solve(A + l * np.eye(len(A)), B2) for l in lams])
        return W[0] if np.ndim(lam) == 0 else W
    lams = np.broadcast_to(np.atleast_1d(lam), (len(A),))
    B2 = B.reshape(B.shape[0], B.shape[1], -1)
    return np.stack([np.linalg.solve(a + l * np.eye(len(a)), b) for a, b, l in zip(A, B2, lams)])


@fallback("linalg.rls")
def rls(p, P, W, X, Y):
    P = np.array(P, np.float64)
    W = np.array(W, np.float64).reshape(len(P), -1)
    Y = np.asarray(Y, np.float64).reshape(len(X), -1)
    blk = int(p.get("block", 256))
    for s in range(0, len(X), blk):
        Xc, Yc = np.asarray(X[s:s + blk], np.float64), Y[s:s + blk]
        PX = P @ Xc.T
        S = Xc @ PX + np.eye(len(Xc))
        K = np.linalg.solve(S, PX.T).T
        W = W + K @ (Yc - Xc @ W)
        P = P - K @ PX.T
        P = (P + P.T) * 0.5
    return P, W


@fallback("linalg.adapter")
def adapter(p, Sw, Sb):
    d = len(Sw)
    r = int(p.get("r", 32))
    shrink = float(p.get("shrink", 0.5))
    Sw = np.asarray(Sw, np.float64) / p["nw"]
    Sb = np.asarray(Sb, np.float64) / p["nb"]
    Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / d * np.eye(d)
    ev, U = np.linalg.eigh(Sw)
    ev = np.maximum(ev, 1e-9)
    Wh = U / np.sqrt(ev)
    M = Wh.T @ Sb @ Wh
    e2, V = np.linalg.eigh(M)
    idx = np.argsort(-e2)[:r]
    W = (Wh @ V[:, idx]).T
    W *= 1.0 / max(1e-9, np.sqrt(np.mean(np.sum((W @ np.linalg.cholesky(Sb + 1e-9 * np.eye(d))) ** 2, 1))))
    return W, e2[idx]


@fallback("linalg.kernel_ridge")
def kernel_ridge(p, Fs, Y, Fq):
    rho = float(p.get("ridge", 0.15))
    dt = _dt(p)
    Fs, Y, Fq = np.asarray(Fs, dt), np.asarray(Y, dt), np.asarray(Fq, dt)
    K = Fs @ Fs.transpose(0, 2, 1) + rho * np.eye(Fs.shape[1])
    return Fq @ Fs.transpose(0, 2, 1) @ np.linalg.solve(K, Y)


@fallback("linalg.pool")
def pool(p, table, ids, offsets):
    T = np.asarray(table)
    out = np.zeros((len(offsets) - 1, T.shape[1]), np.float32)
    scale = float(p.get("scale", 1.0))
    for b in range(len(offsets) - 1):
        r = ids[offsets[b]:offsets[b + 1]]
        if len(r):
            out[b] = (T[r].astype(np.float32) * scale).sum(0)
    if p.get("normalize", True):
        out /= np.maximum(1e-7, np.linalg.norm(out, axis=1, keepdims=True))
    return out


@fallback("linalg.perceptron_score")
def perceptron_score(p, W, X, b=None):
    S = np.asarray(X, np.float32) @ np.asarray(W, np.float32).T
    if b is not None:
        S = S + b
    am = S.argmax(1)
    return (S, am) if p.get("return_scores", False) else am


@fallback("linalg.perceptron_epoch")
def perceptron_epoch(p, W, X, y, U=None):
    W = np.array(W, np.float32)
    U = None if U is None else np.array(U, np.float64)
    X = np.asarray(X, np.float32)
    lr, bs, c = float(p.get("lr", 1.0)), int(p.get("batch", 1)), int(p.get("c0", 0))
    for _ in range(int(p.get("epochs", 1))):
        for s in range(0, len(X), bs):
            xb, yb = X[s:s + bs], np.asarray(y[s:s + bs])
            pred = (xb @ W.T).argmax(1)
            wrong = (pred != yb).astype(np.float32)[:, None] * lr
            D = np.zeros_like(W)
            np.add.at(D, yb, xb * wrong)
            np.add.at(D, pred, -xb * wrong)
            W += D
            if U is not None:
                U += c * D.astype(np.float64)
            c += len(xb)
    return W if U is None else (W, U)


M1, M2 = np.uint64(0xff51afd7ed558ccd), np.uint64(0xc4ceb9fe1a85ec53)


def fin(x):
    x = np.asarray(x, np.uint64)
    with np.errstate(over="ignore"):
        x = x ^ (x >> np.uint64(33))
        x = x * M1
        x = x ^ (x >> np.uint64(33))
        x = x * M2
        return x ^ (x >> np.uint64(33))


@fallback("hashed.score")
def hashed_score(p, w, feats, nf=None):
    mask = np.uint64((1 << int(p["bits"])) - 1)
    K = int(p["nclass"])
    base = (fin(feats) & mask).astype(np.int64)
    vals = np.asarray(w)[base[:, :, None] + np.arange(K)]
    if nf is not None:
        vals = vals * (np.arange(feats.shape[1])[None, :] < np.asarray(nf)[:, None])[:, :, None]
    S = vals.sum(1, dtype=np.float32)
    return S, S.argmax(1)


@fallback("hashed.update")
def hashed_update(p, w, u, feats, cls, d, c, nf=None):
    mask = np.uint64((1 << int(p["bits"])) - 1)
    w, u = np.array(w), np.array(u)
    idx = (fin(feats) & mask).astype(np.int64) + np.asarray(cls, np.int64)[:, None]
    dv = np.broadcast_to(np.asarray(d, np.float32)[:, None], idx.shape)
    cd = np.broadcast_to((np.asarray(c, np.float64) * np.asarray(d, np.float64))[:, None], idx.shape)
    if nf is not None:
        use = np.arange(idx.shape[1])[None, :] < np.asarray(nf)[:, None]
        idx, dv, cd = idx[use], dv[use], cd[use]
    np.add.at(w, idx.ravel(), dv.ravel())
    np.add.at(u, idx.ravel(), cd.ravel())
    return w, u


_B = np.uint64(0x100000001b3)


def _mix_np(h, k):
    with np.errstate(over="ignore"):
        x = h ^ (np.uint64(k) * np.uint64(0x9E3779B97F4A7C15))
        x = x ^ (x >> np.uint64(33)); x = x * M1
        x = x ^ (x >> np.uint64(33)); x = x * M2
        return x ^ (x >> np.uint64(33))


@fallback("text.ngram_counts")
def ngram_counts(p, data):
    k = int(p["k"])
    t = np.asarray(data, np.uint8).astype(np.uint64) + np.uint64(1)
    m = len(t) - k
    if m <= 0:
        z = np.zeros(0, np.int64)
        return z, np.zeros(0, np.uint8), z
    h = np.zeros(m, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(k):
            h = h * _B + t[j:j + m]
    key = _mix_np(h, k).view(np.int64)
    nb = (t[k:] - np.uint64(1)).astype(np.int64)
    comb = np.stack([key, nb], 1)
    u, c = np.unique(comb, axis=0, return_counts=True)
    return u[:, 0], u[:, 1].astype(np.uint8), c.astype(np.int64)


@fallback("text.bm25")
def bm25(p, indptr, indices, tf, qptr, qterms, idf):
    k1, b, topk = float(p.get("k1", 1.2)), float(p.get("b", 0.75)), int(p.get("topk", 10))
    D = len(indptr) - 1
    doc_of = np.repeat(np.arange(D), np.diff(indptr))
    tf = np.asarray(tf, np.float32)
    dlen = np.bincount(doc_of, weights=tf, minlength=D).astype(np.float32)
    avgdl = float(p.get("avgdl", dlen.mean()))
    w = np.asarray(idf, np.float32)[indices] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dlen[doc_of] / avgdl))
    post = {}
    for d, t_, x in zip(doc_of, indices, w):
        post.setdefault(int(t_), []).append((int(d), float(x)))
    I = np.zeros((len(qptr) - 1, min(topk, D)), np.int64)
    Sc = np.zeros((len(qptr) - 1, min(topk, D)), np.float32)
    for q in range(len(qptr) - 1):
        s = np.zeros(D, np.float32)
        for t_ in qterms[qptr[q]:qptr[q + 1]]:
            for d, x in post.get(int(t_), ()):
                s[d] += x
        o = np.argsort(-s, kind="stable")[:min(topk, D)]
        I[q], Sc[q] = o, s[o]
    return I, Sc
