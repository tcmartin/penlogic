"""Count n-gram statistics on the WikiText-103 train split (tok/train.u32), only for contexts that
occur in the 64 analysis windows, and write per-target statistics to ngram_targets.npz.

For each target position p in base_windows() (p >= 1, index j = p-1, matching target_logprobs):
  for context length k = 1..4 (bigram..5-gram):
    cnt_ctx[k]   count of the k-token context in train
    cnt_tgt[k]   count of context followed by the target
    ndist[k]     number of distinct continuations of the context
    amax[k]      most frequent continuation (-1 if context unseen)
    amax_cnt[k]  its count
  uni_cnt        unigram count of the target
Context tokens come only from inside the window (positions with p < k get cnt_ctx = 0 for that k).
"""
import numpy as np, time
from common import ROOT, OUT, base_windows

V = np.uint64(248320)
MIX = np.uint64(0x9E3779B97F4A7C15)


def ctx_keys(seq, k, start, n):
    """Keys of the k-token contexts ending at positions start-1 .. start+n-2 (i.e. contexts for targets start..start+n-1)."""
    key = np.zeros(n, np.uint64)
    for i in range(k):
        col = seq[start - k + i:start - k + i + n].astype(np.uint64)
        if i < 3:
            key = key * V + col
        else:  # 4-token context does not fit exactly; mix into a 64-bit hash
            key = (key * MIX) ^ (col + np.uint64(0x632BE59BD9B4E019))
    return key


def main():
    t0 = time.time()
    tr = np.memmap(ROOT + "/tok/train.u32", dtype=np.uint32, mode="r")
    tr = np.asarray(tr)  # 0.5 GB
    N = len(tr)
    ids = base_windows()
    W, T = ids.shape
    uni = np.bincount(tr, minlength=int(V)).astype(np.int64)
    res = {"uni_cnt": uni[ids[:, 1:]], "train_tokens": np.int64(N)}
    for k in range(1, 5):
        # needed contexts from the windows
        need, valid = [], []
        for w in range(W):
            s = ids[w].astype(np.uint32)
            # targets p = 1..T-1 ; contexts exist only for p >= k
            kk = np.zeros(T - 1, np.uint64)
            ok = np.arange(1, T) >= k
            kk[ok] = ctx_keys(s, k, k, T - k)
            need.append(kk); valid.append(ok)
        need = np.stack(need); valid = np.stack(valid)
        uniq_need = np.unique(need[valid])
        # train contexts for targets at positions k..N-1
        cks, nxs = [], []
        CH = 1 << 24
        for a in range(k, N, CH):
            n = min(CH, N - a)
            tk = ctx_keys(tr, k, a, n)
            pos = np.minimum(np.searchsorted(uniq_need, tk), len(uniq_need) - 1)
            sel = uniq_need[pos] == tk
            cks.append(tk[sel]); nxs.append(tr[a:a + n][sel].astype(np.uint64))
            del tk, pos, sel
        ck = np.concatenate(cks); nx = np.concatenate(nxs); del cks, nxs
        order = np.lexsort((nx, ck)); ck = ck[order]; nx = nx[order]; del order
        # group (ctx, next)
        newpair = np.ones(len(ck), bool); newpair[1:] = (ck[1:] != ck[:-1]) | (nx[1:] != nx[:-1])
        pstart = np.flatnonzero(newpair)
        pc = np.diff(np.append(pstart, len(ck)))          # pair counts
        pctx = ck[pstart]; pnx = nx[pstart]; del ck, nx
        # group by ctx
        newctx = np.ones(len(pctx), bool); newctx[1:] = pctx[1:] != pctx[:-1]
        cstart = np.flatnonzero(newctx)
        ctx_u = pctx[cstart]
        ctx_cnt = np.add.reduceat(pc, cstart)
        ctx_nd = np.diff(np.append(cstart, len(pctx)))
        ctx_max = np.maximum.reduceat(pc, cstart)
        # argmax continuation per ctx: first pair in group with count == max
        grp = np.repeat(np.arange(len(cstart)), ctx_nd)
        ismax = pc == ctx_max[grp]
        first = np.full(len(cstart), -1, np.int64)
        idx = np.flatnonzero(ismax)
        g = grp[idx]
        firstidx = np.unique(g, return_index=True)[1]
        first[g[firstidx]] = idx[firstidx]
        ctx_amax = pnx[first].astype(np.int64)
        # lookups for each target
        flat = need.reshape(-1)
        ci = np.searchsorted(ctx_u, flat); ci = np.minimum(ci, len(ctx_u) - 1)
        found = (ctx_u[ci] == flat) & valid.reshape(-1)
        cnt_ctx = np.where(found, ctx_cnt[ci], 0)
        nd = np.where(found, ctx_nd[ci], 0)
        am = np.where(found, ctx_amax[ci], -1)
        amc = np.where(found, ctx_max[ci], 0)
        # target pair count
        pairkey_ctx = pctx; tgt = ids[:, 1:].reshape(-1).astype(np.uint64)
        lo = np.searchsorted(pairkey_ctx, flat, "left"); hi = np.searchsorted(pairkey_ctx, flat, "right")
        cnt_tgt = np.zeros(len(flat), np.int64)
        for i in np.flatnonzero(found):
            seg = pnx[lo[i]:hi[i]]
            j = np.searchsorted(seg, tgt[i])
            if j < len(seg) and seg[j] == tgt[i]:
                cnt_tgt[i] = pc[lo[i] + j]
        sh = (W, T - 1)
        res[f"cnt_ctx{k}"] = cnt_ctx.reshape(sh); res[f"cnt_tgt{k}"] = cnt_tgt.reshape(sh)
        res[f"ndist{k}"] = nd.reshape(sh); res[f"amax{k}"] = am.reshape(sh); res[f"amax_cnt{k}"] = amc.reshape(sh)
        print(f"k={k} contexts needed {len(uniq_need)} train matches {pc.sum()} pairs {len(pc)} "
              f"found {found.mean():.3f} t={time.time() - t0:.0f}s", flush=True)
        del pctx, pnx, pc
    np.savez_compressed(OUT + "/ngram_targets.npz", **res)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
