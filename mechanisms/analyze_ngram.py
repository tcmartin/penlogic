"""Measurement 4: how much of Qwen3.5-0.8B's prediction looks like an n-gram lookup?
Inputs: baseline.npz (model logprob/argmax per target), ngram_targets.npz (train-split counts).
All comparisons use the same targets: positions p >= 4 in the 64 x 1024 windows."""
import json, numpy as np
from common import OUT

b = np.load(OUT + "/baseline.npz"); g = np.load(OUT + "/ngram_targets.npz")
ids = b["ids"]; lp = b["lp"].astype(np.float64); am = b["am"]; tgt = ids[:, 1:]
W, T1 = lp.shape
sel = np.zeros((W, T1), bool); sel[:, 3:] = True          # p = j+1 >= 4
N = float(g["train_tokens"]); V = 248320
half = np.zeros(W, bool); half[::2] = True                 # even windows: tune; odd windows: report

# ---------------- interpolated absolute-discount n-gram (orders 1..5) ----------------
def ngram_prob(D):
    p = (g["uni_cnt"] + 0.5) / (N + 0.5 * V)
    probs = [p]
    for k in range(1, 5):
        C = g[f"cnt_ctx{k}"].astype(np.float64); c = g[f"cnt_tgt{k}"].astype(np.float64); nd = g[f"ndist{k}"]
        with np.errstate(divide="ignore", invalid="ignore"):
            pk = np.maximum(c - D[k - 1], 0) / C + D[k - 1] * nd / C * p
        p = np.where(C > 0, pk, p)
        probs.append(p)
    return probs

best = None
for d1 in [0.6, 0.75, 0.9]:
    for d2 in [0.7, 0.85, 0.95]:
        D = [d1, d2, d2, d2]
        pr = ngram_prob(D)[4]
        L = -np.log(pr[sel & half[:, None]]).mean()
        if best is None or L < best[0]: best = (L, D)
D = best[1]
probs = ngram_prob(D)
R = {"discounts": D, "train_tokens": int(N)}
ev = sel & ~half[:, None]
R["model_loss_eval"] = float(-lp[ev].mean()); R["model_acc_eval"] = float((am == tgt)[ev].mean())
R["ngram_loss_eval"] = {f"order{k + 1}": float(-np.log(probs[k][ev]).mean()) for k in range(5)}

# argmax with backoff: highest order whose context was seen
amax_bo = {}
cur = np.full(tgt.shape, int(np.argmax(np.bincount(tgt.ravel()))))   # placeholder unigram argmax (frequent token)
amax_bo[1] = cur.copy()
for k in range(1, 5):
    a = g[f"amax{k}"]; cur = np.where(a >= 0, a, cur); amax_bo[k + 1] = cur.copy()
R["ngram_backoff_acc_eval"] = {f"order{k}": float((amax_bo[k] == tgt)[ev].mean()) for k in range(2, 6)}
R["model_argmax_agrees_with_ngram_argmax"] = {f"order{k}": float((amax_bo[k] == am)[sel].mean()) for k in range(2, 6)}
# when model and trigram disagree, who is right?
for k in [3, 5]:
    dis = sel & (amax_bo[k] != am)
    R[f"disagree_order{k}"] = {"frac": float(dis.mean() / sel.mean()), "model_right": float((am == tgt)[dis].mean()),
                               "ngram_right": float((amax_bo[k] == tgt)[dis].mean())}
    ag = sel & (amax_bo[k] == am)
    R[f"agree_order{k}_acc"] = float((am == tgt)[ag].mean())

# by trigram-context frequency (k=2 context = two previous tokens)
def buckets(C):
    edges = [0, 1, 10, 100, 1000, 10000, 10 ** 12]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mk = sel & (C >= lo) & (C < hi) if lo > 0 else sel & (C == 0)
        if mk.sum() == 0: continue
        out.append({"ctx_count": f"{lo}-{hi - 1}" if lo > 0 else "0", "frac": float(mk.sum() / sel.sum()),
                    "model_loss": float(-lp[mk].mean()), "model_acc": float((am == tgt)[mk].mean()),
                    "trigram_interp_loss": float(-np.log(probs[2][mk]).mean()),
                    "5gram_interp_loss": float(-np.log(probs[4][mk]).mean()),
                    "trigram_argmax_acc": float((amax_bo[3] == tgt)[mk].mean()),
                    "model_agrees_trigram": float((amax_bo[3] == am)[mk].mean())})
    return out
R["by_trigram_ctx_count"] = buckets(g["cnt_ctx2"])
R["by_5gram_ctx_count"] = buckets(g["cnt_ctx4"])
# trigram 'confidence' = share of the argmax continuation
with np.errstate(divide="ignore", invalid="ignore"):
    conf = np.where(g["cnt_ctx2"] > 0, g["amax_cnt2"] / np.maximum(g["cnt_ctx2"], 1), 0)
R["by_trigram_confidence"] = []
for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
    mk = sel & (g["cnt_ctx2"] >= 10) & (conf >= lo) & (conf < hi)
    R["by_trigram_confidence"].append({"conf": f"{lo}-{hi}", "frac": float(mk.sum() / sel.sum()),
        "model_loss": float(-lp[mk].mean()), "trigram_loss": float(-np.log(probs[2][mk]).mean()),
        "model_agrees_trigram": float((amax_bo[3] == am)[mk].mean()), "trigram_acc": float((amax_bo[3] == tgt)[mk].mean()),
        "model_acc": float((am == tgt)[mk].mean())})

# ---------------- in-window copy (cache) components ----------------
def cache_probs(ids):
    """Per target: P under (a) longest-match copy: continuation counts after earlier occurrences of the
    longest suffix (up to 8 tokens) of the context that occurred before; (b) unigram cache of the window."""
    Wn, T = ids.shape
    pc = np.zeros((Wn, T - 1)); mlen = np.zeros((Wn, T - 1), int); pu = np.zeros((Wn, T - 1))
    for n in range(Wn):
        s = ids[n].tolist()
        tabs = [dict() for _ in range(9)]   # tabs[k][ctx tuple] -> {next: count}
        uc = {}
        for p in range(1, T):
            t = s[p]
            best_k, dist = 0, None
            for k in range(min(8, p), 0, -1):
                d = tabs[k].get(tuple(s[p - k:p]))
                if d: best_k, dist = k, d; break
            if dist:
                pc[n, p - 1] = dist.get(t, 0) / sum(dist.values()); mlen[n, p - 1] = best_k
            pu[n, p - 1] = uc.get(t, 0) / (p)
            for k in range(1, min(8, p) + 1):
                d = tabs[k].setdefault(tuple(s[p - k:p]), {}); d[t] = d.get(t, 0) + 1
            uc[t] = uc.get(t, 0) + 1
    return pc, mlen, pu

pc, mlen, pu = cache_probs(ids)
np.savez_compressed(OUT + "/cache_targets.npz", pc=pc, mlen=mlen, pu=pu)
png = probs[4]
# copy model loss and model loss by match length
R["by_match_length"] = []
for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 9)]:
    mk = sel & (mlen >= lo) & (mlen < hi)
    if mk.sum() == 0: continue
    R["by_match_length"].append({"match_len": f"{lo}-{hi - 1}", "frac": float(mk.sum() / sel.sum()),
        "copy_top_correct": float((pc[mk] > 0.5).mean()) if lo > 0 else None,
        "copy_p_target_mean": float(pc[mk].mean()) if lo > 0 else None,
        "model_loss": float(-lp[mk].mean()), "model_acc": float((am == tgt)[mk].mean()),
        "5gram_loss": float(-np.log(png[mk]).mean())})

# mixture: P = a(m)*copy + c*unigram_cache + (1-a-c)*ngram, weight a per match-length bucket, tuned on even windows
def mix_loss(mask, a_by_len, c):
    a = np.array(a_by_len)[np.minimum(mlen, 8)]
    p = a * pc + c * pu + (1 - a - c) * png
    return -np.log(p[mask]).mean(), p
grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
a_by_len = [0.0] * 9; c_best = 0.0
for it in range(2):
    for c in [0.0, 0.02, 0.05, 0.1]:
        if mix_loss(sel & half[:, None], a_by_len, c)[0] < mix_loss(sel & half[:, None], a_by_len, c_best)[0]: c_best = c
    for L in range(1, 9):
        bestv = None
        for a in grid:
            if a + c_best >= 1: continue
            tmp = list(a_by_len); tmp[L] = a
            v = mix_loss(sel & half[:, None], tmp, c_best)[0]
            if bestv is None or v < bestv[0]: bestv = (v, a)
        a_by_len[L] = bestv[1]
Lmix, pmix = mix_loss(ev, a_by_len, c_best)
R["mixture"] = {"copy_weight_by_match_len": a_by_len, "unigram_cache_weight": c_best,
                "loss_eval": float(Lmix), "5gram_only_loss_eval": R["ngram_loss_eval"]["order5"],
                "model_loss_eval": R["model_loss_eval"]}
# Mixing the LLM itself with the n-gram+cache: does the code model add anything the LLM lacks?
best = None
for lam in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
    v = -np.log((1 - lam) * np.exp(lp) + lam * pmix)[sel & half[:, None]].mean()
    if best is None or v < best[0]: best = (v, lam)
lam = best[1]
R["llm_plus_code_mixture"] = {"lambda_code": lam, "loss_eval": float(-np.log((1 - lam) * np.exp(lp) + lam * pmix)[ev].mean())}
# gap decomposition: where is the model better than the code mixture?
gap = (-np.log(pmix)) - (-lp)
R["gap_by_bucket"] = []
for name, mk in [("bigram_repeat", b["big"]), ("no_bigram_repeat", ~b["big"]),
                 ("trigram_ctx_seen>=100", g["cnt_ctx2"] >= 100), ("trigram_ctx_seen<10", g["cnt_ctx2"] < 10)]:
    mk = mk & ev
    R["gap_by_bucket"].append({"bucket": name, "frac": float(mk.sum() / ev.sum()), "model_loss": float(-lp[mk].mean()),
                               "code_mixture_loss": float(-np.log(pmix[mk]).mean()), "gap": float(gap[mk].mean()),
                               "share_of_total_gap": float(gap[mk].sum() / gap[ev].sum())})
# same targets as the context-length curve: n-gram with k context tokens vs model with c tokens
cc = np.load(OUT + "/context_curve.npz")
jj = cc["tpos"] - 257          # index into base-window targets
R["context_curve_targets"] = {"ngram": {f"order{k + 1}": float(-np.log(probs[k][:, jj]).mean()) for k in range(5)},
                              "model": {c: float(-cc[f"lp_c{c}"].mean()) for c in [1, 2, 4, 8, 16, 32, 64, 256, 1024]}}
json.dump(R, open(OUT + "/ngram_analysis.json", "w"), indent=1)
print(json.dumps(R, indent=1))
