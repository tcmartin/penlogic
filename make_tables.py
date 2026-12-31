"""Build compact discrete tables (source token -> up to K target tokens with weights) on Qwen3.5/Qwen4 ids.

  make_tables.py selector      Glimmer drafter's rank-256 token-pair selector: pred[a] . succ[b]
  make_tables.py embnn         control: nearest neighbours in Glimmer's input embedding (cosine)
  make_tables.py cooc          control: co-occurrence within 64-token windows of 20M enwiki tokens
  make_tables.py ovbands       Glimmer (or q08) summed OV circuits per depth band, diagonal removed
  make_tables.py late          Glimmer late token-reading attention layers (from ov_select.py)

Each table is saved as tables/<name>.npz with src, dst (int32 Qwen ids) and w (float16, rows sum to <= 1),
and a readable sample in tables/<name>.sample.txt.
"""
import sys, os, json, time
import numpy as np
from common import *

K = 32
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
q, g, strs = shared_subset(12000)
n = len(q)
os.makedirs("tables", exist_ok=True)


def save(name, S, k=K, temp=None, exclude_diag=True, note=""):
    """S: (n, n) score matrix over the subset (rows: source, cols: target). Keeps top-k per row and turns
    them into probabilities with a softmax at temperature temp (default: row std)."""
    S = S.astype(np.float32).copy()
    if exclude_diag:
        np.fill_diagonal(S, -np.inf)
    ti, tv = topk_rows(S, k)
    finite = np.where(np.isfinite(S), S, np.nan)
    sd = np.nanstd(finite, 1, keepdims=True) if temp is None else temp
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    fin = np.isfinite(tv)
    z = np.where(fin, (tv - np.where(fin[:, :1], tv[:, :1], 0)) / (sd + 1e-9), -np.inf)
    p = np.exp(z); p /= np.maximum(p.sum(1, keepdims=True), 1e-30)
    src = np.repeat(q, k).astype(np.int32); dst = q[ti].ravel().astype(np.int32)
    keep = fin.ravel()
    np.savez_compressed(f"tables/{name}.npz", src=src[keep], dst=dst[keep], w=p.ravel()[keep].astype(np.float16))
    with open(f"tables/{name}.sample.txt", "w") as f:
        f.write(f"# {name}: {note}\n")
        for s in [" France", " Paris", " king", " river", " January", " (", " def", " the", " computer", " war",
                  " music", " German", " three", " born", " University", " film", " he", " ran", " water", " church"]:
            if s in strs:
                i = strs.index(s)
                f.write(repr(s) + " -> " + ", ".join(f"{strs[j]!r}:{w:.2f}" for j, w in zip(ti[i][:12], p[i][:12])) + "\n")
    log(name, "saved", os.path.getsize(f"tables/{name}.npz"), "bytes")


what = sys.argv[1]
if what == "selector":
    pred = tensor(DFLASH, "selector_predecessor.weight", rows=np.sort(g))[np.argsort(np.argsort(g))]
    succ = tensor(DFLASH, "selector_successor.weight", rows=np.sort(g))[np.argsort(np.argsort(g))]
    S = pred @ succ.T
    log("selector score stats", float(S.mean()), float(S.std()))
    save("glimmer_selector_bigram", S, temp=1.0, exclude_diag=False,
         note="Glimmer dflash drafter selector, score(a->b) = pred[a].succ[b], softmax at T=1 over top-32")
    save("glimmer_selector_bigram_k8", S, k=8, temp=1.0, exclude_diag=False, note="as above, top-8")
elif what == "embnn":
    E = tensor(GLIM, "token_embd.weight", rows=np.sort(g))[np.argsort(np.argsort(g))]
    E = E - E.mean(0); E /= np.linalg.norm(E, axis=1, keepdims=True)
    save("glimmer_embed_neighbours", E @ E.T, note="cosine neighbours in Glimmer's input embedding (control)")
elif what == "cooc":
    import scipy.sparse as sp
    ids = np.fromfile("cache/enwiki400m.u32", dtype=np.uint32, count=20_000_000).astype(np.int64)
    pos = np.full(248320, -1, np.int64); pos[q] = np.arange(n)
    j = pos[ids]; chunk = np.arange(len(ids)) // 64
    m = j >= 0
    X = sp.csr_matrix((np.ones(m.sum(), np.float32), (chunk[m], j[m])), shape=(chunk[-1] + 1, n))
    X.data[:] = 1; X.sum_duplicates(); X.data[:] = 1
    C = (X.T @ X).toarray().astype(np.float32)
    df = np.diag(C).copy(); N = X.shape[0]
    pmi = np.log((C * N + 1e-9) / (df[:, None] * df[None, :] + 1e-9))
    S = np.where(C >= 10, pmi, -np.inf)
    save("corpus_cooc_pmi", S, temp=1.0, note="PMI of co-occurrence in 64-token windows, 20M enwiki tokens, count>=10 (control)")
elif what == "ovbands":
    model = sys.argv[2] if len(sys.argv) > 2 else "glimmer"
    M = np.load(f"cache/ov_{model}_bands.npy").astype(np.float32)
    names = ["early", "middle", "late"]
    for b in range(M.shape[0]):
        S = M[b]; S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
        save(f"{model}_ov_{names[b]}", S, note=f"summed OV circuit of all attention heads in the {names[b]} third of layers, row z-scored, diagonal removed")
    S = M.sum(0); S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
    save(f"{model}_ov_all", S, note="summed OV circuit of all heads, row z-scored, diagonal removed")
elif what == "neurons":
    # neuron facts from Glimmer's token-reading early layers: trigger token a -> promoted token b,
    # score summed over neurons of (trigger z) * (promotion z), using only sharp neurons
    layers = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2,3").split(",")]
    S = np.zeros((n, n), np.float32)
    facts = []
    for L in layers:
        z = np.load(f"cache/mlp_glimmer_L{L}.npz")
        for side, ti, tz, pi, pz in (("pos", z["tp_i"], z["tp_z"], z["top_i"], z["top_z"]), ("neg", z["tn_i"], z["tn_z"], z["bot_i"], -z["bot_z"])):
            tz = tz.astype(np.float32); pz = pz.astype(np.float32)
            sharp = (tz[:, 0] > 8) & (pz[:, 0] > 6)
            for nn in np.where(sharp)[0]:
                trig = ti[nn][tz[nn] > 5]; prom = pi[nn][: min(4, pi.shape[1])]; pw = pz[nn][: len(prom)]
                for a_, az in zip(trig, tz[nn][tz[nn] > 5]):
                    S[a_, prom] += az * pw
                if len(facts) < 400:
                    facts.append((L, int(nn), side, [strs[j] for j in trig[:6]], [strs[j] for j in prom]))
        log("layer", L, "sharp neurons so far", len(facts))
    S[S == 0] = -np.inf
    save("glimmer_neuron_facts", S, temp=None, exclude_diag=True, note="Glimmer layers %s neuron facts: trigger -> promoted, sharp neurons only" % layers)
    json.dump(facts, open("tables/glimmer_neuron_facts.examples.json", "w"), ensure_ascii=False, indent=0)
elif what == "late":
    S = np.load("cache/ov_glimmer_late_sum.npy").astype(np.float32)
    S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
    save("glimmer_late_ov", S, note="summed OV circuits of the late token-reading layers (ov_select.py), row z-scored, diagonal removed")
    save("glimmer_late_ov_k8", S, k=8, note="as above, top-8")
log("done")
