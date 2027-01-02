"""Mix word n-gram, class n-gram and copy probabilities with per-bucket weights fitted by EM on validation."""
import sys, json, numpy as np
DT = np.dtype([("png", "<f4"), ("pc", "<f4"), ("order", "<u2"), ("blen", "<u2"), ("has", "u1"), ("pcls", "<f4"), ("corder", "<u2")])
B = [0, 1, 2, 3, 4, 6, 8, 12, 16, 1000]

def bucket(d):
    return np.digitize(d["order"], B) * 100 + np.digitize(d["blen"], B) * 10 + np.digitize(d["corder"], [0, 2, 4, 6])

def comps(d):
    return np.stack([d["png"], d["pcls"], d["pc"]], 1).astype(np.float64)

def fit(d, iters=40):
    b, P = bucket(d), comps(d)
    W = {}
    glob = np.array([0.8, 0.1, 0.1])
    for k in np.unique(b):
        m = b == k
        Pk = P[m]
        w = glob.copy() if Pk[:, 2].any() else np.array([0.9, 0.1, 0.0])
        if m.sum() < 30:
            W[int(k)] = w / w.sum(); continue
        for _ in range(iters):
            r = Pk * w
            r /= np.maximum(r.sum(1, keepdims=True), 1e-300)
            w = r.mean(0) + 1e-6
            w /= w.sum()
        W[int(k)] = w
    return W

def score(d, W, nbytes):
    b, P = bucket(d), comps(d)
    w = np.array([W.get(int(k), [0.85, 0.1, 0.05]) for k in b])
    p = (P * w).sum(1)
    bits = -np.log2(np.maximum(p, 1e-30))
    ng = -np.log2(np.maximum(P[:, 0], 1e-30))
    return dict(tokens=len(d), ngram_bpt=float(ng.mean()), mix_bpt=float(bits.mean()), ngram_bpb=float(ng.sum() / nbytes), mix_bpb=float(bits.sum() / nbytes)), bits

if __name__ == "__main__":
    val = np.fromfile(sys.argv[1], dtype=DT)
    W = fit(val)
    print("validation", json.dumps(score(val, W, int(sys.argv[2]))[0]))
    if len(sys.argv) > 3:
        test = np.fromfile(sys.argv[3], dtype=DT)
        r, bits = score(test, W, int(sys.argv[4]))
        print("test", json.dumps(r))
        np.save(sys.argv[5], bits)
