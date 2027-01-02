"""Mix the byte n-gram with two match models. Match confidence and mixing weights are fitted on validation."""
import sys, json, numpy as np
DT = np.dtype([("p", "<f4"), ("order", "<u2"), ("topc", "<u2"), ("sh", "u1"), ("lh", "u1"), ("sl", "<u2"), ("ll", "<u2"), ("w", "u1")])
LB = [0, 1, 6, 8, 12, 16, 24, 32, 48, 64, 128, 100000]
OB = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]

def match_prob(hit, length, table=None):
    b = np.digitize(length, LB)
    if table is None:
        table = {}
        for k in np.unique(b):
            m = (b == k) & (hit < 2)
            table[int(k)] = (hit[m].sum() + 1) / (m.sum() + 2) if m.any() else 0.5
    q = np.array([table.get(int(k), 0.5) for k in b])
    p = np.where(hit == 1, q, (1 - q) / 255)
    p = np.where(hit == 2, 1 / 256, p)
    return p, table

def mix(d, fitted=None):
    ps, ts = match_prob(d["sh"], d["sl"], fitted and fitted["ts"])
    pl, tl = match_prob(d["lh"], d["ll"], fitted and fitted["tl"])
    P = np.stack([d["p"].astype(np.float64), ps, pl], 1)
    key = np.digitize(d["order"], OB) * 1000 + np.digitize(d["sl"], LB) * 20 + np.digitize(d["ll"], LB)
    if fitted is None:
        W = {}
        for k in np.unique(key):
            m = key == k
            w = np.array([0.8, 0.1, 0.1])
            if m.sum() >= 50:
                for _ in range(40):
                    r = P[m] * w
                    r /= r.sum(1, keepdims=True)
                    w = r.mean(0) + 1e-6
                    w /= w.sum()
            W[int(k)] = w
        fitted = dict(ts=ts, tl=tl, W=W)
    w = np.array([fitted["W"].get(int(k), [0.9, 0.05, 0.05]) for k in key])
    p = (P * w).sum(1)
    return -np.log2(p), -np.log2(np.maximum(P[:, 0], 1e-30)), fitted

if __name__ == "__main__":
    val = np.fromfile(sys.argv[1], dtype=DT)
    bits, ng, f = mix(val)
    print("validation", json.dumps(dict(bytes=len(val), ngram_bpb=float(ng.mean()), mix_bpb=float(bits.mean()))))
    if len(sys.argv) > 2:
        test = np.fromfile(sys.argv[2], dtype=DT)
        bits, ng, _ = mix(test, f)
        print("test", json.dumps(dict(bytes=len(test), ngram_bpb=float(ng.mean()), mix_bpb=float(bits.mean()))))
        np.save(sys.argv[3], bits)
