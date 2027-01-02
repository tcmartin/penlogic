"""Fit copy-model mixing weights per (n-gram order bucket, copy match bucket) by EM on validation,
then apply them to another dump. Reports bits per token and bits per byte."""
import sys, json, numpy as np
DT = np.dtype([("png", "<f4"), ("pc", "<f4"), ("order", "<u2"), ("blen", "<u2"), ("has", "u1")])
OB = [0, 1, 2, 3, 4, 6, 8, 12, 16, 1000]
MB = [0, 1, 2, 3, 4, 6, 8, 12, 16, 1000]

def buckets(d):
    return np.digitize(d["order"], OB) * 16 + np.digitize(d["blen"], MB)

def fit(d, iters=30):
    b = buckets(d)
    lam = {}
    for k in np.unique(b):
        s = d[b == k]
        s = s[s["has"] == 1]
        if len(s) < 50:
            continue
        l = 0.3
        for _ in range(iters):
            a = l * s["pc"]; c = (1 - l) * s["png"]
            l = float(np.mean(a / np.maximum(a + c, 1e-30)))
        lam[int(k)] = l
    return lam

def score(d, lam, nbytes):
    b = buckets(d)
    l = np.array([lam.get(int(k), 0.0) for k in b]) * d["has"]
    p = (1 - l) * d["png"] + l * d["pc"]
    bits = -np.log2(np.maximum(p, 1e-30))
    ng = -np.log2(np.maximum(d["png"], 1e-30))
    return dict(tokens=len(d), ngram_bits_per_token=float(ng.mean()), mix_bits_per_token=float(bits.mean()),
                ngram_bpb=float(ng.sum() / nbytes), mix_bpb=float(bits.sum() / nbytes)), bits

if __name__ == "__main__":
    val = np.fromfile(sys.argv[1], dtype=DT)
    lam = fit(val)
    print("validation", json.dumps(score(val, lam, int(sys.argv[2]))[0]))
    if len(sys.argv) > 3:
        test = np.fromfile(sys.argv[3], dtype=DT)
        r, bits = score(test, lam, int(sys.argv[4]))
        print("test", json.dumps(r))
        np.save(sys.argv[5], bits)
    json.dump({str(k): v for k, v in lam.items()}, open("results/lambdas.json", "w"))
