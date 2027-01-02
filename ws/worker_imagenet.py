"""ImageNet-1k classifier worker: nonneural-visual/imagenet at tag imagenet-freeze-1 (pinned in ws/ext/imagenet by
ws/pin_ext.sh): dense SIFT + colour -> Fisher vectors -> one linear softmax (+ pair specialists). No neural network.
classify(path) -> top-5 classes with softmax probabilities and the top-1 margin."""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import partdirs as _parts  # noqa: E402  (ws/partdirs.py: live part folders in the unified tree)
ROOT = os.path.join(_parts.path("visual"), "imagenet")   # parts/visual/imagenet (live nonneural-visual)
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import pipeline  # noqa: E402

torch.set_num_threads(1)
MODEL = os.path.join(ROOT, "model")
NAMES = json.load(open(os.path.join(HERE, "imagenet_names.json")))
P = pipeline.Pipeline(MODEL, "cpu")
pipeline._P = P
clf = np.load(f"{MODEL}/classifier.npz")
W = torch.from_numpy(clf["W"].astype(np.float32))
B = torch.from_numpy(clf["b"])
SP = None
if os.path.exists(f"{MODEL}/specialists.npz"):
    sp = np.load(f"{MODEL}/specialists.npz")
    SP = ({(int(a), int(c)): k for k, (a, c) in enumerate(sp["pairs"])}, torch.from_numpy(sp["W"].astype(np.float32)),
          torch.from_numpy(sp["b"]), float(sp["threshold"]))


def classify(path=None, b64=None):
    import base64
    raw = base64.b64decode(b64) if b64 else open(path, "rb").read()
    code = pipeline.worker_encode_cpu(raw)
    x = pipeline.unpack(torch.from_numpy(np.stack([code])), P.bits, P.qscale, P.dims)
    sc = (x @ W + B)[0]
    pr = torch.softmax(sc, 0)
    tv, ti = sc.topk(5)
    top = [int(i) for i in ti]
    if SP is not None:
        a, c = top[0], top[1]
        key = (min(a, c), max(a, c))
        if key in SP[0] and float(tv[0] - tv[1]) < SP[3]:
            k = SP[0][key]
            first = key[0] if float(x[0] @ SP[1][:, k] + SP[2][k]) > 0 else key[1]
            if first != a:
                top[0], top[1] = c, a
    return {"top": [[i, NAMES[i], round(float(pr[i]), 4)] for i in top], "margin": round(float(tv[0] - tv[1]), 4),
            "scores": [round(float(v), 3) for v in sc.tolist()]}


def main():
    commit = _parts.version("visual")
    print(json.dumps({"ready": True, "commit": commit}), flush=True)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            req.pop("method")
            out = classify(req.get("path"), req.get("b64"))
        except (Exception, MemoryError) as e:
            out = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
