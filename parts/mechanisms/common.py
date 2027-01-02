"""Shared helpers: model paths, vocabularies, a shared token subset, and per-tensor dequantization.

Everything here reads weights only. Nothing runs a model.
"""
import glob, json, os
import numpy as np
import gguf

HERE = os.path.dirname(os.path.abspath(__file__))
LM = os.path.dirname(HERE)
QWEN4 = "/srv/ai/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
QWEN4_2 = "/srv/ai/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
GLIM = "/srv/ai/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
DFLASH = "/srv/ai/models/muse-glimmer-1.5-30b/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
Q08 = "/home/trevor/Projects/Research/no-neural-bbh/gguf/qwen3.5-0.8b-bf16.gguf"
QTOK = glob.glob("/home/trevor/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/tokenizer.json")[0]

_readers = {}
_index = {}


def reader(path):
    if path not in _readers:
        r = gguf.GGUFReader(path)
        _readers[path] = (r, {t.name: t for t in r.tensors})
    return _readers[path]


def _tindex(path):
    """Tensor offsets, cached on disk, so a run does not have to parse the whole GGUF header again."""
    if path in _index:
        return _index[path]
    p = os.path.join(HERE, "cache", "index_" + os.path.basename(path) + ".json")
    if os.path.exists(p):
        idx = json.load(open(p))
    else:
        r, t = reader(path)
        idx = {n: [int(x.data_offset), int(x.tensor_type), [int(v) for v in x.data.shape], str(x.data.dtype)] for n, x in t.items()}
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(idx, open(p, "w"))
    _index[path] = idx
    return idx


def raw_tensor(path, name):
    off, ty, shape, dt = _tindex(path)[name]
    return np.memmap(path, dtype=dt, mode="r", offset=off, shape=tuple(shape)), gguf.GGMLQuantizationType(ty)


def tensor(path, name, rows=None):
    """Dequantize one tensor (or a subset of its outer rows) to float32.

    Returned shape follows numpy order: for a GGUF matrix [in, out] it is (out, in),
    so W @ x maps an input vector to the output space.
    """
    data, ttype = raw_tensor(path, name)
    if rows is not None:
        data = data[rows]
    if ttype == gguf.GGMLQuantizationType.F32:
        return np.asarray(data, dtype=np.float32)
    if ttype == gguf.GGMLQuantizationType.BF16:
        a = np.asarray(data).view(np.uint16).astype(np.uint32) << 16
        return a.view(np.float32)
    if ttype == gguf.GGMLQuantizationType.F16:
        return np.asarray(data, dtype=np.float32)
    import fastdeq
    raw = np.ascontiguousarray(data)
    blk, tsz = gguf.GGML_QUANT_SIZES[ttype]
    shape = raw.shape[:-1] + (raw.shape[-1] // tsz * blk,)
    return fastdeq.to_float(raw, ttype, shape)


def has(path, name):
    return name in _tindex(path)


def field(path, key):
    r, _ = reader(path)
    return r.fields[key].contents()


def vocab(path):
    return field(path, "tokenizer.ggml.tokens")


def train_freq():
    p = os.path.join(HERE, "cache", "qwen_train_freq.npy")
    if os.path.exists(p):
        return np.load(p)
    ids = np.fromfile(os.path.join(LM, "tok", "train.u32"), dtype=np.uint32)
    f = np.bincount(ids, minlength=248320)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.save(p, f)
    return f


def qwen_vocab():
    v = json.load(open(QTOK))["model"]["vocab"]
    out = [""] * 248320
    for s, i in v.items():
        out[i] = s
    for a in json.load(open(QTOK)).get("added_tokens", []):
        out[a["id"]] = a["content"]
    return out


# GPT-2 byte-level alphabet, used by both tokenizers
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


_U2B = {v: k for k, v in _bytes_to_unicode().items()}


def decode(s):
    try:
        return bytes(_U2B[c] for c in s).decode("utf8", "replace")
    except KeyError:
        return s


def shared_subset(n=12000):
    """Top-n Qwen3.5 tokens by WikiText-103 train frequency that are also single tokens in Glimmer.

    Returns (qwen_ids, glimmer_ids, strings). Qwen4 uses the same vocabulary as Qwen3.5 (checked in check_vocab.py).
    """
    p = os.path.join(HERE, "cache", f"shared_{n}.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        return z["q"], z["g"], list(z["s"])
    f = train_freq()
    qv = qwen_vocab()
    gv = vocab(GLIM)
    gidx = {s: i for i, s in enumerate(gv)}
    q, g, s = [], [], []
    for i in np.argsort(-f):
        if f[i] == 0:
            break
        tok = qv[i]
        if tok in gidx and not tok.startswith("<"):
            q.append(i); g.append(gidx[tok]); s.append(decode(tok))
            if len(q) == n:
                break
    q, g = np.array(q), np.array(g)
    np.savez(p, q=q, g=g, s=np.array(s, dtype=object))
    return q, g, s


def rms(x, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def topk_rows(M, k):
    idx = np.argpartition(-M, k, axis=1)[:, :k]
    v = np.take_along_axis(M, idx, 1)
    o = np.argsort(-v, 1)
    return np.take_along_axis(idx, o, 1), np.take_along_axis(v, o, 1)
