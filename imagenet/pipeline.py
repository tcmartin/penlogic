"""The frozen image -> Fisher vector -> code pipeline, shared by fitting, extraction, training and scoring.

CPU worker processes decode JPEGs (feats.decode_fixed). The main process computes descriptors and Fisher
vectors in torch (tfeats.py, fv.py) on the GPU when one is given, else on the CPU. No neural network.

MODEL_DIR/config.json       {"blocks", "bits", "qscale", ...}
MODEL_DIR/enc_<block>.npz   PCA + GMM tables for each descriptor block
MODEL_DIR/classifier.npz    W (dim x 1000, float16), b (1000) (written by train_clf.py)"""
import json, numpy as np, torch
import feats, fv, tfeats

DESC = {"sift": tfeats.sift, "color": tfeats.color}


import os
# Our allocations on the shared GPU stay under this (plus about 300 MB of CUDA context). gpu_run.sh only starts
# a job when NEED + 1024 MB is free; beside Glimmer that leaves about 360 MB, so allocations get ~50 MB.
GPU_CAP_MB = int(os.environ.get("GPU_CAP_MB", "50"))
GPU_BATCH = int(os.environ.get("GPU_BATCH", "2"))


def limit_gpu(dev):
    if torch.device(dev).type == "cuda":
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(GPU_CAP_MB * 2**20 / tot)


class Pipeline:
    def __init__(self, model_dir, device="cpu"):
        cfg = json.load(open(f"{model_dir}/config.json"))
        self.cfg, self.dev = cfg, torch.device(device)
        limit_gpu(device)
        self.blocks = cfg["blocks"]
        self.enc = {b: fv.FV.load(f"{model_dir}/enc_{b}.npz").to(self.dev) for b in self.blocks}
        self.dims = [self.enc[b].dim for b in self.blocks]
        self.dim = sum(self.dims)
        self.bits, self.qscale = cfg["bits"], cfg["qscale"]
        self.packed_dim = self.dim // 2 if self.bits == 4 else self.dim
        assert self.dim % 2 == 0

    @torch.no_grad()
    def fisher_batch(self, arrs):
        """arrs: list of same-shape uint8 (H, W, 3) arrays -> (B, dim) float Fisher vectors on device."""
        img = tfeats.to_tensor(np.stack(arrs), self.dev)
        return torch.cat([self.enc[b].encode_b(*DESC[b](img)) for b in self.blocks], 1)

    def quantize(self, v):
        """v: (B, dim). Each block is L2-normalised; scale by sqrt(block dim) so entries are O(1), then round."""
        L = 7 if self.bits == 4 else 127
        s = torch.cat([torch.full((d,), np.sqrt(d) * self.qscale) for d in self.dims]).to(v.device)
        q = torch.clamp(torch.round(v * s), -L, L)
        if self.bits == 8:
            return (q + 128).to(torch.uint8)
        u = (q + 8).to(torch.uint8)
        return u[:, 0::2] | (u[:, 1::2] << 4)

    @torch.no_grad()
    def encode_cpu(self, d):
        """CPU path for one decoded image (bucket, uint8 array): numpy/OpenCV descriptors (feats.py, same
        definitions as tfeats.py) and torch Fisher vectors on one thread. Returns the packed code."""
        if d is None:
            return self.quantize(torch.zeros(1, self.dim)).numpy()[0]
        img = d[1].astype(np.float32) / 255.0
        f = {"sift": feats.sift, "color": feats.color}
        v = torch.cat([self.enc[b].encode_t(*map(torch.from_numpy, f[b](img))) for b in self.blocks])
        return self.quantize(v[None]).numpy()[0]

    def encode_list(self, decoded, batch=None):
        """decoded: list of (bucket, uint8 array) or None. Returns packed codes (n, packed_dim) uint8 numpy,
        in the same order. Images are grouped by bucket shape; None gives an all-zero Fisher vector."""
        batch = batch or GPU_BATCH
        out = np.zeros((len(decoded), self.packed_dim), np.uint8)
        zero = self.quantize(torch.zeros(1, self.dim)).numpy()[0]
        groups = {}
        for i, d in enumerate(decoded):
            if d is None:
                out[i] = zero
            else:
                groups.setdefault(d[0], []).append(i)
        for key, idx in groups.items():
            for s in range(0, len(idx), batch):
                j = idx[s:s + batch]
                out[j] = self.quantize(self.fisher_batch([decoded[i][1] for i in j])).cpu().numpy()
        return out


def unpack(codes, bits, qscale, dims):
    """uint8 codes (n, packed) torch tensor -> float32 (n, dim) at the unit-norm-per-block scale. CPU or GPU.
    Written to keep temporaries small (the GPU slice is tiny)."""
    c = codes
    n = c.shape[0]
    if bits == 4:
        x = torch.empty(n, c.shape[1], 2, dtype=torch.float32, device=c.device)
        x[:, :, 0] = (c & 15).to(torch.float32)
        x[:, :, 1] = (c >> 4).to(torch.float32)
        x = x.view(n, -1).sub_(8)
    else:
        x = c.to(torch.float32).sub_(128)
    s = torch.cat([torch.full((d,), 1.0 / (np.sqrt(d) * qscale)) for d in dims]).to(x.device)
    return x.mul_(s)


_P = None
def worker_init(model_dir=None):
    global _P
    torch.set_num_threads(1)
    if model_dir:
        _P = Pipeline(model_dir, "cpu")


def worker_encode_cpu(b):
    return _P.encode_cpu(worker_decode(b))


FLIP = os.environ.get("EXTRACT_FLIP") == "1"     # mirror images left-right (test-time flip experiment)


def worker_decode(b):
    try:
        k, a = feats.decode_fixed(b)
        return (k, np.ascontiguousarray(a[:, ::-1])) if FLIP else (k, a)
    except Exception as e:                       # undecodable image: all-zero Fisher vector
        print("decode error", repr(e), flush=True)
        return None
