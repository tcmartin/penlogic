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
GPU_GRAPHS = os.environ.get("GPU_GRAPHS", "0") == "1"   # tried: one B=2 graph needs an 80 MB pool, too big for our slice
GRAPH_KEYS = os.environ.get("GPU_GRAPH_KEYS", "land").split(",")     # graphs hold memory: only the commonest shape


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
        self._qs = {}
        self._graphs = {}

    @torch.no_grad()
    def fisher_batch(self, arrs):
        """arrs: list of same-shape uint8 (H, W, 3) arrays -> (B, dim) float Fisher vectors on device."""
        img = tfeats.to_tensor(np.stack(arrs), self.dev)
        return torch.cat([self.enc[b].encode_b(*DESC[b](img)) for b in self.blocks], 1)

    def quantize(self, v):
        """v: (B, dim). Each block is L2-normalised; scale by sqrt(block dim) so entries are O(1), then round."""
        L = 7 if self.bits == 4 else 127
        key = str(v.device)
        if key not in self._qs:
            self._qs[key] = torch.cat([torch.full((d,), np.sqrt(d) * self.qscale) for d in self.dims]).to(v.device)
        s = self._qs[key]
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

    def _graph(self, key, shape, B):
        """CUDA graph for one bucket shape: uint8 images (B, H, W, 3) -> packed codes (B, packed). Replaying a
        captured graph costs one launch instead of hundreds, which matters when the CPU is starved.
        All bucket graphs share one memory pool; each output is copied out before the next replay."""
        if key not in self._graphs:
            if not hasattr(self, "_pool"):
                self._pool = torch.cuda.graph_pool_handle()
            torch.cuda.empty_cache()
            inp = torch.zeros((B,) + shape + (3,), dtype=torch.uint8, device=self.dev)
            side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side), torch.no_grad():
                for _ in range(2):                                  # warm up (kernel selection, constants)
                    self._encode_t(inp)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.empty_cache()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool), torch.no_grad():
                out = self._encode_t(inp)
            self._graphs[key] = (g, inp, out)
        return self._graphs[key]

    def _encode_t(self, inp):
        img = inp.float().div_(255.0)
        v = torch.cat([self.enc[b].encode_b(*DESC[b](img)) for b in self.blocks], 1)
        return self.quantize(v)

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
                arrs = [decoded[i][1] for i in j]
                if GPU_GRAPHS and self.dev.type == "cuda" and key in GRAPH_KEYS:
                    g, inp, o = self._graph(key, arrs[0].shape[:2], batch)
                    a = np.zeros(tuple(inp.shape), np.uint8); a[:len(arrs)] = np.stack(arrs)
                    inp.copy_(torch.from_numpy(a))
                    g.replay()
                    out[j] = o[:len(arrs)].cpu().numpy()
                else:
                    out[j] = self.quantize(self.fisher_batch(arrs)).cpu().numpy()
        return out


_LUT = {}


def unpack(codes, bits, qscale, dims):
    """uint8 codes (n, packed) torch tensor -> float32 (n, dim) at the unit-norm-per-block scale. CPU or GPU.
    One table lookup per byte per block (an embedding gather), which is about twice as fast as bit arithmetic."""
    n = codes.shape[0]
    key = (bits, qscale, tuple(dims), codes.device)
    if key not in _LUT:
        v = torch.arange(256)
        base = torch.stack([(v & 15) - 8, (v >> 4) - 8], 1).float() if bits == 4 else (v - 128).float()[:, None]
        _LUT[key] = [(base / (np.sqrt(d) * qscale)).to(codes.device) for d in dims]
    per = 2 if bits == 4 else 1
    out, o = [], 0
    for d, lut in zip(dims, _LUT[key]):
        k = d // per
        out.append(torch.nn.functional.embedding(codes[:, o:o + k].int(), lut).view(n, d))
        o += k
    return torch.cat(out, 1) if len(out) > 1 else out[0]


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
