"""Shared helpers for reading LTX-2.5 weights one tensor at a time (memory-mapped, read-only)."""
import json, struct, numpy as np, torch
from safetensors import safe_open
torch.set_num_threads(2)

M = "/home/trevor/Projects/distributed-video-pipeline/vendor/ComfyUI/models"
TX = f"{M}/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
VVAE = f"{M}/vae/ltx-2.5-video-vae-conv-bf16.safetensors"
AVAE = f"{M}/vae/ltx-2.5-audio-vae-bf16.safetensors"
UPS = f"{M}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
TE = f"{M}/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
D = "/srv/ai/projects/nonneural-visual/ltx25"
P = "model.diffusion_model."

def header(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h

_H = {}
def hadamard(n=256):
    """Normalised regular Hadamard (kron of the 4x4 one), as comfy_kitchen builds it. Symmetric and orthogonal."""
    if n not in _H:
        h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
        h, s = h4, 4
        while s < n:
            h = torch.kron(h, h4); s *= 4
        _H[n] = h / float(np.sqrt(n))
    return _H[n]

class Reader:
    def __init__(self, path):
        self.path = path; self.f = safe_open(path, "pt"); self.keys = set(self.f.keys())
    def raw(self, k):
        return self.f.get_tensor(k)
    def t(self, k, unrotate=True):
        """Float32 torch tensor. int8 ConvRot weights are dequantised with their row scales and, if unrotate,
        rotated back to the original input basis (W = (q * s) reshaped (out, in/256, 256) @ H^T)."""
        t = self.f.get_tensor(k)
        if t.dtype == torch.int8:
            base = k[:-len("weight")]
            s = self.f.get_tensor(base + "weight_scale").float()
            w = t.float() * s
            if unrotate:
                q = json.loads(bytes(self.f.get_tensor(base + "comfy_quant").numpy()).decode())
                if q.get("convrot"):
                    g = q.get("convrot_groupsize", 256); o, i = w.shape
                    w = (w.reshape(o, i // g, g) @ hadamard(g).T).reshape(o, i)
            return w
        return t.float()
    def get(self, k, unrotate=True):
        return self.t(k, unrotate).numpy()
