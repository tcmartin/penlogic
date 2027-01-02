"""Shared helpers: load Qwen3.5-0.8B (text part only), build validation windows."""
import glob, time, numpy as np, torch

ROOT = "/home/trevor/Projects/Research/nonneural-lm"
OUT = ROOT + "/mechanisms"
SNAP = glob.glob("/home/trevor/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*")[0]
FULL_LAYERS = [3, 7, 11, 15, 19, 23]
N_WIN, CTX, EXTRA = 64, 1024, 256   # windows of CTX+EXTRA tokens; baseline uses the last CTX


def val_tokens():
    return np.fromfile(ROOT + "/tok/validation.u32", dtype=np.uint32)


def windows(n_win=N_WIN, length=CTX + EXTRA):
    """n_win evenly spaced, non-overlapping windows of `length` tokens (validation split only)."""
    v = val_tokens()
    stride = (len(v) - length) // (n_win - 1)
    assert stride >= length
    return np.stack([v[i * stride:i * stride + length] for i in range(n_win)]).astype(np.int64)


def base_windows():
    return windows()[:, EXTRA:]   # 64 x 1024


def load_model(attn="sdpa"):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation=attn)
    return m.cuda().eval()


def layers(model):
    return model.model.layers


@torch.no_grad()
def target_logprobs(model, ids, bs=8, want_argmax=True, want_entropy=False, chunk=2048):
    """ids: (N, T) int64. Returns logp of next token (N, T-1) float32, argmax (N, T-1), optional entropy.
    Logits are computed in slices of `chunk` positions to keep memory low."""
    lps, ams, ents = [], [], []
    W = model.lm_head.weight
    for i in range(0, len(ids), bs):
        x = torch.as_tensor(ids[i:i + bs], device="cuda")
        h = model.model(input_ids=x).last_hidden_state[:, :-1]
        B, T, D = h.shape
        hf = h.reshape(-1, D); tgt = x[:, 1:].reshape(-1)
        lp_l, am_l, en_l = [], [], []
        for j in range(0, hf.shape[0], chunk):
            lg = (hf[j:j + chunk] @ W.T).float()
            ls = torch.log_softmax(lg, -1)
            lp_l.append(ls.gather(-1, tgt[j:j + chunk, None])[:, 0])
            if want_argmax: am_l.append(lg.argmax(-1))
            if want_entropy: en_l.append(-(ls.exp() * ls).sum(-1))
            del lg, ls
        lps.append(torch.cat(lp_l).view(B, T).cpu())
        if want_argmax: ams.append(torch.cat(am_l).view(B, T).cpu())
        if want_entropy: ents.append(torch.cat(en_l).view(B, T).cpu())
    out = [torch.cat(lps).numpy(), torch.cat(ams).numpy() if want_argmax else None]
    if want_entropy: out.append(torch.cat(ents).numpy())
    return tuple(out)


def repeat_masks(ids):
    """For each target position p (predicting ids[p] from ids[:p]), flags:
    big: the bigram (ids[p-2], ids[p-1]) occurred earlier, ending before p-1.
    tri: the trigram (ids[p-3..p-1]) occurred earlier.
    uni: ids[p-1] occurred earlier.
    copy_ok: the token that followed the most recent earlier occurrence of the bigram equals ids[p].
    Arrays are shaped like target_logprobs output, (N, T-1), index j <-> target position p=j+1."""
    N, T = ids.shape
    uni = np.zeros((N, T - 1), bool); big = np.zeros_like(uni); tri = np.zeros_like(uni); copy_ok = np.zeros_like(uni)
    for n in range(N):
        s = ids[n].tolist()
        seen1, seen2, seen3 = {}, {}, {}
        for p in range(1, T):
            k1 = s[p - 1]
            if k1 in seen1: uni[n, p - 1] = True
            if p >= 2:
                k2 = (s[p - 2], s[p - 1])
                if k2 in seen2:
                    big[n, p - 1] = True
                    copy_ok[n, p - 1] = (seen2[k2] == s[p])
            if p >= 3:
                k3 = (s[p - 3], s[p - 2], s[p - 1])
                if k3 in seen3: tri[n, p - 1] = True
            # register contexts ending at p-1 with their continuation s[p]
            seen1[k1] = s[p]
            if p >= 2: seen2[(s[p - 2], s[p - 1])] = s[p]
            if p >= 3: seen3[(s[p - 3], s[p - 2], s[p - 1])] = s[p]
    return dict(uni=uni, big=big, tri=tri, copy_ok=copy_ok)


class Timer:
    def __init__(self, name): self.name = name
    def __enter__(self): self.t = time.time(); return self
    def __exit__(self, *a): print(f"[{self.name}] {time.time() - self.t:.1f}s", flush=True)
