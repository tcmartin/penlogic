"""CPU version of teacher.py (same output format), for when the GPU has no room beside Glimmer.

  teacher_cpu.py <tokens.u32> <subset.u32> <out_dir> <first_window> <last_window> [windows_per_chunk]

Same model, same 1024-token windows, same subset head (renormalised over the subset), top-16."""
import os, sys, time, json
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np, torch
from transformers import AutoModelForCausalLM
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
P = "/srv/ai/models/Qwen3.5-0.8B"
W, K = 1024, 16
toks = np.fromfile(sys.argv[1], dtype=np.uint32)
subset = torch.from_numpy(np.fromfile(sys.argv[2], dtype=np.uint32).astype(np.int64))
out, w_first, w_last = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
CH = int(sys.argv[6]) if len(sys.argv) > 6 else 8
os.makedirs(out, exist_ok=True)
dt = torch.float32 if os.environ.get("FP32") else torch.bfloat16
m = AutoModelForCausalLM.from_pretrained(P, dtype=dt).eval()
inner = m.model
head = inner.embed_tokens.weight.data[subset].contiguous()
t0, ntok, tstart = time.time(), 0, None
with torch.inference_mode():
    for c0 in range(w_first, w_last, CH):
        c1 = min(w_last, c0 + CH)
        stem = f"{out}/w{c0:06d}"
        if os.path.exists(stem + ".done"):
            continue
        idx = np.zeros(((c1 - c0) * W, K), dtype=np.uint16)
        pr = np.zeros(((c1 - c0) * W, K), dtype=np.float16)
        for w in range(c0, c1):
            x = torch.from_numpy(toks[w * W:(w + 1) * W].astype(np.int64))[None]
            h = inner(input_ids=x, use_cache=False).last_hidden_state[0]
            lg = (h @ head.T).float()
            v, i = lg.topk(K, -1)
            p = (v - torch.logsumexp(lg, -1, keepdim=True)).exp()
            r0 = (w - c0) * W
            idx[r0:r0 + W] = i.numpy().astype(np.uint16); pr[r0:r0 + W] = p.half().numpy()
            ntok += W
            if tstart is None:
                tstart, nwarm = time.time(), ntok
            else:
                print(json.dumps(dict(win=w + 1, tok=ntok, tok_s=round((ntok - nwarm) / (time.time() - tstart), 1))), flush=True)
        idx.tofile(stem + ".idx.u16"); pr.tofile(stem + ".p.f16")
        open(stem + ".done", "w").write(json.dumps(dict(win0=c0, win1=c1)))
print(json.dumps(dict(final=True, tokens=ntok, seconds=round(time.time() - t0))), flush=True)
