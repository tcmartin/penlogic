"""Bits per byte and top-1 accuracy of Qwen3.5-0.8B on a token file (2048-token windows, stride 1024)."""
import sys, glob, json, math, time, numpy as np, torch
from transformers import AutoModelForCausalLM
toks = np.fromfile(sys.argv[1], dtype=np.uint32).astype(np.int64)
nbytes = int(sys.argv[2])
P = glob.glob("/home/trevor/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*")[0]
model = AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16, device_map="cuda").eval()
W, S = 2048, 1024
nll, hits, n, t0 = 0.0, 0, 0, time.time()
scored = np.zeros(len(toks), dtype=np.float32)
with torch.inference_mode():
    start = 0
    while True:
        end = min(start + W, len(toks))
        x = torch.tensor(toks[start:end], device="cuda")[None]
        logits = model(x).logits[0].float()
        lp = torch.log_softmax(logits[:-1], -1)
        tgt = x[0, 1:]
        first = 0 if start == 0 else W - S - 1          # score only tokens not scored before
        sel = torch.arange(first, len(tgt), device="cuda")
        l = -lp[sel, tgt[sel]]
        nll += l.sum().item()
        hits += (lp[sel].argmax(-1) == tgt[sel]).sum().item()
        scored[start + 1 + first:start + 1 + len(tgt)] = l.cpu().numpy() / math.log(2)
        n += len(sel)
        if end == len(toks):
            break
        start += S
bits = nll / math.log(2)
res = dict(tokens=n, bits_per_token=bits / n, ppl=math.exp(nll / n), bpb=bits / nbytes, top1=hits / n, seconds=time.time() - t0)
print(json.dumps(res))
np.save(sys.argv[3], scored)
