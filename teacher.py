"""Run Qwen3.5-0.8B over TRAINING text (enwiki shards) and keep its top-K next-token probabilities.

  teacher.py <tokens.u32> <subset.u32> <out_dir> [max_windows] [batch]

GPU memory is kept small for running beside Glimmer: the decoder layers live in pinned CPU memory and
are copied to the GPU one at a time; the input embedding runs on the CPU; the output head is restricted
to a vocabulary subset (the most frequent tokens of the training text), renormalised over that subset.
Windows are consecutive, non-overlapping 1024-token pieces of the token stream. Output per window
chunk: top_idx.u16 (index into the subset) and top_p.f16, K per position; position j holds the
teacher's distribution for token j+1 given tokens 0..j of its window."""
import os, sys, time, json, glob
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np, torch, subprocess, threading
PEAK = [0]
STAGE = ['start']
def watch():                                    # this process's real GPU footprint (context included)
    while True:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        for line in r.splitlines():
            pid, mb = [x.strip() for x in line.split(",")]
            if int(pid) == os.getpid():
                PEAK[0] = max(PEAK[0], int(mb))
                if PEAK[0] > int(os.environ.get("MAXMB", "100000")):      # self-guard: never exceed the declared GPU need
                    print(json.dumps(dict(abort="gpu footprint over MAXMB", mb=PEAK[0], alloc=torch.cuda.memory_allocated() >> 20, max_alloc=torch.cuda.max_memory_allocated() >> 20, reserved=torch.cuda.memory_reserved() >> 20, stage=STAGE[0])), flush=True); os._exit(3)
        time.sleep(2)
threading.Thread(target=watch, daemon=True).start()
from transformers import AutoModelForCausalLM
torch.set_num_threads(2)
torch.backends.cudnn.enabled = False          # cuDNN would add its own library to the GPU context
P = "/srv/ai/models/Qwen3.5-0.8B"
W, K = 1024, 16
toks = np.fromfile(sys.argv[1], dtype=np.uint32)
subset = np.fromfile(sys.argv[2], dtype=np.uint32).astype(np.int64)
out = sys.argv[3]
nwin = len(toks) // W
if len(sys.argv) > 4 and int(sys.argv[4]) > 0:
    nwin = min(nwin, int(sys.argv[4]))
B = int(sys.argv[5]) if len(sys.argv) > 5 else 4
CH = int(os.environ.get('CH', 1024))                                  # windows per output chunk (1M tokens)
os.makedirs(out, exist_ok=True)

m = AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16).eval()
inner = m.model
emb = inner.embed_tokens.weight.data         # CPU; also the tied output head
import transformers.models.qwen3_5.modeling_qwen3_5 as Q
# Small-memory forward, numerically the same computation:
# (1) gated delta rule run in groups of 4 heads (heads are independent);
_gdr = Q.torch_chunk_gated_delta_rule
def gdr_grouped(query, key, value, g, beta, **kw):
    outs = []
    G = int(os.environ.get("GROUP", "2"))
    for h in range(0, query.shape[2], G):
        o, _ = _gdr(query[:, :, h:h + G], key[:, :, h:h + G], value[:, :, h:h + G], g=g[:, :, h:h + G], beta=beta[:, :, h:h + G], **kw)
        outs.append(o)
    return torch.cat(outs, 2), None
Q.torch_chunk_gated_delta_rule = gdr_grouped
# (1b) the depthwise causal convolution done in channel pieces, written back over its input (each output
#      channel depends only on the same input channel), activation in place;
def conv_chunked(hidden_states, weight, bias=None, activation=None, **kw):
    seq_len = hidden_states.shape[-1]
    assert hidden_states.dtype == weight.dtype
    for c in range(0, weight.shape[0], 512):
        w = weight[c:c + 512]
        o = torch.nn.functional.conv1d(hidden_states[:, c:c + 512].contiguous(), weight=w.unsqueeze(1),
                                       bias=None if bias is None else bias[c:c + 512], padding=w.shape[-1] - 1, groups=w.shape[0])[:, :, :seq_len]
        if activation is not None:
            o = torch.nn.functional.silu(o)
        hidden_states[:, c:c + 512] = o
    return hidden_states
Q.causal_conv1d_fn = conv_chunked
# (1c) full attention in blocks of 256 queries (the default path can build a 1024x1024 score matrix per head);
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
def attn_blocked(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
    T = query.shape[2]
    rep = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(rep, dim=1); value = value.repeat_interleave(rep, dim=1)
    outs = []
    for s in range(0, T, 256):
        e = min(T, s + 256)
        if attention_mask is None:
            m = torch.arange(e, device=query.device)[None, :] <= torch.arange(s, e, device=query.device)[:, None]
        else:
            m = attention_mask[:, :, s:e, :e]
        outs.append(torch.nn.functional.scaled_dot_product_attention(query[:, :, s:e], key[:, :, :e], value[:, :, :e], attn_mask=m, scale=scaling))
    return torch.cat(outs, 2).transpose(1, 2).contiguous(), None
ALL_ATTENTION_FUNCTIONS["sdpa"] = attn_blocked
# (2) MLP applied in 256-token pieces (it is position-wise);
_mlp = Q.Qwen3_5MLP.forward
def mlp_chunked(self, x):
    return torch.cat([_mlp(self, x[:, s:s + 128]) for s in range(0, x.shape[1], 128)], 1)
Q.Qwen3_5MLP.forward = mlp_chunked
# (3) every weight matrix lives in pinned CPU memory and is copied in just before its module runs;
#     small tensors (norms, decay parameters) stay on the GPU.
def stream(mod):
    ps = list(mod.parameters(recurse=False))
    for p in ps:
        p.data = p.data.pin_memory()
    cpu = [p.data for p in ps]
    def pre(m_, args):
        for p, c in zip(ps, cpu):
            p.data = c.to("cuda", non_blocking=True)
    def post(m_, args, output):
        for p, c in zip(ps, cpu):
            p.data = c
    mod.register_forward_pre_hook(pre)
    mod.register_forward_hook(post)
for layer in inner.layers:
    for mod in layer.modules():
        if isinstance(mod, torch.nn.Linear):
            stream(mod)
        else:
            for p in mod.parameters(recurse=False):
                p.data = p.data.cuda()
            for bname, b in mod.named_buffers(recurse=False):
                setattr(mod, bname, b.cuda())
inner.norm.cuda(); inner.rotary_emb.cuda()
# (5) hand cached blocks back after every layer: the allocator otherwise keeps about twice the live memory
for layer in inner.layers:
    layer.register_forward_hook(lambda m_, a_, o_: torch.cuda.empty_cache())
STAGE[0] = 'model on gpu'
# (4) the output head restricted to the subset, copied in vocabulary blocks; top-K and the normaliser
#     are merged across blocks.
VB = 2048
head = emb[torch.from_numpy(subset)].contiguous()
head_blocks = [head[v:v + VB].pin_memory() for v in range(0, head.shape[0], VB)]
def head_topk(h):
    best_v = best_i = lse = None
    for bi, hb in enumerate(head_blocks):
        wb = hb.to("cuda", non_blocking=True)
        vs, is_, ls = [], [], []
        for s in range(0, h.shape[0], 128):
            lg = (h[s:s + 128] @ wb.T).float()
            v, i = lg.topk(K, -1)
            vs.append(v); is_.append(i + bi * VB); ls.append(torch.logsumexp(lg, -1))
        v, i, l = torch.cat(vs), torch.cat(is_), torch.cat(ls)
        del wb
        if best_v is None:
            best_v, best_i, lse = v, i, l
        else:
            cv, ci = torch.cat([best_v, v], 1), torch.cat([best_i, i], 1)
            best_v, sel = cv.topk(K, -1)
            best_i = ci.gather(1, sel)
            lse = torch.logaddexp(lse, l)
    return best_i, (best_v - lse[:, None]).exp()

done = {int(os.path.basename(f).split(".")[0][1:]) for f in glob.glob(out + "/c*.done")}
t0, ntok, tstart = time.time(), 0, None
with torch.inference_mode():
    starts = range(0, nwin, CH)
    if os.environ.get("WINLIST"):              # explicit chunk starts (active selection / screening), in this order
        starts = [int(x) for x in open(os.environ["WINLIST"]).read().split() if int(x) < nwin]
    for c0 in starts:
        ci = c0 // CH
        if ci in done:
            continue
        c1 = min(nwin, c0 + CH)
        idx = np.zeros(((c1 - c0) * W, K), dtype=np.uint16)
        pr = np.zeros(((c1 - c0) * W, K), dtype=np.float16)
        for b0 in range(c0, c1, B):
            b1 = min(c1, b0 + B)
            x = torch.from_numpy(toks[b0 * W:b1 * W].astype(np.int64)).view(b1 - b0, W)
            STAGE[0] = 'forward'
            h = inner(inputs_embeds=emb[x].cuda(non_blocking=True), use_cache=False).last_hidden_state
            h = h.reshape(-1, h.shape[-1])
            STAGE[0] = 'head'
            i_, p_ = head_topk(h)
            ti, tp = [i_.to(torch.int32)], [p_.half()]
            r0 = (b0 - c0) * W
            idx[r0:r0 + h.shape[0]] = torch.cat(ti).cpu().numpy().astype(np.uint16)
            pr[r0:r0 + h.shape[0]] = torch.cat(tp).cpu().numpy()
            ntok += h.shape[0]
            if tstart is None:                       # throughput is measured after the first batch (warmup)
                torch.cuda.synchronize(); tstart, nwarm = time.time(), ntok
            if (b0 // B) % 50 == 0:
                el = time.time() - tstart
                print(json.dumps(dict(win=b1, tok=ntok, tok_s=round((ntok - nwarm) / max(el, 1e-9), 1),
                                      gpu_alloc_mb=round(torch.cuda.max_memory_allocated() / 2**20),
                                      gpu_reserved_mb=round(torch.cuda.memory_reserved() / 2**20), nvsmi_peak_mb=PEAK[0])), flush=True)
        idx.tofile(f"{out}/c{ci:04d}.idx.u16"); pr.tofile(f"{out}/c{ci:04d}.p.f16")
        open(f"{out}/c{ci:04d}.done", "w").write(json.dumps(dict(win0=c0, win1=c1)))
el = (time.time() - tstart) if tstart is not None else 0.0   # no chunk left to do: job already complete
print(json.dumps(dict(final=True, tokens=ntok, seconds=round(time.time() - t0), tok_s_after_warmup=round((ntok - nwarm) / el, 1) if el else 0, nvsmi_peak_mb=PEAK[0])), flush=True)
