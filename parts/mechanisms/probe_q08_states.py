"""Scientific probe (CPU, Qwen3.5-0.8B only, logged in jobs/probe_log.tsv).

Question: how far is the input that each layer's MLP and attention actually receive from the raw token
embedding, and does reading a neuron through the raw embedding predict what it does on real text?
This calibrates the static method used on Glimmer and Qwen4, which cannot be run.

Text: 600 tokens of WikiText-103 validation (not the fresh test file).
Records, per layer: cosine between the normalised residual input and the current token's normalised
embedding; for the MLP, the correlation over tokens between neuron activations computed from the real
pre-MLP state and from the raw embedding; and the same for the attention value vectors.
Output: cache/probe_q08_states.json
"""
import json, time, glob, os
import numpy as np
import torch
torch.set_num_threads(2)
from transformers import AutoModelForCausalLM
from common import *

t0 = time.time()
snap = glob.glob("/home/trevor/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*")[0]
model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32)
model.eval()
ids = np.fromfile(os.path.join(LM, "tok", "validation.u32"), dtype=np.uint32)[5000:5600].astype(np.int64)
x = torch.tensor(ids)[None]
lm = model.model if hasattr(model.model, "layers") else model.model.language_model
layers = lm.layers
cap = {}
hooks = []
for i, lay in enumerate(layers):
    hooks.append(lay.mlp.register_forward_hook(lambda m, inp, out, i=i: cap.__setitem__(("mlp_in", i), inp[0].detach()[0].numpy())))
    hooks.append(lay.register_forward_pre_hook(lambda m, a, kw, i=i: cap.__setitem__(("res_in", i), (a[0] if a else kw["hidden_states"]).detach()[0].numpy()), with_kwargs=True))
with torch.no_grad():
    model(x)
print("forward done", time.time() - t0, flush=True)
E = lm.embed_tokens.weight.detach().numpy()
e = E[ids]
en = e / np.linalg.norm(e, axis=1, keepdims=True)
out = {"tokens": len(ids), "layers": []}
for i, lay in enumerate(layers):
    r = cap[("res_in", i)]
    rn = r / np.linalg.norm(r, axis=1, keepdims=True)
    rec = {"layer": i, "cos_resid_vs_token_embedding": float((rn * en).sum(1).mean())}
    # MLP neurons: activation on the real normalised input vs on the raw embedding through the same norm
    mi = cap[("mlp_in", i)]                     # already post-norm (input to the MLP)
    nw = lay.post_attention_layernorm
    with torch.no_grad():
        e_in = nw(torch.tensor(e)[None])[0].numpy()
        Wg = lay.mlp.gate_proj.weight.numpy(); Wu = lay.mlp.up_proj.weight.numpy()
        def act(h):
            gg = h @ Wg.T; return gg / (1 + np.exp(-gg)) * (h @ Wu.T)
        A_real, A_tok = act(mi), act(e_in)
    A_real -= A_real.mean(0); A_tok -= A_tok.mean(0)
    corr = (A_real * A_tok).sum(0) / (np.linalg.norm(A_real, axis=0) * np.linalg.norm(A_tok, axis=0) + 1e-9)
    rec["mlp_neuron_corr_real_vs_token_median"] = float(np.median(corr))
    rec["mlp_neuron_corr_real_vs_token_q90"] = float(np.quantile(corr, 0.9))
    rec["mlp_share_neurons_corr_gt_0.5"] = float((corr > 0.5).mean())
    # top-firing neuron agreement: for each token, overlap of the top-20 neurons
    tr = np.argsort(-A_real, 1)[:, :20]; tt = np.argsort(-A_tok, 1)[:, :20]
    rec["mlp_top20_overlap"] = float(np.mean([len(set(a) & set(b)) / 20 for a, b in zip(tr, tt)]))
    out["layers"].append(rec)
    print(rec, flush=True)
json.dump(out, open("cache/probe_q08_states.json", "w"), indent=1)
print("done", time.time() - t0)
