"""Logged probe (CPU, Qwen3.5-0.8B). Question: where in depth does the 0.8B hold a task vector for few-shot
word relations (Hendel et al. 2023), and which full-attention heads at the final position read the
demonstrations' outputs (candidate function-vector heads, Todd et al. 2023)? Also: is there a task vector
for a made-up label mapping (task learning), or only for relations it already knows (task recognition)?

Not a benchmark: the prompts are 12 per task, built from icl/wordsets.py; the point is the layer curve.

For each task: demonstrations "x -> y" (5 shots) with a dummy query, hidden state at the final "->" after
layer L = the task vector; patch it into the zero-shot prompt "x_q ->" at the same layer and position; check
whether the first token of y_q is the top prediction.
Output: results/probe_q08_taskvec.json
"""
import glob, json, os, random, sys, time
import torch
torch.set_num_threads(2)
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import wordsets as WS

t0 = time.time()
snap = glob.glob("/home/trevor/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*")[0]
tok = AutoTokenizer.from_pretrained(snap)
model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32, attn_implementation="eager")
model.eval()
lm = model.model if hasattr(model.model, "layers") else model.model.language_model
layers = lm.layers
NL = len(layers)
rng = random.Random(0)


def single(w):
    return len(tok(" " + w, add_special_tokens=False)["input_ids"]) == 1


ant = {a: v[0] for a, v in WS.antonyms().items()}
labels = {}
for c, l in (("animal", "A"), ("fruit", "B"), ("color", "C")):
    for w in WS.CATEGORIES[c]:
        labels[w] = l
TASKS = {"antonym": ant, "past": WS.PAST, "capital": WS.CAPITAL, "made_up_labels": labels}
SEP = " ->"
PATCH_LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 23]


def prompt(demos, q):
    return "".join(f"{x}{SEP} {y}\n" for x, y in demos) + f"{q}{SEP}"


cap = {}


def run(text, patch=None):
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    hooks = []
    for i, lay in enumerate(layers):
        def fh(m, a, out, i=i):
            h = out[0] if isinstance(out, tuple) else out
            cap[i] = h[0, -1].detach().clone()
            if patch is not None and patch[0] == i:
                h = h.clone(); h[0, -1] = patch[1]
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        hooks.append(lay.register_forward_hook(fh))
    with torch.no_grad():
        o = model(ids, output_attentions=patch is None)
    for h in hooks:
        h.remove()
    return ids[0], o


out = {"tasks": {}, "heads": {}}
for name, pairs in TASKS.items():
    P = [(a, b) for a, b in pairs.items() if single(a) and single(b) and a != b]
    rng.shuffle(P)
    if len(P) < 20:
        continue
    queries = P[:6]
    curve = [0] * NL
    icl = zero = 0
    head_mass = {}
    for qi, (xq, yq) in enumerate(queries):
        demos = [p for p in P[12:] if p[0] != xq]
        demos = rng.sample(demos, 5)
        target = tok(" " + yq, add_special_tokens=False)["input_ids"][0]
        ids, o = run(prompt(demos, xq))
        icl += int(o.logits[0, -1].argmax()) == target
        # attention from the final position onto the demonstration outputs (y tokens) vs inputs
        toks = [tok.decode([t]) for t in ids]
        ypos = [i for i in range(1, len(ids)) if toks[i - 1].strip() == SEP.strip() and i < len(ids) - 1]
        xpos = [i for i in range(len(ids) - 1) if i + 1 < len(ids) and toks[i + 1].strip() == SEP.strip()]
        atts = list(o.attentions or [])
        names = list(range(NL)) if len(atts) == NL else [3, 7, 11, 15, 19, 23][:len(atts)]
        for li, A in zip(names, atts):
            if A is None:
                continue
            a = A[0, :, -1]  # (heads, keys)
            for h in range(a.shape[0]):
                k = f"L{li}H{h}"
                m = head_mass.setdefault(k, [0.0, 0.0])
                m[0] += float(a[h, ypos].sum()); m[1] += float(a[h, xpos].sum())
        _, oz = run(f"{xq}{SEP}")
        zero += int(oz.logits[0, -1].argmax()) == target
        # task vector from a dummy query
        dummy = rng.choice([p for p in P[12:] if p not in demos])[0]
        run(prompt(demos, dummy))
        tv = {i: cap[i].clone() for i in range(NL)}
        for L in PATCH_LAYERS:
            _, op = run(f"{xq}{SEP}", patch=(L, tv[L]))
            curve[L] += int(op.logits[0, -1].argmax()) == target
        print(f"[{time.time() - t0:.0f}s] {name} {qi} icl {icl} zero {zero} curve {curve}", flush=True)
    n = len(queries)
    out["tasks"][name] = {"n": n, "icl": icl / n, "zero_shot": zero / n, "patched_by_layer": {L: curve[L] / n for L in PATCH_LAYERS}}
    out["heads"][name] = sorted(((k, round(v[0] / n, 3), round(v[1] / n, 3)) for k, v in head_mass.items()), key=lambda t: -t[1])[:10]
    json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "probe_q08_taskvec.json"), "w"), indent=1)
print("done", time.time() - t0)
