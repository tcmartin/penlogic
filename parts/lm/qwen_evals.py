"""Score the same multiple-choice items with Qwen3.5-0.8B: bits of each continuation given its context."""
import glob, json, math, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
P = glob.glob("/home/trevor/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*")[0]
tok = AutoTokenizer.from_pretrained(P)
model = AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16, device_map="cuda").eval()
for task in sys.argv[1:]:
    t0 = time.time()
    with open(f"evals/{task}.jsonl") as f, open(f"results/qwen_{task}.out", "w") as out, torch.inference_mode():
        for line in f:
            it = json.loads(line)
            ctx = tok(it["context"], add_special_tokens=False).input_ids
            bits, nb = [], []
            for c in it["continuations"]:
                cont = tok(c, add_special_tokens=False).input_ids
                ids = torch.tensor([ctx + cont], device="cuda")
                lp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
                tgt = ids[0, 1:]
                s = lp[torch.arange(len(ctx) - 1, len(tgt), device="cuda"), tgt[len(ctx) - 1:]].sum().item()
                bits.append(round(-s / math.log(2), 4))
                nb.append(len(c.encode()))
            out.write(json.dumps({"id": it["id"], "bits": bits, "bytes": nb}) + "\n")
    print(task, round(time.time() - t0), "s", flush=True)
