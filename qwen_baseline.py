"""Qwen3.5-0.8B baseline on the same items (HF transformers, GPU, batched greedy).

Prompt: the problem, a blank line, then
  "Please reason step by step, and put your final answer within \\boxed{}."
Chat template with thinking disabled. Greedy. Up to 1024 new tokens.

Completions are appended to qwen_outputs/<bench>.jsonl so a run can stop and resume.
Run with: python qwen_baseline.py BENCH [--limit N] [--budget SECONDS] [--batch B]
"""
import argparse
import glob
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
MODEL = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*"))[0]


def other_gpu_jobs():
    """True if another process (not llama-server, not this one) holds over 1 GB of GPU memory."""
    import subprocess
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    for line in out.strip().splitlines():
        pid, name, mem = [x.strip() for x in line.split(",")]
        if int(pid) != os.getpid() and "llama-server" not in name and int(mem) > 1000:
            return True
    return False


def main():
    import sys
    sys.path.insert(0, HERE)
    from data_split import load
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=float, default=600.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", default=None, help="dev or heldout (default: both)")
    args = ap.parse_args()

    out_path = args.out or os.path.join(HERE, "qwen_outputs", args.bench + ".jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {json.loads(l)["id"] for l in f}
    items = [x for x in load(args.bench, args.split) if x["id"] not in done]
    if args.limit:
        items = items[:args.limit]
    print(f"{len(items)} items to run, {len(done)} already done", flush=True)
    if not items:
        return

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()

    def render(q):
        return tok.apply_chat_template([{"role": "user", "content": q + "\n\n" + SUFFIX}],
                                       tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)

    prompts = [(x, render(x["question"])) for x in items]
    prompts.sort(key=lambda p: len(tok(p[1]).input_ids))
    t_start = time.time()
    total_new = 0
    with open(out_path, "a") as fout:
        for b in range(0, len(prompts), args.batch):
            if time.time() - t_start > args.budget:
                print("time budget reached; stopping", flush=True)
                break
            if other_gpu_jobs():
                print("another GPU job started; stopping", flush=True)
                break
            chunk = prompts[b:b + args.batch]
            enc = tok([p for _, p in chunk], return_tensors="pt", padding=True).to("cuda")
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     pad_token_id=tok.pad_token_id)
            new = gen[:, enc.input_ids.shape[1]:]
            dt = time.time() - t0
            ntoks = 0
            for (x, _), row in zip(chunk, new):
                ids = row.tolist()
                n = len(ids)
                while n and ids[n - 1] == tok.pad_token_id:
                    n -= 1
                ntoks += n
                text = tok.decode(ids[:n], skip_special_tokens=True)
                fout.write(json.dumps({"id": x["id"], "completion": text, "new_tokens": n,
                                       "capped": n >= args.max_new}) + "\n")
            fout.flush()
            total_new += ntoks
            print(f"batch {b // args.batch}: {len(chunk)} items, {dt:.1f}s, "
                  f"{ntoks / dt:.0f} useful tok/s, longest {new.shape[1]}, "
                  f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    print(f"done in {time.time() - t_start:.0f}s, {total_new} new tokens", flush=True)


if __name__ == "__main__":
    main()
