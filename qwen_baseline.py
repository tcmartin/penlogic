"""Qwen3.5-0.8B baseline on the same prompts.

Generation (GPU):  /srv/ai/projects/ecogpt-study/.venv/bin/python qwen_baseline.py gen OUT.jsonl
Grading (CPU):     python3.12 qwen_baseline.py grade OUT.jsonl GRADED.jsonl

Prompt: the chat template with thinking disabled, one user turn.
  HumanEval: "Complete the following Python function. Return the whole function in one
              ```python code block.\n\n```python\n{prompt}```"
  MBPP:      "{task text}\nYour code should pass this test:\n{first assert}\nWrite the Python
              function in one ```python code block."
Decoding: greedy, at most 512 new tokens. The first ```python block (or the
whole reply if there is none) is the program; for HumanEval it is appended
after the original prompt so helper functions and imports stay defined.
"""
import json
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import re
import sys
import time

import tasks

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def user_message(t):
    if t.bench == "humaneval":
        return ("Complete the following Python function. Return the whole function in one "
                "```python code block.\n\n```python\n" + t.prompt + "```")
    r = t.prompt.split("\n", 1)
    return (f"{r[0]}\nYour code should pass this test:\n{r[1]}\n"
            "Write the Python function in one ```python code block.")


def extract(t, reply):
    m = re.search(r"```(?:python|py)?\n(.*?)(```|$)", reply, re.S)
    code = m.group(1) if m else reply
    if t.bench == "humaneval":
        if re.search(rf"def\s+{re.escape(t.name)}\s*\(", code):
            return t.prompt + "\n    pass\n\n" + code
        return t.prompt + code  # body-only completion
    return code


def gen(out_path, batch=16, split=None, budget=None):
    budget = budget or float(os.environ.get("QWEN_BUDGET", 480))
    import os
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tok.padding_side = "left"
    dev = os.environ.get("QWEN_DEVICE", "cuda")
    if dev == "cpu":
        torch.set_num_threads(int(os.environ.get("QWEN_THREADS", "2")))
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).to(dev)
    model.eval()
    done = set()
    if os.path.exists(out_path):
        done = {(json.loads(l)["bench"], json.loads(l)["task_id"]) for l in open(out_path)}
    all_tasks = [t for t in tasks.load("humaneval") + tasks.load("mbpp")
                 if (split is None or t.split == split) and (t.bench, t.task_id) not in done]
    print(f"{len(all_tasks)} prompts to generate ({len(done)} already done)", flush=True)
    prompts = []
    for t in all_tasks:
        msgs = [{"role": "user", "content": user_message(t)}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False))
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    t0 = time.time()
    ntok = 0
    with open(out_path, "a") as fh:
        for s in range(0, len(order), batch):
            if time.time() - t0 > budget:
                print("time budget reached; rerun to continue", flush=True)
                break
            idx = order[s:s + batch]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=512, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            for j, i in enumerate(idx):
                gen_ids = out[j, enc["input_ids"].shape[1]:]
                reply = tok.decode(gen_ids, skip_special_tokens=True)
                ntok += int((gen_ids != tok.pad_token_id).sum())
                t = all_tasks[i]
                fh.write(json.dumps({"bench": t.bench, "task_id": t.task_id, "split": t.split, "device": dev,
                                     "prompt": prompts[i], "reply": reply}) + "\n")
            fh.flush()
            print(f"{s + len(idx)}/{len(order)} {time.time() - t0:.0f}s {ntok} tokens", flush=True)
    print(f"done in {time.time() - t0:.0f}s, {ntok / (time.time() - t0):.0f} tok/s")


def grade(in_path, out_path):
    import sandbox
    T = {(t.bench, t.task_id): t for b in ("humaneval", "mbpp") for t in tasks.load(b)}
    recs = [json.loads(l) for l in open(in_path)]
    codes = []
    for r in recs:
        t = T[(r["bench"], r["task_id"])]
        r["code"] = extract(t, r["reply"])
        codes.append(tasks.test_program(t, r["code"]))
    res = sandbox.run_many(codes, timeout=15, workers=1)
    with open(out_path, "w") as fh:
        for r, (ok, d) in zip(recs, res):
            r["passed"] = ok
            r["fail"] = d[-200:]
            fh.write(json.dumps(r) + "\n")
    for b in ("humaneval", "mbpp"):
        for sp in ("dev", "heldout"):
            sel = [r for r in recs if r["bench"] == b and r["split"] == sp]
            ok = sum(1 for r, (p, _) in zip(recs, res) if r["bench"] == b and r["split"] == sp and p)
            if sel:
                print(f"qwen {b} {sp}: {ok}/{len(sel)} = {ok / len(sel):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(sys.argv[2], batch=int(sys.argv[3]) if len(sys.argv) > 3 else 16,
            split=sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "all" else None)
    else:
        grade(sys.argv[2], sys.argv[3])
