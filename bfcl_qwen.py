"""Run Qwen3.5-0.8B on BFCL through a local llama.cpp server with its own tool template.

Greedy, thinking off, 512 new tokens. Results are saved per question so runs can resume.
"""
import hashlib, json, sys, time, urllib.request
from pathlib import Path
from bfcl_eval import items, LIVE

URL = "http://127.0.0.1:18077/v1/chat/completions"
LIVE_SAMPLE = {"live_simple": 100, "live_multiple": 150, "live_parallel": 16, "live_parallel_multiple": 24, "live_irrelevance": 100, "live_relevance": 16}


def sample(split):
    rows = list(items(split))
    if split != "live":
        return rows
    out = []
    for cat, n in LIVE_SAMPLE.items():
        group = sorted((r for r in rows if r[0] == cat), key=lambda r: hashlib.sha256(r[1]["id"].encode()).hexdigest())
        out += group[:n]
    return out


TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def schema(x):
    if isinstance(x, dict):
        y = {k: schema(v) for k, v in x.items()}
        if isinstance(y.get("type"), str):
            y["type"] = TYPES.get(y["type"], y["type"])
        return y
    if isinstance(x, list):
        return [schema(v) for v in x]
    return x


def ask(messages, functions):
    body = {"messages": messages, "tools": [{"type": "function", "function": schema(f)} for f in functions],
            "temperature": 0, "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    msg = r["choices"][0]["message"]
    calls = []
    for c in msg.get("tool_calls") or []:
        a = c["function"].get("arguments") or "{}"
        try:
            a = json.loads(a) if isinstance(a, str) else a
        except json.JSONDecodeError:
            a = {"__unparsed__": a}
        calls.append({"name": c["function"]["name"], "arguments": a})
    return calls, msg.get("content") or "", r.get("usage", {})


if __name__ == "__main__":
    split = sys.argv[1]
    out = Path(f"bfcl-qwen-{split}.jsonl")
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    t0, n = time.time(), 0
    from concurrent.futures import ThreadPoolExecutor, as_completed
    todo = [(cat, q) for cat, q, a in sample(split) if q["id"] not in done]

    def one(cat, q):
        try:
            calls, text, usage = ask(q["question"][0], q["function"])
        except Exception as e:
            calls, text, usage = [{"name": "__error__", "arguments": {"error": repr(e)[:200]}}], "", {}
        return {"id": q["id"], "category": cat, "calls": calls, "text": text[:2000], "usage": usage}

    with out.open("a") as f, ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 1) as ex:
        for fu in as_completed([ex.submit(one, c, q) for c, q in todo]):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            n += 1
            if n % 100 == 0:
                print(n, "done", round(time.time() - t0), "s", flush=True)
    print("complete", split)
