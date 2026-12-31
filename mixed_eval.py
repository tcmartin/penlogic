"""Score PenLogic (or Qwen) on mixed questions that need several modules at once."""
import json, re, sys
from collections import Counter
from pathlib import Path
import importlib, os
CASES = importlib.import_module(os.environ.get("MIXED", "mixed_cases")).CASES

def turns_to_messages(turns):
    msgs = []
    for t in turns:
        m = re.match(r"@tool (\w+) (\{.*\})$", t)
        if m:
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": m.group(1), "arguments": "{}"}}]})
            msgs.append({"role": "tool", "tool_call_id": "c0", "content": m.group(2)})
        else:
            msgs.append({"role": "user", "content": t})
    return msgs

def run(system):
    per, log = Counter(), []
    for cat, turns, expect in CASES:
        msgs, text = [], ""
        for t in turns:
            for m in turns_to_messages([t]):
                msgs.append(m)
                if m["role"] == "user":
                    text = system(msgs)
                    msgs.append({"role": "assistant", "content": text})
        # each expected item is an alternative; a list inside means all of its parts must appear
        ok = any(all(x.lower() in text.lower() for x in (alt if isinstance(alt, list) else [alt])) for alt in expect)
        per[cat.split("+")[0] if False else cat, "n"] += 1
        per[cat, "ok"] += ok
        log.append(dict(category=cat, turns=turns, ok=ok, reply=text[:200]))
    total = sum(r["ok"] for r in log)
    print(f"mixed questions: {total}/{len(log)}")
    for r in log:
        if not r["ok"]:
            print(" FAIL", r["category"], "|", r["turns"][-1][:70], "|", r["reply"][:110].replace("\n", " "))
    return log

def penlogic(msgs):
    from chat import respond
    text, calls = respond(msgs)
    return text

def qwen(msgs, think=False):
    import urllib.request
    body = {"messages": msgs, "temperature": 0, "max_tokens": 1500 if think else 300,
            "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request("http://127.0.0.1:18077/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]
    return out.get("content") or ""

if __name__ == "__main__":
    log = run({"penlogic": penlogic, "qwen": qwen, "qwen-think": lambda m: qwen(m, True)}[sys.argv[1]])
    Path(f"mixed-{os.environ.get('MIXED', 'mixed_cases')}-{sys.argv[1]}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
