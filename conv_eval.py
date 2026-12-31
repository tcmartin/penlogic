"""Score PenLogic or Qwen on conv_cases.py with identical checks.

    python -S conv_eval.py penlogic
    python -S conv_eval.py qwen      (needs the local llama.cpp server on :18077)
"""
import json, sys, urllib.request
from collections import Counter
from pathlib import Path
from conv_cases import CASES, TOOLS


def penlogic(messages, tools):
    from chat import respond
    text, calls = respond(messages, tools)
    return text, calls


def qwen(messages, tools):
    body = {"messages": messages, "temperature": 0, "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request("http://127.0.0.1:18077/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    msg = json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]
    calls = []
    for c in msg.get("tool_calls") or []:
        try:
            a = json.loads(c["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            a = {}
        calls.append({"name": c["function"]["name"], "arguments": a})
    return msg.get("content") or "", calls


def same(a, b):
    if isinstance(b, str):
        return isinstance(a, str) and a.strip().lower() == b.strip().lower()
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        try:
            return float(a) == float(b)
        except (TypeError, ValueError):
            return False
    return a == b


def run(system):
    per, log = Counter(), []
    for cat, turns, expect in CASES:
        tools = TOOLS if cat in ("tools", "no_tool") else None
        msgs, ok, note = [], False, ""
        for t in turns:
            msgs.append({"role": "user", "content": t})
            text, calls = system(msgs, tools)
            msgs.append({"role": "assistant", "content": text, **({"tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for i, c in enumerate(calls)]} if calls else {})})
        if cat == "tools":
            (name, args), result, words = expect
            hit = next((c for c in calls if c["name"] == name and all(same(c["arguments"].get(k), v) for k, v in args.items())), None)
            if hit:
                msgs.append({"role": "tool", "tool_call_id": "c0", "content": json.dumps(result)})
                text, _ = system(msgs, tools)
                ok = any(w.lower() in text.lower() for w in words)
                note = f"call ok; reply: {text[:120]}"
            else:
                note = f"calls: {json.dumps(calls)[:160]}; text: {text[:80]}"
        else:
            ok = not calls and any(w.lower() in text.lower() for w in expect)
            note = (f"calls {json.dumps(calls)[:100]} " if calls else "") + text[:140]
        per[cat, "n"] += 1
        per[cat, "ok"] += ok
        log.append({"category": cat, "turns": turns, "ok": ok, "note": note})
    cats = list(dict.fromkeys(c for c, _, _ in CASES))
    for c in cats:
        print(f"{c:12}{per[c, 'ok']:3}/{per[c, 'n']}")
    total = sum(per[c, "ok"] for c in cats)
    print(f"{'total':12}{total:3}/{len(CASES)}")
    return log


if __name__ == "__main__":
    name = sys.argv[1]
    log = run({"penlogic": penlogic, "qwen": qwen}[name])
    Path(f"conv-{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    for r in log:
        if not r["ok"] or "-v" in sys.argv:
            print(("PASS " if r["ok"] else "FAIL ") + r["category"], "|", r["turns"][-1][:70].replace("\n", " "), "|", r["note"].replace("\n", " "))
