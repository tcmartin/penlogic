"""Run the workspace's offline reader (astra's chat.respond, read-only) on JSONL questions, for side-by-side scoring.

Usage (from any directory):  python3 -S eval/astra_wrapper.py < questions.jsonl > predictions.jsonl
It imports /home/trevor/Projects/Research/penlogic/workspace/chat.py without modifying anything there.
"""
import json, os, re, sys
WS = "/home/trevor/Projects/Research/penlogic/workspace"
os.chdir(WS)
sys.path.insert(0, WS)
import chat  # noqa: E402

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    it = json.loads(line)
    try:
        reply = chat.respond([dict(role="user", content=it["question"])])[0]
    except Exception as e:
        reply = f"I couldn't answer ({type(e).__name__})"
    parts = reply.split("\n\n")
    ans = parts[0]
    refused = ans.startswith(("I can't", "I don't", "I couldn't", "Sorry", "I do not", "I'm not"))
    cites = [p.strip() for p in parts[1:] if p.strip()]
    cites += re.findall(r"\((?:Source|source)[^)]*\)", ans)
    out = {"id": it["id"], "answer": "" if refused else ans, "refused": refused, "confidence": 0.0 if refused else 1.0,
           "citations": cites or (["(inline)"] if re.search(r"wikipedia|source", reply, re.I) else [])}
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
