"""Score the chat system as it was before the workspace (branch main, e75633f) on the same cases.

Runs main's chat.respond from a read-only checkout given by --root (default: a worktree at main's
commit). Images and audio go in as inline base64 parts, the way chat clients send them.

    python3 ws/eval_before.py dev|heldout|regress [--root PATH]
"""
import base64, json, os, subprocess, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from ws import cases  # noqa: E402
from ws.eval import grade  # noqa: E402

CHILD = r'''
import base64, json, sys
sys.path.insert(0, ".")
import chat
for line in sys.stdin:
    c = json.loads(line)
    body = [{"type": "text", "text": c["text"]}]
    if c.get("image"):
        raw = open(c["image"], "rb").read()
        fmt = "png" if raw.startswith(b"\x89PNG") else "jpeg"
        body.append({"type": "image_url", "image_url": {"url": f"data:image/{fmt};base64," + base64.b64encode(raw).decode()}})
    if c.get("audio"):
        body.append({"type": "input_audio", "input_audio": {"data": base64.b64encode(open(c["audio"], "rb").read()).decode(), "format": "wav"}})
    msgs = [{"role": "user", "content": t} for t in c["pre"]]
    msgs.append({"role": "user", "content": body if len(body) > 1 else c["text"]})
    try:
        text = chat.respond(msgs)[0]
    except Exception as e:
        text = "I can't answer that (error)."
    print(json.dumps({"id": c["id"], "text": text}), flush=True)
'''


def main():
    split = sys.argv[1]
    root = sys.argv[sys.argv.index("--root") + 1] if "--root" in sys.argv else str(HERE.parent.parent / "adaptive-chat")
    commit = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    todo = cases.split(split)
    inp = "".join(json.dumps({"id": c.id, "text": c.text, "image": c.image, "audio": c.audio, "pre": list(c.pre)}) + "\n" for c in todo)
    p = subprocess.run([sys.executable, "-c", CHILD], cwd=root, input=inp, capture_output=True, text=True, timeout=3600)
    got = {r["id"]: r["text"] for r in map(json.loads, p.stdout.splitlines())}
    res, rows = Counter(), []
    for c in todo:
        t = got.get(c.id, "I can't answer that (no output).")
        g = grade(c, t)
        res[g] += 1
        rows.append({"id": c.id, "grade": g, "answer": t, "expect": c.expect})
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{split}-before.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{split}-before (main chat at {commit}): {res['pass']}/{len(todo)} pass, {res['wrong']} wrong, {res['refuse']} refused")


if __name__ == "__main__":
    main()
