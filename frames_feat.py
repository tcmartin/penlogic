"""Structure of a task description, from nonneural-structure (tag structure-freeze-2, read-only).

The structure layer runs as its own process (`python3 -m nnstruct serve`, about 420 MB)
and returns frames: predicate, event class, roles with their head words, numbers and
quantity relations. A frame becomes tokens the word->operation prior can count next to
the plain words:
  PR:<predicate>   EV:<event class>   RH:<role>:<head>   RT:<role>:<word in the role's phrase>
  REL:<relation type>   WH:<role asked about>
The "write a function" frame is dropped. "Return the sum of the even numbers in a list"
gives PR:return, RH:theme:sum, RT:theme:even, RT:theme:number, RT:theme:list: the head of
the thing asked for (sum) is kept apart from its modifiers (even), which plain word
counts cannot do.

Results are cached by text (data/frames_cache.jsonl), so training corpora are parsed once.

usage: python3.12 frames_feat.py cache TEXTS.txt      (one description per line)
"""
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STRUCT = os.path.join(os.path.dirname(HERE), "nonneural-structure-freeze2")
CACHE = os.path.join(HERE, "data", "frames_cache.jsonl")
_CACHE = None
_PROC = None
SKIP_PRED = {"write", "create", "define", "implement", "use"}


def _key(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def first_sentences(text, n=2):
    text = " ".join(text.split())
    parts = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(parts[:n])[:400]


def cache():
    global _CACHE
    if _CACHE is None:
        _CACHE = {}
        if os.path.exists(CACHE):
            for line in open(CACHE):
                try:
                    r = json.loads(line)
                    _CACHE[r["k"]] = r["t"]
                except ValueError:
                    pass
    return _CACHE


def _server():
    global _PROC
    if _PROC is None or _PROC.poll() is not None:
        _PROC = subprocess.Popen([sys.executable if os.path.basename(sys.executable).startswith("python3")
                                  else "python3", "-m", "nnstruct", "serve"], cwd=STRUCT,
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 text=True, bufsize=1)
    return _PROC


def start():
    """Start the structure process now (before a worker's memory limit is set)."""
    if os.path.isdir(STRUCT):
        _server()


def raw_frames(text):
    p = _server()
    p.stdin.write(json.dumps({"op": "frames", "text": text}) + "\n")
    p.stdin.flush()
    line = p.stdout.readline()
    r = json.loads(line) if line else {}
    return r.get("result") or []


def to_tokens(frames):
    import prior
    out = set()
    for f in frames:
        pred = (f.get("pred") or "").lower()
        if pred in SKIP_PRED and set(f.get("roles", {})) <= {"theme", "agent"} and any(
                (r.get("head") or "").lower() == "function" for r in f.get("roles", {}).values()):
            continue
        if pred:
            out.add("PR:" + pred)
        if f.get("event"):
            out.add("EV:" + f["event"])
        if f.get("neg"):
            out.add("NEG")
        for role, r in (f.get("roles") or {}).items():
            head = str(r.get("head") or "").lower()
            if head in ("function", "program"):
                continue
            out.add(f"RH:{role}:{head}")
            for w in prior.words(r.get("text") or "", ""):
                out.add(f"RT:{role}:{w}")
            if r.get("wh"):
                out.add("WH:" + role)
        for rel in f.get("relations") or []:
            out.add("REL:" + str(rel.get("type")))
    return out


def tokens(text, allow_parse=True):
    """Frame tokens of a description (cached)."""
    t = first_sentences(text)
    k = _key(t)
    c = cache()
    if k in c:
        return set(c[k])
    if not allow_parse or not os.path.isdir(STRUCT):
        return set()
    try:
        toks = sorted(to_tokens(raw_frames(t)))
    except Exception:
        return set()
    c[k] = toks
    return set(toks)


def build_cache(texts_path):
    c = cache()
    todo = []
    for line in open(texts_path):
        t = first_sentences(line.rstrip("\n").replace("\\n", " "))
        if t and _key(t) not in c:
            todo.append(t)
    todo = list(dict.fromkeys(todo))
    print("to parse", len(todo), flush=True)
    with open(CACHE, "a") as fh:
        for n, t in enumerate(todo):
            try:
                toks = sorted(to_tokens(raw_frames(t)))
            except Exception:
                toks = []
            c[_key(t)] = toks
            fh.write(json.dumps({"k": _key(t), "t": toks}) + "\n")
            if n % 2000 == 0:
                fh.flush()
                print(n, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        build_cache(sys.argv[2])
    else:
        print(sorted(tokens(" ".join(sys.argv[2:]))))
