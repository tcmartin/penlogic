"""Hashes of everything the new corpora must not overlap: MBPP (all 257 sanitized test tasks),
HumanEval (164), and both blind sets. Only hashes are written; blind-set contents are never printed.

Kept per source: sha1 of the normalised description, sha1 of every 8-word shingle of it, sha1 of
the normalised function body (mine.norm_body) and of the function name.

usage: python3.12 -I blocklist6.py OUT.json
"""
import ast
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BLIND = ["/home/trevor/Projects/Research/penlogic-code-blind/blind_tasks.jsonl",
         "/home/trevor/Projects/Research/penlogic-code-blind2/blind_tasks.jsonl"]


def h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def norm_text(t):
    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))


def shingles(t, n=8):
    w = norm_text(t).split()
    return {h(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}


def code_hashes(code):
    import mine
    out, names = set(), set()
    try:
        for n in ast.walk(ast.parse(code)):
            if isinstance(n, ast.FunctionDef):
                out.add(mine.norm_body(n))
                names.add(h(n.name))
    except SyntaxError:
        pass
    return out, names


def main(out):
    import tasks
    B = {"text": set(), "shingle": set(), "body": set(), "name": set()}
    items = []
    for t in tasks.load("mbpp"):
        items.append((t.description, t._reference))
    for t in tasks.load("humaneval"):
        items.append((t.description.split("\n\n")[0], t.prompt + t._reference))
    for p in BLIND:
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                items.append((r["text"], r["code"]))
    for text, code in items:
        B["text"].add(h(norm_text(text)))
        B["shingle"] |= shingles(text)
        b, n = code_hashes(code)
        B["body"] |= b
        B["name"] |= n
    json.dump({k: sorted(v) for k, v in B.items()}, open(out, "w"))
    print("sources", len(items), {k: len(v) for k, v in B.items()})


if __name__ == "__main__":
    main(sys.argv[1])
