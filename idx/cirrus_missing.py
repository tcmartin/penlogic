"""Read a CirrusSearch content dump (JSON lines, untrusted) on stdin and write the namespace-0 articles
whose titles are not in OLD_TITLES as ' = Title = ' text shards (2 GB each) in OUT_DIR.

Cirrus 'text' is one line of plain text; it is split into ~90-word paragraphs at sentence ends, with the
'opening_text' (the lead) as the first paragraph.
  zcat dump.json.gz | python3 -I cirrus_missing.py OLD_TITLES OUT_DIR
"""
import json, os, re, sys

old = set(l.rstrip("\n") for l in open(sys.argv[1], encoding="utf8"))
out_dir = sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
TITLE = re.compile(r'"title":"((?:[^"\\]|\\.)*)"')
NS = re.compile(r'"namespace":(\d+)')
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
LIMIT = 2_000_000_000
shard, size, out = 0, 0, None
seen = kept = n = 0


def paras(text, lead):
    body = text
    if lead and body.startswith(lead[:60]):
        body = body[len(lead):].strip()
    out, cur, w = [], [], 0
    for s in SENT.split(body):
        cur.append(s)
        w += s.count(" ") + 1
        if w >= 90:
            out.append(" ".join(cur))
            cur, w = [], 0
    if cur:
        out.append(" ".join(cur))
    return ([lead] if lead else []) + out


for line in sys.stdin:
    if line.startswith('{"index"'):
        continue
    n += 1
    m = TITLE.search(line)
    if not m:
        continue
    try:
        title = json.loads('"' + m.group(1) + '"')
    except ValueError:
        continue
    if title in old:
        seen += 1
        continue
    ns = NS.search(line)
    if ns and ns.group(1) != "0":
        continue
    try:
        d = json.loads(line)
    except ValueError:
        continue
    if d.get("namespace", 0) != 0 or not d.get("text"):
        continue
    doc = f" = {title} = \n\n" + "\n\n".join(p.strip() for p in paras(d["text"], (d.get("opening_text") or "").strip()) if p.strip()) + "\n\n"
    doc = doc.encode("utf8")
    if out is None or size + len(doc) > LIMIT:
        if out:
            out.close()
        out = open(os.path.join(out_dir, f"cirrus{shard}.txt"), "wb")
        shard, size = shard + 1, 0
    out.write(doc)
    size += len(doc)
    kept += 1
    if kept % 20000 == 0:
        print("docs", n, "already had", seen, "kept", kept, flush=True)
if out:
    out.close()
print("done docs", n, "already had", seen, "kept", kept, flush=True)
