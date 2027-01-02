"""Fetch English Wikipedia articles created in December 2026 as plain text (a test set neither model trained on)."""
import json, re, sys, time, urllib.parse, urllib.request
UA = {"User-Agent": "nonneural-lm-eval/0.1 (research script)"}
API = "https://en.wikipedia.org/w/api.php"

def get(params):
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    for k in range(6):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))
            time.sleep(1.5)
            return r
        except Exception:
            time.sleep(30 * (k + 1))
    raise RuntimeError(url)

import os
titles, cont = [], {}
if os.path.exists("titles.json"):
    titles = json.load(open("titles.json"))
while len(titles) < 1500:
    r = get({"action": "query", "list": "logevents", "letype": "create", "lenamespace": 0, "lestart": "2026-12-29T00:00:00Z",
             "leend": "2026-12-01T00:00:00Z", "lelimit": 500, **cont})
    titles += [e["title"] for e in r["query"]["logevents"]]
    if "continue" not in r:
        break
    cont = r["continue"]
titles = list(dict.fromkeys(titles))
json.dump(titles, open("titles.json", "w"))
out, n = [], 0
for i in range(0, len(titles)):
    r = get({"action": "query", "prop": "extracts", "explaintext": 1, "titles": titles[i], "redirects": 1})
    for p in r["query"].get("pages", []):
        text = p.get("extract") or ""
        if len(text) < 1500 or "may refer to" in text[:300]:
            continue
        text = re.sub(r"\n=+ (References|External links|See also|Notes|Further reading|Sources) =+\n[\s\S]*", "\n", text)
        text = re.sub(r"\n(=+) (.*?) =+", lambda m: "\n " + " ".join([m.group(1)] * 1) + " " + m.group(2) + " " + m.group(1) + " \n", text)
        out.append(f" = {p['title']} = \n\n" + text.strip() + "\n\n")
        n += 1
    if sum(map(len, out)) > 1_400_000:
        break
open("wiki-2026-12.txt", "w").write("".join(out))
print(len(titles), "created pages,", n, "articles kept,", sum(len(x.encode()) for x in out), "bytes")
