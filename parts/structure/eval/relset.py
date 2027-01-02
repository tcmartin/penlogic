"""Score quantity relations on blind set 2 (relations.jsonl). Counts only, never text.
usage: relset.py [dev|test]"""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
split = sys.argv[1] if len(sys.argv) > 1 else "dev"
if split == "test" and os.environ.get("NNSTRUCT_TEST") != "1":
    sys.exit("test half: set NNSTRUCT_TEST=1 only at a frozen tag")
from nnstruct import relations
rows = [json.loads(l) for l in open("/home/trevor/Projects/Research/nonneural-structure-blind%s/relations.jsonl" % os.environ.get("BLIND", "2"))]
rows = [r for r in rows if r["split"] == split]
KEYS = {"more": ("subject", "than", "thing"), "times": ("subject", "than", "thing"), "rate": ("thing", "unit", "per"),
        "percent": ("kind", "subject", "of"), "fraction": ("thing", "owner"), "rest": ("thing",)}


def nrm(x):
    if x is None:
        return None
    x = str(x).lower().strip()
    w = x.split()[-1] if x.split() else x
    for suf, rep in (("ies", "y"), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) > 3 and not w.endswith("ss"):
            w2 = w[: -len(suf)] + rep
            return w2
    return w


def close(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-3 * max(1, abs(float(b)))
    except (TypeError, ValueError):
        return False


C = collections.Counter(); T = collections.defaultdict(collections.Counter); F = collections.defaultdict(collections.Counter)
for it in rows:
    g = it["gold"]; ty = it["type"]
    sigs, allok = [], True
    for s in it["sentences"]:
        try:
            rs = [r for r in relations(s) if r["type"] == ty]
        except Exception as e:
            C["error:" + type(e).__name__] += 1; rs = []
        C["wordings"] += 1; T[ty]["wordings"] += 1
        best = None; bestk = -1
        for r in rs:
            k = sum(nrm(r.get(f)) == nrm(g.get(f)) for f in KEYS[ty]) + (2 if ty == "rest" or close(r.get("value"), g.get("value")) else 0)
            if k > bestk:
                best, bestk = r, k
        if best is None:
            C["none"] += 1; T[ty]["none"] += 1; allok = False; sigs.append(None); continue
        T[ty]["found"] += 1
        ok_val = ty == "rest" or close(best.get("value"), g.get("value"))
        F[ty]["value"] += ok_val
        oks = [nrm(best.get(f)) == nrm(g.get(f)) for f in KEYS[ty]]
        for f, o in zip(KEYS[ty], oks):
            F[ty][f] += o
        ok = ok_val and all(oks)
        T[ty]["exact"] += ok; C["exact"] += ok
        allok &= ok
        sigs.append(tuple([str(round(float(best.get("value") or 0), 3))] + [nrm(best.get(f)) for f in KEYS[ty]]))
    inv = len(set(sigs)) == 1 and sigs[0] is not None
    C["items"] += 1; C["inv"] += inv; C["inv_exact"] += inv and allok
    T[ty]["items"] += 1; T[ty]["inv"] += inv; T[ty]["inv_exact"] += inv and allok
print("split %s: %d items, %d wordings" % (split, C["items"], C["wordings"]))
print("wordings with the gold relation exactly: %d/%d (%.1f%%); no relation of the right type: %d" % (
    C["exact"], C["wordings"], 100 * C["exact"] / C["wordings"], C["none"]))
print("items where all wordings give one relation: %d (%.1f%%); and it is exactly right: %d (%.1f%%)" % (
    C["inv"], 100 * C["inv"] / C["items"], C["inv_exact"], 100 * C["inv_exact"] / C["items"]))
print("type      items wordings found exact  inv-exact   field accuracy (of found)")
for ty, c in sorted(T.items()):
    fa = " ".join("%s %.0f%%" % (f, 100 * F[ty][f] / max(1, c["found"])) for f in ("value",) + KEYS[ty])
    print("  %-9s %3d %4d %5d %5d %5d     %s" % (ty, c["items"], c["wordings"], c["found"], c["exact"], c["inv_exact"], fa))
if any(k.startswith("error") for k in C):
    print({k: v for k, v in C.items() if k.startswith("error")})
