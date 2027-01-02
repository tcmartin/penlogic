"""Word-association (PMI) scorer for PIQA / HellaSwag / WinoGrande: no language model, just passage
co-occurrence counts from the Wikipedia index. Pick the option whose distinctive words co-occur most
with the context words.

  python eval/pmi_bench.py TASK SPLIT [LIMIT]
"""
import json, math, os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnqa import search
from nnqa.text import content
from eval.bench import items


def pmi_scores(ctx, opts, W, idf):
    ct = list(dict.fromkeys(content(ctx)))
    ct = sorted(ct, key=lambda t: -idf.get(t, 0))[:8]
    otoks = [list(dict.fromkeys(content(o))) for _, o in opts]
    common = set.intersection(*[set(o) for o in otoks]) if otoks else set()
    dist = [[t for t in o if t not in common and t not in ct][:10] for o in otoks]
    pairs = sorted({(g, s) for d in dist for s in d for g in ct})
    if not pairs:
        return [0.0] * len(opts)
    N, df = W.df(" ".join(set([p[0] for p in pairs] + [p[1] for p in pairs])))
    counts = {}
    for i in range(0, len(pairs), 60):
        chunk = pairs[i:i + 60]
        r = W._ask("C\t" + "|".join(f"{a} {b}" for a, b in chunk))
        counts.update(dict(zip(chunk, r["c"])))
    out = []
    for d in dist:
        if not d:
            out.append(0.0)
            continue
        vals = []
        for s in d:
            ps = [math.log((counts.get((g, s), 0) + 0.5) * N / ((df.get(g, 0) + 1) * (df.get(s, 0) + 1))) for g in ct]
            vals.append(sum(ps) / len(ps) if ps else 0.0)
        out.append(sum(vals) / len(vals))
    return out


def main(task, split, limit=None):
    W = search.wiki()
    its = list(items(task, split))
    if limit and len(its) > limit:
        random.Random(0).shuffle(its)
        its = its[:limit]
    out_path = f"runs/pmi_{task}_{split}.jsonl"
    done = {}
    if os.path.exists(out_path):
        for l in open(out_path):
            r = json.loads(l)
            done[r["id"]] = r
    f = open(out_path, "a")
    cache = {}
    for n, (iid, q, opts, gold) in enumerate(its):
        if iid in done:
            continue
        N, df = W.df(q + " " + " ".join(o for _, o in opts))
        idf = {t: math.log(N / (d + 1)) for t, d in df.items()}
        sc = pmi_scores(q, opts, W, idf)
        best = max(range(len(opts)), key=lambda i: sc[i])
        srt = sorted(sc, reverse=True)
        rec = {"id": iid, "pick": opts[best][0], "gold": gold, "margin": srt[0] - srt[1] if len(srt) > 1 else 0, "scores": sc}
        done[iid] = rec
        f.write(json.dumps(rec) + "\n")
        f.flush()
        if n % 100 == 0:
            print(n, file=sys.stderr, flush=True)
    rs = [done[i[0]] for i in its if i[0] in done]
    acc = sum(r["pick"] == r["gold"] for r in rs) / len(rs)
    print(f"{task} {split}: n={len(rs)} accuracy {acc:.4f}")
    for m in (0.5, 1.0, 2.0):
        a = [r for r in rs if r["margin"] >= m]
        if a:
            print(f"  margin>={m}: answered {len(a)} ({len(a)/len(rs):.2f}) precision {sum(r['pick'] == r['gold'] for r in a)/len(a):.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
