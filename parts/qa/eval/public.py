"""Exact match on TriviaQA / NQ-open style questions, under two rules:
precision (EM over answered questions) and accuracy (a refusal counts as wrong).
  python eval/public.py QUESTIONS.jsonl OUT.jsonl
Normalisation as in SQuAD/DrQA: lower-case, drop punctuation and articles, squeeze spaces.
"""
import json, re, string, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(pred, golds):
    p = norm(pred)
    return any(p == norm(g) for g in golds)


def short_of(r):
    if r.get("short"):
        return r["short"]
    a = r.get("answer", "")
    return re.split(r"\s*\[|\s+—\s+|\. ", a)[0]


def main(qfile, out):
    from nnqa import api
    items = [json.loads(l) for l in open(qfile)]
    done = {}
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l)
            done[r["id"]] = r
    f = open(out, "a")
    for n, it in enumerate(items):
        if it["id"] in done:
            continue
        t = time.time()
        r = api.answer(it["question"])
        rec = {"id": it["id"], "refused": r["refused"], "short": "" if r["refused"] else short_of(r), "conf": r["confidence"],
               "route": r.get("route"), "em": (not r["refused"]) and em(short_of(r), it["answers"]), "secs": round(time.time() - t, 1)}
        done[it["id"]] = rec
        f.write(json.dumps(rec) + "\n")
        f.flush()
        if n % 50 == 0:
            print(n, file=sys.stderr, flush=True)
    rs = [done[i["id"]] for i in items if i["id"] in done]
    ans = [r for r in rs if not r["refused"]]
    right = sum(r["em"] for r in ans)
    print(f"{qfile}: n={len(rs)} answered={len(ans)} EM-right={right} precision={right / max(1, len(ans)):.3f} "
          f"accuracy(refusal=wrong)={right / max(1, len(rs)):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
