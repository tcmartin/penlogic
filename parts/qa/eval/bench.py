"""Multiple-choice benchmarks from the local Hugging Face cache, scored with the QA system's choice route.

  python eval/bench.py TASK SPLIT [LIMIT]      TASK: arc_easy arc_challenge piqa winogrande hellaswag
Dev splits: train, validation (ARC), train (PIQA/WinoGrande/HellaSwag).
Held-out: ARC test; PIQA/WinoGrande/HellaSwag validation (their test labels are hidden).
Writes runs/bench_TASK_SPLIT.jsonl and prints accuracy (always answering) and precision at the system's threshold.
"""
import json, os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def items(task, split):
    import datasets
    if task.startswith("arc"):
        d = datasets.load_dataset("ai2_arc", "ARC-Easy" if task == "arc_easy" else "ARC-Challenge")[split]
        for r in d:
            labs = r["choices"]["label"]
            yield r["id"], r["question"], list(zip(labs, r["choices"]["text"])), r["answerKey"]
    elif task == "piqa":
        d = datasets.load_dataset("piqa")[split]
        for i, r in enumerate(d):
            yield f"piqa{i}", r["goal"], [("A", r["sol1"]), ("B", r["sol2"])], "AB"[r["label"]]
    elif task == "winogrande":
        d = datasets.load_dataset("winogrande", "winogrande_xl")[split]
        for i, r in enumerate(d):
            s = r["sentence"]
            yield f"wg{i}", s, [("A", s.replace("_", r["option1"])), ("B", s.replace("_", r["option2"]))], "AB"[int(r["answer"]) - 1]
    elif task == "hellaswag":
        d = datasets.load_dataset("hellaswag")[split]
        for i, r in enumerate(d):
            yield f"hs{i}", r["ctx"], [("ABCD"[j], e) for j, e in enumerate(r["endings"])], "ABCD"[int(r["label"])]


def main(task, split, limit=None, seed=0):
    from nnqa import api
    from nnqa.analyze import classify
    its = list(items(task, split))
    if limit and len(its) > limit:
        random.Random(seed).shuffle(its)
        its = its[:limit]
    out_path = f"runs/bench_{task}_{split}.jsonl"
    done = {}
    if os.path.exists(out_path):
        for l in open(out_path):
            r = json.loads(l)
            done[r["id"]] = r
    f = open(out_path, "a")
    for n, (iid, q, opts, gold) in enumerate(its):
        if iid in done:
            continue
        qq = classify(q)
        r = api.choice(qq, opts, always=True)
        pick = r["answer"].split(")")[0].strip()
        rec = {"id": iid, "pick": pick, "gold": gold, "conf": r["confidence"], "scores": r.get("scores", {}), "feats": r.get("_feats")}
        done[iid] = rec
        f.write(json.dumps(rec) + "\n")
        f.flush()
        if n % 50 == 0:
            print(n, "items", file=sys.stderr, flush=True)
    rs = [done[i[0]] for i in its if i[0] in done]
    acc = sum(r["pick"] == r["gold"] for r in rs) / len(rs)
    print(f"{task} {split}: n={len(rs)} accuracy (always answer) {acc:.4f}")
    from nnqa import rank
    th = rank.threshold("choice", 0.5)
    ans = [r for r in rs if r["conf"] >= th]
    if ans:
        print(f"  at threshold {th}: answered {len(ans)} ({len(ans) / len(rs):.3f}), precision {sum(r['pick'] == r['gold'] for r in ans) / len(ans):.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
