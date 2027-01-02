"""Build multiple-choice items in the LM evaluation harness formats from locally cached datasets."""
import glob, json, random, re
import pyarrow as pa
C = "/home/trevor/.cache/huggingface/datasets"

def rows(pattern):
    f = glob.glob(f"{C}/{pattern}")[0]
    with pa.memory_map(f) as src:
        try:
            t = pa.ipc.open_stream(src).read_all()
        except pa.ArrowInvalid:
            t = pa.ipc.open_file(src).read_all()
    return t.to_pylist()

def sample(xs, n, seed):
    xs = list(xs)
    random.Random(seed).shuffle(xs)
    return xs[:n]

def hs_pre(t):
    t = t.strip().replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    return t.replace("  ", " ")

items = {}
hs = sample(rows("hellaswag/default/*/*/hellaswag-validation.arrow"), 1000, "hellaswag")
items["hellaswag"] = [dict(id=i, context=hs_pre(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize()),
                           continuations=[" " + hs_pre(e) for e in r["endings"]], label=int(r["label"])) for i, r in enumerate(hs)]
pq = rows("piqa/plain_text/*/*/piqa-validation.arrow")
items["piqa"] = [dict(id=i, context=f"Question: {r['goal']}\nAnswer:", continuations=[" " + r["sol1"], " " + r["sol2"]], label=int(r["label"])) for i, r in enumerate(pq)]
for name, pat, n in [("arc_easy", "ai2_arc/ARC-Easy/*/*/ai2_arc-test.arrow", 1000), ("arc_challenge", "ai2_arc/ARC-Challenge/*/*/ai2_arc-test.arrow", 10000)]:
    rs = sample(rows(pat), n, name)
    out = []
    for i, r in enumerate(rs):
        labels = r["choices"]["label"]
        if r["answerKey"] not in labels:
            continue
        out.append(dict(id=i, context=f"Question: {r['question']}\nAnswer:", continuations=[" " + t for t in r["choices"]["text"]], label=labels.index(r["answerKey"])))
    items[name] = out
wg = rows("winogrande/winogrande_xl/*/*/winogrande-validation.arrow")
wi = []
for i, r in enumerate(wg):
    k = r["sentence"].index("_")
    cont = " " + r["sentence"][k + 1:].strip()
    for j, opt in enumerate([r["option1"], r["option2"]]):
        wi.append(dict(id=f"{i}-{j}", context=r["sentence"][:k] + opt, continuations=[cont], label=int(r["answer"]) - 1))
items["winogrande"] = wi
lb = sample(rows("EleutherAI___lambada_openai/default/*/*/lambada_openai-test.arrow"), 1000, "lambada")
items["lambada"] = [dict(id=i, context=r["text"].rsplit(" ", 1)[0], continuations=[" " + r["text"].rsplit(" ", 1)[1]], label=0) for i, r in enumerate(lb)]
for k, v in items.items():
    with open(f"evals/{k}.jsonl", "w") as f:
        for x in v:
            f.write(json.dumps({"id": json.dumps(x["id"]) if isinstance(x["id"], str) else x["id"], "context": x["context"], "continuations": x["continuations"], "label": x["label"]}) + "\n")
    print(k, len(v))
