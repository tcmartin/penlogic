"""Test whether relations can be read from input embeddings by vector offsets.

For each relation, a few seed pairs define the average offset b - a. For every held-out
query a, the prediction is the nearest token to a + offset (excluding a). The answer key
below is only used to measure accuracy; extracted tables come from the embeddings alone.
"""
import json, re, sys, time
from pathlib import Path
import numpy as np, gguf

MODELS = {
    "qwen3.5-0.8b": "/home/trevor/Projects/Research/no-neural-bbh/gguf/qwen3.5-0.8b-bf16.gguf",
    "qwen3.8-27b": "/srv/ai/models/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",
    "qwen4-35b-a3b": next(Path("/srv/ai/models/qwen4-35b-a3b/UD-IQ4_XS").glob("*00001*.gguf")),
}
REL = {
 "capital": [("France","Paris"),("Japan","Tokyo"),("Italy","Rome"),("Germany","Berlin"),("Spain","Madrid"),("Russia","Moscow"),("Egypt","Cairo"),("Greece","Athens"),("Kenya","Nairobi"),("Peru","Lima"),("Norway","Oslo"),("Sweden","Stockholm"),("Poland","Warsaw"),("Austria","Vienna"),("Ireland","Dublin"),("Portugal","Lisbon"),("Cuba","Havana"),("Thailand","Bangkok"),("Iran","Tehran"),("Iraq","Baghdad"),("Chile","Santiago"),("Argentina","Buenos"),("Finland","Helsinki"),("Denmark","Copenhagen"),("Hungary","Budapest"),("Belgium","Brussels"),("Ukraine","Kyiv"),("Turkey","Ankara"),("Canada","Ottawa"),("Australia","Canberra"),("China","Beijing"),("India","Delhi"),("Vietnam","Hanoi"),("Mexico","Mexico"),("Colombia","Bogota"),("Venezuela","Caracas"),("Afghanistan","Kabul"),("Syria","Damascus"),("Lebanon","Beirut"),("Nepal","Kathmandu")],
 "language": [("France","French"),("Germany","German"),("Spain","Spanish"),("Italy","Italian"),("Japan","Japanese"),("China","Chinese"),("Russia","Russian"),("Brazil","Portuguese"),("Portugal","Portuguese"),("Greece","Greek"),("Poland","Polish"),("Sweden","Swedish"),("Norway","Norwegian"),("Finland","Finnish"),("Turkey","Turkish"),("Korea","Korean"),("Netherlands","Dutch"),("Israel","Hebrew"),("Iran","Persian"),("Mexico","Spanish"),("Egypt","Arabic"),("Hungary","Hungarian"),("Denmark","Danish"),("Thailand","Thai"),("Vietnam","Vietnamese"),("Ukraine","Ukrainian")],
 "plural": [("cat","cats"),("dog","dogs"),("child","children"),("mouse","mice"),("box","boxes"),("city","cities"),("man","men"),("foot","feet"),("tooth","teeth"),("leaf","leaves"),("knife","knives"),("person","people"),("woman","women"),("goose","geese"),("baby","babies"),("bus","buses"),("party","parties"),("wolf","wolves"),("country","countries"),("church","churches")],
 "past": [("walk","walked"),("go","went"),("eat","ate"),("run","ran"),("see","saw"),("take","took"),("give","gave"),("write","wrote"),("sing","sang"),("swim","swam"),("buy","bought"),("think","thought"),("bring","brought"),("teach","taught"),("drive","drove"),("speak","spoke"),("fly","flew"),("break","broke"),("choose","chose"),("forget","forgot"),("play","played"),("jump","jumped"),("catch","caught"),("fall","fell")],
 "opposite": [("hot","cold"),("big","small"),("fast","slow"),("happy","sad"),("good","bad"),("old","new"),("up","down"),("light","dark"),("rich","poor"),("strong","weak"),("early","late"),("open","closed"),("hard","soft"),("high","low"),("full","empty"),("wet","dry"),("long","short"),("heavy","light"),("loud","quiet"),("young","old"),("true","false"),("inside","outside"),("win","lose"),("buy","sell")],
}


def load(path, want, tensor="token_embd.weight"):
    r = gguf.GGUFReader(path)
    f = r.fields["tokenizer.ggml.tokens"]
    toks = [bytes(f.parts[k]).decode("utf8", "replace") for k in f.data]
    vocab = {}
    for i, t in enumerate(toks):
        if t.startswith("Ġ") and re.fullmatch(r"[A-Za-z]{2,}", t[1:]) and t[1:] not in vocab:
            vocab[t[1:]] = i
    words = sorted(vocab)
    T = next(t for t in r.tensors if t.name == tensor)
    E = np.asarray(gguf.dequantize(T.data[[vocab[w] for w in words]], T.tensor_type), dtype=np.float32)
    E -= E.mean(0)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    return words, {w: i for i, w in enumerate(words)}, E


def solve(words, idx, E, seeds, query, k=1):
    off = np.mean([E[idx[b]] - E[idx[a]] for a, b in seeds if a in idx and b in idx], axis=0)
    v = E[idx[query]] + off
    s = E @ v
    s[idx[query]] = -9
    for a, b in seeds:
        if b in idx and a != query:
            pass
    top = np.argpartition(-s, 10)[:10]
    return [words[j] for j in top[np.argsort(-s[top])]][:k]


SOURCES = [("qwen3.5-0.8b", "token_embd.weight"), ("qwen3.8-27b", "output.weight"), ("qwen4-35b-a3b", "output.weight")]

if __name__ == "__main__":
    report = {}
    mats = {}
    for name, tensor in SOURCES:
        path = MODELS[name]
        name = name + ":" + tensor.split(".")[0]
        t0 = time.time()
        words, idx, E = load(path, None, tensor)
        mats[name] = (words, idx, E)
        report[name] = {}
        for rel, pairs in REL.items():
            pairs = [(a, b) for a, b in pairs if a in idx and b in idx]
            hit = 0
            for i, (a, b) in enumerate(pairs):
                seeds = [p for j, p in enumerate(pairs) if j != i][:8]
                pred = solve(words, idx, E, seeds, a)
                hit += pred[0].lower() == b.lower()
            report[name][rel] = [hit, len(pairs)]
        print(name, len(words), "words", round(time.time() - t0), "s", report[name], flush=True)
    # Ensemble: sum of offset-similarity scores over the shared vocabulary.
    shared = sorted(set.intersection(*[set(w) for w, _, _ in mats.values()]))
    report["ensemble"] = {}
    for rel, pairs in REL.items():
        pairs = [(a, b) for a, b in pairs if a in shared and b in shared]
        hit = 0
        for i, (a, b) in enumerate(pairs):
            seeds = [p for j, p in enumerate(pairs) if j != i][:8]
            tot = None
            for words, idx, E in mats.values():
                rows = np.array([idx[w] for w in shared])
                off = np.mean([E[idx[y]] - E[idx[x]] for x, y in seeds], axis=0)
                sc = E[rows] @ (E[idx[a]] + off)
                tot = sc if tot is None else tot + sc
            tot[shared.index(a)] = -9
            hit += shared[int(np.argmax(tot))].lower() == b.lower()
        report["ensemble"][rel] = [hit, len(pairs)]
    print("ensemble", report["ensemble"], flush=True)
    Path("relations.json").write_text(json.dumps(report, indent=1))
