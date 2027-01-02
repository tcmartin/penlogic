"""Generate verified training wordings for the frame reader: realise each answered question in new wordings,
keep a wording only if the structure layer reads it back to the same frame, and learn frame key -> canonical.

    python3 gen_frames.py            writes dev/frame_pairs.jsonl, realise.json and section FQ of tables.txt

1. Canonical questions: every question sentence in a case the grammar answers right (learn_frames.passed:
   train, earlier dev rounds, dev-train passes). Its frame (nnstruct, structure-freeze-3) gives a key
   (asks.qk) and a template (role fillers replaced by {role} slots).
2. Realiser (realise.py, data in realise.json, all learned from the sets, not written by hand):
   - wrappers: the words that precede a wh-word or a yes/no auxiliary in dev wordings ("could you tell me",
     "i'd like to know"), seen 3 or more times, each used with the question as is and, for "wh aux rest",
     with embedded word order ("wh rest aux");
   - templates: every question template seen in the sets (answered or not) with the same asked role and the
     same other roles, filled with this question's fillers;
   - passive and cleft forms of verb questions, with past participles taken from the English EWT treebank
     (train split): "Who took X?" -> "Who was X taken by?", "By whom was X taken?", "Who is it that took X?".
3. Round trip: a wording is kept when its frame has confidence >= CONF and the same asked role, answer
   word and (role, head) pairs as the canonical question's frame. Kept pairs (wording, canonical) are the
   verified data; their frame keys map to the canonical template (at least 2 distinct canonical questions,
   90% agreement), merged into section FQ.
"""
import json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
CONF = float(os.environ.get("GCONF", "0.5"))
EWT = "/srv/ai/datasets/nlp/ud/UD_English-EWT/en_ewt-ud-train.conllu"
WH = r"(?i)\b(?:who|whom|what|which|where|how many|how much|when)\b"


def sig(f):
    a = f.get("asks") or {}
    return (str(a.get("role")), str(a.get("lat")), tuple(sorted((r, v["head"].lower()) for r, v in f["roles"].items() if not v.get("wh"))))


def template(q, f):
    T = q
    for r, v in f["roles"].items():
        if not v.get("wh") and v["text"] in T:
            T = T.replace(v["text"], "{" + r + "}", 1)
    ok = all("{" + r + "}" in T for r, v in f["roles"].items() if not v.get("wh"))
    return (T[0].upper() + T[1:]) if ok else None


def participles():
    vbn = defaultdict(Counter)
    for line in open(EWT, encoding="utf-8"):
        c = line.split("\t")
        if len(c) > 4 and c[4] == "VBN":
            vbn[c[2].lower()][c[1].lower()] += 1
    return {l: c.most_common(1)[0][0] for l, c in vbn.items()}


def wrappers(sents):
    c = Counter()
    for s in sents:
        m = re.search(WH + r"|\b(?:is|are|does|do|can)\b", s)
        if m and 0 < m.start() and len(s[:m.start()].split()) <= 6:
            p = s[:m.start()].strip().lower()
            if re.search(r"\b(?:tell me|know|work out|find out|figure out|wondering|wonder|check|curious)$", p) and not re.search(r"[\d'\",:]", p):
                c[p] += 1
    return [p for p, n in c.items() if n >= 3]


def embedded(q):
    q = q.rstrip("?").strip()
    low = q[0].lower() + q[1:]
    m = re.match(r"((?:how many|how much|what|which|who|where)(?: \w+)?) (is|are|was|were|does|do|did) (.+)$", low)
    out = [low]
    if m and m.group(2) in ("is", "are", "was", "were"):
        out.append(f"{m.group(1)} {m.group(3)} {m.group(2)}")
    return out


def variants(q, f, bank, W, P):
    out = set()
    for p in W:
        for e in embedded(q):
            out.add((p[0].upper() + p[1:] + " " + e + ("?" if re.search(r"\b(?:can|could|would|do)\s+you\b", p) else ".")))
    a = (f.get("asks") or {}).get("role")
    R = {r: v["text"] for r, v in f["roles"].items() if not v.get("wh")}
    for T in bank.get((a, tuple(sorted(R))), []):
        try:
            out.add(T.format(**R))
        except (KeyError, IndexError):
            pass
    v = P.get(f.get("pred", "").split()[0])
    if v and a == "agent" and "theme" in R:
        out |= {f"Who was {R['theme']} {v} by?", f"By whom was {R['theme']} {v}?"}
    if v and a == "theme" and "agent" in R:
        out.add(f"What was {v} by {R['agent']}?")
    m = re.match(r"(?i)(who|what) (\w+ .+)\?$", q)
    if m and a in ("agent", "theme"):
        out.add(f"{m.group(1).capitalize()} is it that {m.group(2)}?")
    out.discard(q)
    return sorted(out)


CACHE = "/tmp/claude-1001/s/092890535642/scratchpad/mine/st_cache.json"


def main():
    import asks, pipeline, learn_frames as L
    if os.path.exists(CACHE):  # frames already read (the structure layer is deterministic)
        pipeline.SC.update({tuple(k.split("\t", 1)): v for k, v in json.load(open(CACHE)).items()})
    sents = [s for t in L.sentences_of_sets() for s in re.split(r"(?<=[?.!])\s+", t)]
    W, P = wrappers(sents), participles()
    bank = defaultdict(set)
    for s in sents:
        if re.fullmatch(r"[A-Z][^?,;:]{5,60}\.", s):  # statements, for realise(frame, answer)
            f = pipeline.st(s)
            T = f and f.get("confidence", 0) >= 0.5 and template(s, f)
            if T:
                bank["stmt|" + f["pred"] + "|" + ",".join(sorted(f["roles"]))].add(T)
            continue
        m = re.search(WH + r"|^\W*(?:is|are|does|do|can)\b", s)
        if s.endswith("?") and m and "," not in s[m.start():]:
            q = s[m.start():]
            f = pipeline.st(q)
            T = f and template(q, f)
            if T:
                a = (f.get("asks") or {}).get("role")
                bank[(a, tuple(sorted(r for r, v in f["roles"].items() if not v.get("wh"))))].add(T)
                bank[asks.qk(f)].add(T)
    canon = Counter()
    for t in L.passed():
        for s in re.split(r"(?<=[?.!])\s+", t):
            m = re.search(WH + r"|^\W*(?:is|are|does|do|can)\b", s)
            if s.endswith("?") and m and "," not in s[m.start():]:
                canon[s[m.start():]] += 1
    pairs, tab, cal, allp = [], defaultdict(Counter), defaultdict(Counter), []
    for q in canon:
        f = pipeline.st(q)
        T = f and asks.qk(f) and template(q, f)
        if not T:
            continue
        for w in variants(q, f, bank, W, P):
            g = pipeline.st(w)
            if not g:
                continue
            same = sig(g) == sig(f)
            cal[min(int(g.get("confidence", 0) * 10), 9)][same] += 1
            allp.append({"wording": w, "canonical": q, "key": asks.qk(g), "template": T, "same": same, "conf": round(g.get("confidence", 0), 3)})
            if same and g.get("confidence", 0) >= CONF and asks.qk(g):
                pairs.append({"wording": w, "canonical": q, "key": asks.qk(g), "template": T})
                tab[asks.qk(g)][T] += 1
    print(len(canon), "canonical questions,", len(pairs), "verified wordings;", len(W), "wrappers,", len(P), "participles")
    print("round-trip agreement by confidence:", {k / 10: f"{v[True]}/{v[True] + v[False]}" for k, v in sorted(cal.items())})
    with open(HERE / "dev/frame_pairs.jsonl", "w") as fh:
        fh.writelines(json.dumps(p) + "\n" for p in allp)
    json.dump({f"{o}\t{s}": v for (o, s), v in pipeline.SC.items()}, open(CACHE, "w"))
    src = defaultdict(set)
    for p in pairs:
        src[(p["key"], p["template"])].add(p["canonical"])
    out = []
    for k, c in sorted(tab.items()):
        T, n = c.most_common(1)[0]
        if len(src[(k, T)]) >= 2 and n >= 0.9 * sum(c.values()) and re.match(WH + r"|(?:is|are|does|do|can)\b", T, re.I):
            out.append(f"{k}\t{T}")
    json.dump({"wrappers": W, "participles": {k: P[k] for k in sorted(P)}, "templates": {k: sorted(v)[:20] for k, v in bank.items() if isinstance(k, str)}}, open(HERE / "realise.json", "w"))
    txt = (HERE / "tables.txt").read_text()
    have = re.search(r"\n=FQ\n(.*?)(?=\n=|\Z)", txt, re.S).group(1).split("\n")
    keys = {l.split("\t")[0] for l in have if l}
    rows = [l for l in have if l] + [r for r in out if r.split("\t")[0] not in keys]
    txt = re.sub(r"\n=FQ\n.*?(?=\n=|\Z)", "", txt, flags=re.S).rstrip("\n") + "\n=FQ\n" + "\n".join(rows) + "\n"
    (HERE / "tables.txt").write_text(txt)
    print(len(out), "keys from verified wordings,", len(rows) - len(have), "new:", [r for r in out if r.split("\t")[0] not in keys])


if __name__ == "__main__":
    main()
