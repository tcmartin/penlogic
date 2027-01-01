"""Learn how story sentences map onto the story reasoner's four actions, from their frames (structure layer).

    python3 learn_frames.py            writes section FR of tables.txt (then run build_tables.py)

Self-supervised: every story sentence in the training and dev sets whose verb the grammar already knows
(verbs.json: move, take, drop, give) labels its own frame. A frame is keyed by its VerbNet class and the roles
it fills (theme, goal, recipient); a key is kept when it has at least MIN sentences and one action holds at least
PURE of them. As a backoff for verbs VerbNet lacks, the coarse event plus two or more roles is kept when 20 or
more sentences agree 98%. At run time (asks.fr) a sentence whose verb the grammar does not know, or that is not in story
shape at all (passive, converse verbs), is read through these keys; a frame no key covers is a story event
the system cannot read, so story questions refuse.
"""
import glob, json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
MIN, PURE = 2, 0.9


def sentences_of_sets():
    import mixed_train, learn_eval
    turns = [t for c in mixed_train.CASES if learn_eval.split_of(c) == "train" for t in c[1]]
    turns += [t for c in json.load(open(HERE / "dev/dev_cases.json")) if c["split"] == "train" for t in c["turns"]]
    for p in sorted(glob.glob(os.environ.get("DEVSETS", "/tmp/claude-1001/s/092890535642/scratchpad/blind_probes*.json"))):
        turns += [t for c in json.load(open(p)) for t in c[1]]
    return [t for t in turns if isinstance(t, str) and not t.startswith("@tool")]


def keys(f):  # VerbNet class and the roles that decide the action; a frame without a class has no key
    vn = (f.get("vn") or "").split("-")
    r = ",".join(sorted(r for r in f["roles"] if r in ("theme", "goal", "recipient")))
    return (["-".join(vn[:2]) + ":" + r] if vn[0] else []) + ["e:" + f["event"] + ":" + r]


def main():
    import asks, pipeline
    known = json.loads((HERE / "verbs.json").read_text())
    data = []
    for t in sentences_of_sets():
        for s in asks.sentences(t):
            for e in asks.events(s)[0]:
                w = e.split()
                v = next((x.lower() for x in w[1:3] if x.lower() in known), None)
                if not v:  # self-training: the grammar's own neighbour reading of a new verb also labels its frame
                    os.environ["NOE1"] = "1"
                    g = asks.event(e).split()
                    os.environ.pop("NOE1")
                    v = next((x.lower() for x in g[1:3] if x.lower() in known), None)
                if v and not re.search(r"\b(?:and|then)\b", e):
                    data.append((e, known[v]))
    data = list(dict.fromkeys(data))
    print(len(data), "labelled story sentences", Counter(l for _, l in data))
    cnt, ev = defaultdict(Counter), Counter()
    for e, lab in data:
        f = pipeline.st(e)
        if f:
            ev[f["event"]] += 1
            for k in keys(f):
                cnt[k][lab] += 1
    out = []
    for k, c in sorted(cnt.items()):
        lab, n = c.most_common(1)[0]
        if n >= MIN and n >= PURE * sum(c.values()) and (not k.startswith("e:") or n >= 20 and n >= 0.98 * sum(c.values()) and "," in k):
            out.append(f"{k}\t{lab}")
        print(k, dict(c), "KEEP" if out and out[-1].startswith(k + "\t") else "")
    out.append("events\t" + " ".join(e for e, n in ev.items() if n >= 20))
    out.append("conf\t0.5")  # structure-freeze-3 confidence floor: on these sentences no frame below 0.5 was read right  # story events: an unread one refuses
    fq = questions()
    txt = (HERE / "tables.txt").read_text()
    for name, rows in (("FR", out), ("FQ", fq)):
        txt = re.sub(r"\n=" + name + r"\n.*?(?=\n=|\Z)", "", txt, flags=re.S).rstrip("\n") + f"\n={name}\n" + "\n".join(rows) + "\n"
    (HERE / "tables.txt").write_text(txt)
    print(len(out), "keys written")


WH = r"(?i)\b(?:who|whom|what|which|where|how many|how much)\b"


def qkey(f):
    import asks
    return asks.qk(f)


def passed():
    """Turns of cases the grammar answers right: train results (tr_base.json from a learn_eval-style run) and
    earlier dev-round outputs (jsonl with res == pass)."""
    import mixed_train
    R = os.environ.get("RESULTS", "/tmp/claude-1001/s/092890535642/scratchpad")
    ok = json.load(open(R + "/mine/tr_base.json"))
    turns = [t for k, v in ok.items() if v[0] == "pass" for t in mixed_train.CASES[int(k)][1]]
    for p in glob.glob(R + "/pl/b[4-9]-f7.jsonl") + glob.glob(R + "/pl/b9-calc.jsonl") + glob.glob(R + "/mine/dev_story.jsonl") + glob.glob(R + "/mine/devtr_t2.jsonl"):
        turns += [t for l in open(p) for x in [json.loads(l)] if x["res"] == "pass" for t in x["turns"]]
    return [t for t in turns if isinstance(t, str) and not t.startswith("@tool")]


def questions():
    """Questions as templates: each role filler of the question's frame becomes a slot ({theme}); the template
    most answered questions with the same frame key share (at least MIN, PURE of them) is kept. At run time
    (asks.fq) a question the grammar cannot read is rewritten through the template of its frame key: voice,
    converse verbs and embedding fall away, and the grammar reads the canonical wording."""
    import pipeline
    qs = Counter()
    for t in passed():
        for s in re.split(r"(?<=[?.!])\s+", t):
            m = re.search(WH + r"|^\W*(?:is|are|does|do|can)\b", s)
            if s.endswith("?") and m and "," not in s[m.start():]:
                qs[s[m.start():]] += 1
    tab = defaultdict(Counter)
    for q, n in qs.items():
        f = pipeline.st(q)
        k = f and qkey(f)
        if k:
            T = q
            for r, v in f["roles"].items():
                T = T if v.get("wh") or v["text"] not in T else T.replace(v["text"], "{" + r + "}", 1)
            if all("{" + r + "}" in T for r, v in f["roles"].items() if not v.get("wh")):  # every word the role carries comes from the new question
                tab[k][T[0].upper() + T[1:]] += n
    out = []
    for k, c in sorted(tab.items()):
        T, n = c.most_common(1)[0]
        if n >= 3 and n >= PURE * sum(c.values()) and "{" in T and re.match(WH + r"|(?:is|are|does|do|can)\b", T, re.I):
            out.append(f"{k}\t{T}")
    out.append("conf\t0")  # questions: confidence did not predict round-trip agreement (gen_frames.py), the read-back check in asks.fq verifies instead
    print("question templates:", out)
    return out


if __name__ == "__main__":
    main()
