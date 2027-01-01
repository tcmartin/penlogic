"""Learn a word-rewrite table (learned_words.json) from dev-train by counterfactual replay.

Words the grammar has never seen (texting abbreviations, request verbs, fillers) are mapped onto words
it knows, or dropped. For each unknown word that occurs in three or more dev-train cases (the 150 most frequent), candidates are:
drop it; a grammar word among its model-weight neighbours; a grammar word it abbreviates (its letters
in order: ppl -> people, bday -> birthday); "<word> is" for a fused contraction (whos -> who is).
Each candidate is replayed on the dev-train cases that contain the word, with the rewrites accepted so
far. Reward per case: pass 3, wrong -6, refusal 0. (A shaped reward for refusals, the share of clauses
parsed before the first failure, was tried first: it let through rewrites that only moved the failure
point, such as he -> who and swears -> nothing; so did counting a wrong answer turned into a refusal as a
gain.) A candidate is kept if it adds at least one pass on those cases without adding a wrong
answer, and does not lose a pass on the mixed_train train cases that contain the word.
Only dev-train and the mixed_train train split are read; dev-check, heldout and the check split are not.

    python3 -S learn_words.py [--rounds 2]
"""
import json, os, re, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")
import asks, flow, dev_eval, learn_eval, mixed_train

DEV = [c for c in json.load(open(HERE / "dev/dev_cases.json")) if c["split"] == "train"]
TRN = [dict(turns=c[1], expect=c[2]) for c in mixed_train.CASES if learn_eval.split_of(c) == "train"]
INFO = {}
_run = flow.run


def run(q, *a, **k):
    r = _run(q, *a, **k)
    INFO["n"], INFO["fail"] = len(flow.split_clauses(q)), flow.LAST_FAIL[0]
    return r


flow.run = run


def score(job):
    which, i, words = job
    asks.WORDS.clear(); asks.WORDS.update(words)
    INFO.clear()
    c = (DEV if which == "dev" else TRN)[i]
    res, _ = dev_eval.run_case(c) if which == "dev" else learn_eval.run_case(("", c["turns"], c["expect"]))
    if res != "refuse":
        return res, (3 if res == "pass" else -6)
    f, n = INFO.get("fail") or "", INFO.get("n") or 1
    cl = f.split("': ")[0].strip("'\"")
    k = next((j for j, x in enumerate(flow.split_clauses(INFO.get("q", "")) or []) if cl and cl in x), None)
    return res, 0.0


def users(c):
    return " ".join(t for t in c["turns"] if not t.startswith("@tool")).lower()


VERBS = set(json.loads((HERE / "verbs.json").read_text()))      # verbs the story reasoner knows
TF = Counter(w for c in TRN for w in set(re.findall(r"[a-z#]+", users(c))))


def cands(w, vocab, ns):
    out = [""]
    out += [n for n in ns.get(w, [])[:12] if (n in vocab or n in VERBS) and n != w]
    sub = lambda a, b: (lambda it: all(ch in it for ch in a))(iter(b))
    ab = sorted((v for v in vocab if sub(w, v) and (v[0] == w[0] or len(w) <= 2) and len(v) <= 3 * len(w) + 1 and v != w), key=lambda v: (len(v), -TF[v]))
    out += ab[:8]
    if w.endswith("s") and w[:-1] in vocab:
        out.append(w[:-1] + " is")
    return list(dict.fromkeys(out))


def main():
    import multiprocessing as mp
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 1
    vocab, ns = asks.vocab() | {"and", "you", "are", "your", "is", "the", "of", "in", "on", "one"}, asks.words_known()
    df = Counter(w for c in DEV for w in set(re.findall(r"[a-z#]+", users(c))))
    toks = [w for w, n in df.most_common() if n >= 3 and w not in vocab and TF[w] < 3 and not w.isdigit()][:int(os.environ.get("TOKENS", "150"))]
    words = json.loads((HERE / "learned_words.json").read_text())
    pool = mp.get_context("fork").Pool(int(os.environ.get("JOBS", "1")))
    for rnd in range(rounds):
        for w in toks:
            if w in words:
                continue
            rx = re.compile(r"(?<![\w'])" + re.escape(w) + r"(?![\w'])")
            di = [i for i, c in enumerate(DEV) if rx.search(users(c))]
            cs = cands(w, vocab, ns)
            jobs = [("dev", i, words) for i in di] + [("dev", i, {**words, w: c}) for c in cs for i in di]
            rs = pool.map(score, jobs, chunksize=2)
            base, rest = rs[:len(di)], rs[len(di):]
            b = sum(s for _, s in base)
            bw = sum(r == "wrong" for r, _ in base)
            best = None
            for k, c in enumerate(cs):
                part = rest[k * len(di):(k + 1) * len(di)]
                s, wr = sum(x for _, x in part), sum(r == "wrong" for r, _ in part)
                if sum(r == "pass" for r, _ in part) > sum(r == "pass" for r, _ in base) and wr <= bw and (best is None or s > best[0]):
                    best = (s, c)
            if not best:
                continue
            ti = [i for i, c in enumerate(TRN) if rx.search(users(c))]
            if ti:
                r0 = pool.map(score, [("trn", i, words) for i in ti])
                r1 = pool.map(score, [("trn", i, {**words, w: best[1]}) for i in ti])
                if sum(r == "pass" for r, _ in r1) < sum(r == "pass" for r, _ in r0) or sum(r == "wrong" for r, _ in r1) > sum(r == "wrong" for r, _ in r0):
                    print(f"  {w!r} -> {best[1]!r} rejected by train", flush=True)
                    continue
            words[w] = best[1]
            print(f"{w!r} -> {best[1]!r}  ({len(di)} cases, reward {b:.2f} -> {best[0]:.2f})", flush=True)
            (HERE / "learned_words.json").write_text(json.dumps(words, separators=(",", ":"), sort_keys=True))
    print(len(words), "rewrites")


if __name__ == "__main__":
    main()
