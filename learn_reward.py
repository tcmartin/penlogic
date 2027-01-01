"""Self-training of phrase -> canonical-phrase mappings with automatic checks as the reward (no labels).

    python3 -S learn_reward.py [rounds]          appends to learned_cues.json, log on stdout

Reward (checks.py): a reading counts as good when PenLogic answers (so it type-checked, executed and agreed
with the other cheap readings) and every value in the request was used. Each round:
1. Check every unlabeled request: paraphrase-family requests from the training part (their answers and twins
   are not read) and the real dev-train and train requests (labels not read).
2. Proposals: phrase pairs aligned between a synthetic request and its plain twin (the twin's answer is not
   used), and, for word n-grams that recur in requests whose reading fails the checks, try canonical phrases in their
   place, the ones whose words are closest in the model-weight neighbour table first. A swap that makes at
   least two sampled readings pass is a candidate; if several canonical phrases pass with different answers,
   the readings disagree and nothing is learned for that n-gram.
3. Replay: over every request containing the n-gram, the mapping must turn at least two failing readings into
   passing ones (positives) and must not make any passing reading fail (negatives). Kept mappings stay for the
   next round, whose failures are different.
After each round the labels are used for measurement only: pass / wrong / refused on held-out families and
the precision of the check (of readings that pass it, how many are right), so a weak check that teaches wrong
mappings shows up.
"""
import json, os, random, re, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")
import spot, dev_eval, learn_eval, mixed_train, checks
from learn_cues import CANON, ngrams, swap, install, text_of, LEARNED, aligned
from pipeline import neighbors

N = int(os.environ.get("N", 900))


def near(g):
    """Canonical phrases ordered by neighbour overlap with the n-gram's words."""
    ns = neighbors()
    bag = lambda ws: {w for x in ws for w in [x] + ns.get(x, [])[:12]}
    a = bag(g.split())
    return sorted((q for q in CANON if q and q not in ("and", "of")), key=lambda q: -len(a & bag(q.split())))  # never learn a deletion


def status(c):
    return checks.check({"turns": c["turns"], "expect": [], "asked": c.get("asked", c["turns"][-1])})[0]


def measure(held):
    tab = Counter()
    for c in held:
        st, text = checks.check(c)
        right = any(dev_eval.has_all(text, a if isinstance(a, list) else [a]) for a in c["expect"])
        tab[st, right] += 1
    ok = tab["ok", True] + tab["ok", False]
    return (f"held-out families: pass {tab['ok', True] + tab['unused', True]}, wrong {tab['ok', False] + tab['unused', False]}, "
            f"refused {tab['refused', True] + tab['refused', False]}; check passed {ok}, precision {tab['ok', True] / max(1, ok):.3f}")


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = random.Random(11)
    fam = json.load(open(HERE / "dev/families.json"))
    held = rng.sample([c for c in fam if c["held"]], min(400, sum(c["held"] for c in fam)))
    pool = [{"turns": c["turns"], "twin": c["twin"]} for c in fam if not c["held"]]
    pool += [{"turns": c["turns"]} for c in json.load(open(HERE / "dev/dev_cases.json")) if c["split"] == "train"]
    pool += [{"turns": c[1]} for c in mixed_train.CASES if learn_eval.split_of(c) == "train"]
    learned = json.loads(LEARNED.read_text()) if LEARNED.exists() else []
    for p, q in learned:
        install(p, q)
    print("round 0:", measure(held), flush=True)
    for r in range(1, rounds + 1):
        t0 = time.time()
        cases = rng.sample(pool, min(N, len(pool)))
        st = [status(c) for c in cases]
        bad = [c for c, s in zip(cases, st) if s != "ok"]
        grams = Counter(g for c in bad for g in ngrams(c))
        print(f"round {r}: {len(cases)} requests, checks {dict(Counter(st))} ({time.time() - t0:.0f}s)", flush=True)
        tried = pos = neg = 0
        props = Counter(pq for c in bad if "twin" in c for pq in set(aligned(c)))
        props = [(p, q) for (p, q), k in props.most_common() if k >= 2 and q and re.search(r"[a-z]{3}", p) and not re.search(r"[^a-z\s'-]", p + q)][:40]
        for p, q in props:   # proposals from paraphrase pairs; the checks alone decide
            if any(p in x or x in p for x, _ in learned):
                continue
            rx = re.compile(r"\b" + re.escape(p) + r"\b")
            touched = [(c, s) for c, s in zip(cases, st) if rx.search(text_of(c))]
            install(p, q)
            after = [status(c) for c, _ in touched]
            gain = sum(a == "ok" and s != "ok" for (c, s), a in zip(touched, after))
            loss = sum(a != "ok" and s == "ok" for (c, s), a in zip(touched, after))
            keep = gain >= 2 and loss == 0
            print(f"  pair {p!r} -> {q!r}: {len(touched)} requests, {gain} readings now pass, {loss} now fail: {'kept' if keep else 'rejected'}", flush=True)
            if keep:
                learned.append([p, q])
                pos += gain
                LEARNED.write_text(json.dumps(learned, separators=(",", ":")))
            else:
                neg += loss
                spot.REWRITE.pop(0)
        for g, k in grams.most_common():
            if k < 3 or tried >= 40:
                break
            if any(g in p or p in g for p, _ in learned):
                continue
            tried += 1
            sample = [c for c in bad if g in ngrams(c)][:4]
            passing = {}
            for q in near(g)[:8]:
                got = [checks.check(dict(swap(c, g, q), expect=[])) for c in sample]
                if sum(st == "ok" for st, _ in got) >= 2:
                    passing[q] = tuple(t for _, t in got)
            if len({a for a in passing.values()}) != 1:
                if len(passing) > 1:
                    print(f"  {g!r}: {len(passing)} canonical phrases pass the checks with different answers: refused", flush=True)
                continue  # no reading, or readings that disagree: the mapping is not learned
            q = min(passing, key=lambda x: near(g).index(x))
            rx = re.compile(r"\b" + re.escape(g) + r"\b")
            touched = [(c, s) for c, s in zip(cases, st) if rx.search(text_of(c))]
            install(g, q)
            after = [status(c) for c, _ in touched]
            gain = sum(a == "ok" and s != "ok" for (c, s), a in zip(touched, after))
            loss = sum(a != "ok" and s == "ok" for (c, s), a in zip(touched, after))
            keep = gain >= 2 and loss == 0
            print(f"  {g!r} -> {q!r}: {len(touched)} requests, {gain} readings now pass, {loss} now fail: {'kept' if keep else 'rejected'}", flush=True)
            if keep:
                learned.append([g, q])
                pos += gain
                LEARNED.write_text(json.dumps(learned, separators=(",", ":")))
            else:
                neg += loss
                spot.REWRITE.pop(0)
        print(f"round {r} done: {len(learned)} mappings, {pos} positive readings, {neg} negative ({time.time() - t0:.0f}s)", flush=True)
        print(f"round {r}:", measure(held), flush=True)


if __name__ == "__main__":
    main()
