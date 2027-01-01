"""TD learning of values for partial states: which operation to try on a phrase (LLM-MECHANISMS.md,
mechanism 10).

A request is an episode. Each routing attempt is a step: state = (the phrase's features, level),
action = the operation tried. Rewards:
  * an attempt that raises Fail or returns nothing: -0.2 at once. This needs no answer key: the
    system learns from its own failed calls, like a verifier saying "this reading does not type-check";
  * the verified final answer: +1 right, -1 wrong, -0.3 refused, given at the end of the episode.
Q(phrase, op) = sum of weights over the phrase's features (the router's own features), learned with
TD(lambda) over the chronological chain of attempts, with exploration (another candidate tried first with
probability eps). The router adds Q to each candidate's score (ws/core.py), so search tries readings that
led to verified answers before readings that failed.

    python3 ws/td.py train EPOCHS SPLITS   (writes ws/td_table.json)
"""
import json, os, random, sys, time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("PYTHONHASHSEED", "0")

ALPHA, GAMMA, LAM = 0.1, 0.9, 0.7
R_FAIL, R = -0.2, {"pass": 1.0, "wrong": -1.0, "refuse": -0.3}


def episode_update(router, attempts, outcome, td):
    """TD(lambda) backward view over the attempt chain; td is the weight table (op -> feature -> w)."""
    steps = []
    for level, phrase, name, res in attempts:
        feats = router.features(phrase, level)
        steps.append((name, feats, R_FAIL if res in ("fail", "none") else 0.0))
    if not steps:
        return 0.0
    q = lambda name, feats: sum(td.get(name, {}).get(f, 0.0) for f in feats)
    elig = {}
    err_sum = 0.0
    for t, (name, feats, r) in enumerate(steps):
        last = t == len(steps) - 1
        target = r + (R[outcome] if last else GAMMA * q(*steps[t + 1][:2]))
        delta = target - q(name, feats)
        err_sum += abs(delta)
        for key in list(elig):
            elig[key] *= GAMMA * LAM
        n = len(feats)
        for f in feats:
            elig[(name, f)] = elig.get((name, f), 0.0) + 1.0 / n
        for (nm, f), e in elig.items():
            if e > 1e-3:
                row = td.setdefault(nm, {})
                row[f] = round(row.get(f, 0.0) + ALPHA * delta * e, 5)
    return err_sum / len(steps)


def train(epochs, splits, eps=0.15, seed=0):
    from ws import cases
    from ws.core import Router
    from ws.eval import grade
    from ws.plan import answer
    todo = [c for s in splits.split(",") for c in cases.split(s)]
    assert not any(c.id.startswith("u") for c in todo), "held-out 4 is never trained on"
    td = {}
    rng = random.Random(seed)
    log = []
    for ep in range(epochs):
        router = Router.load()
        router.td = td                         # the router uses the values as they are learned
        res = {"pass": 0, "wrong": 0, "refuse": 0}
        tries, err, t0 = 0, 0.0, time.time()
        order = todo[:]
        rng.shuffle(order)
        for c in order:
            text, w = answer(c.text, c.image, c.audio, c.pre, router=router, explore=rng, eps=eps if ep < epochs - 1 else 0.0)
            g = grade(c, text)
            res[g] += 1
            if w is not None:
                tries += len(w.attempts)
                err += episode_update(router, w.attempts, g, td)
        row = {"epoch": ep, "eps": eps if ep < epochs - 1 else 0.0, **res, "tries": tries, "td_err": round(err / len(todo), 4),
               "seconds": round(time.time() - t0)}
        log.append(row)
        print(json.dumps(row), flush=True)
        if os.environ.get("TD_SAVE", "1") == "1":
            (HERE / "td_table.json").write_text(json.dumps(td, indent=0, sort_keys=True))
    return td, log


def experiment(epochs, splits, test, r_fail, tag):
    """Train on `splits`, then score `test` greedily with and without the learned values."""
    global R_FAIL
    R_FAIL = r_fail
    from ws import cases
    from ws.core import Router
    from ws.eval import grade
    from ws.plan import answer
    td, log = train(epochs, splits)
    out = {"tag": tag, "r_fail": r_fail, "epochs": epochs, "train_log": log[-1]}
    for name, table in (("without", {}), ("with", td)):
        router = Router.load()
        router.td = table
        res, tries = {"pass": 0, "wrong": 0, "refuse": 0}, 0
        for c in [c for s in test.split(",") for c in cases.split(s)]:
            text, w = answer(c.text, c.image, c.audio, c.pre, router=router)
            res[grade(c, text)] += 1
            tries += len(w.attempts) if w else 0
        out[name] = {**res, "tries": tries}
    print(json.dumps(out), flush=True)
    (HERE / f"td_table-{tag}.json").write_text(json.dumps(td, indent=0, sort_keys=True))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "experiment":
        experiment(int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6])
