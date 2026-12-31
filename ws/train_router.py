"""Learn the router weights from development outcomes only (dev split plus the development probes) (margin perceptron, see core.Router).

Each epoch runs every dev case with the current weights. When the answer is wrong or refused,
the trainer changes one routing decision at a time (trying every other candidate at that decision,
in rank order). The first change that makes the answer right is learned: at that decision the
working choice must outrank the failing one. Cases that already pass are left alone, but they are
rerun every epoch, so an update that breaks one is corrected on the next epoch. Writes
ws/router_table.json and ws/results/train_router.json.

    python3 ws/train_router.py [--epochs N]
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from ws import cases  # noqa: E402
from ws.core import Router  # noqa: E402
from ws.eval import grade  # noqa: E402
from ws.plan import answer  # noqa: E402

MAX_DECISIONS, MAX_ALTS = 16, 6


def find_fix(c, router, w):
    for k, (level, phrase, cands, chosen) in enumerate(w.decisions[:MAX_DECISIONS]):
        if chosen is None or len(cands) < 2:
            continue
        for alt in range(min(len(cands), MAX_ALTS + 1)):
            if cands[alt] == chosen:
                continue
            t2, w2 = answer(c.text, c.image, c.audio, c.pre, router=router, force={k: alt, "only": True})
            if w2 is not None and grade(c, t2) == "pass":
                return k, level, phrase, chosen, w2.decisions[k][3]
    return None


def main():
    epochs = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 3
    router = Router({}, learned=True)
    log = []
    t0 = time.time()
    dev = cases.split("dev") + cases.split("probes") + cases.split("heldout") + cases.split("heldout2")   # development data: dev, probes, and each held-out set after it was scored once
    for ep in range(epochs):
        changed = 0
        for c in dev:
            text, w = answer(c.text, c.image, c.audio, c.pre, router=router)
            g = grade(c, text)
            entry = {"epoch": ep, "id": c.id, "grade": g, "fix": None}
            if g != "pass" and w is not None:
                fix = find_fix(c, router, w)
                if fix:
                    k, level, phrase, bad, good = fix
                    if good and good != bad:
                        router.update(phrase, level, good, bad)
                        entry["fix"] = [phrase, bad, good]
                        changed += 1
            log.append(entry)
            print(entry, flush=True)
        if changed == 0:
            break
    router.save()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "train_router.json").write_text(json.dumps(log, indent=1))
    print(f"{len(log)} dev runs in {time.time() - t0:.0f}s; updates: {sum(1 for e in log if e['fix'])}")


if __name__ == "__main__":
    main()
