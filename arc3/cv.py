"""Game-level cross-validation on the development games.

Each development game belongs to one fold of two (sha256 order). A mechanism listed in
design_log.json counts only on games outside the folds of the games it was designed on: when a
game is played for the unseen-game score, every mechanism whose design games share its fold is
switched off. The main metric is the sum of those levels ("unseen-game levels"). The ordinary
development run (everything on) is reported next to it.

    python cv.py OUT_DIR [--seeds 0,1,2,3,4] [--params JSON] [--only g1,g2] [--log design_log.json]

Writes OUT_DIR/dev_s{seed}/GAME.json and OUT_DIR/cv_s{seed}/GAME.json (a cv game with nothing to
switch off reuses the dev result) and prints a table.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard, run

DEV = guard.DEV


def folds():
    order = sorted(DEV, key=lambda g: hashlib.sha256(("arc3-cv-v1:" + g).encode()).hexdigest())
    return [order[i:i + 2] for i in range(0, len(order), 2)]


def fold_of(game):
    for f in folds():
        if game in f:
            return f
    raise KeyError(game)


def off_params(game, log):
    """Parameter overrides that switch off every mechanism designed on this game's fold."""
    fold = set(fold_of(game))
    out, names = {}, []
    for name, m in log["mechanisms"].items():
        if fold & set(m["games"]):
            out.update(m["params"])
            names.append(name)
    return out, names


def play_one(a, gid, seed, params, dest, memory=None):
    if dest.exists():
        return json.loads(dest.read_text())
    t = time.time()
    r = run.play(a, gid, seed, 5, params=params, memory=json.loads(json.dumps(memory or {})))
    r["seconds"] = round(time.time() - t, 1)
    r.pop("memory", None)
    r["params"] = params
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(r))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--only", default="")
    ap.add_argument("--log", default=str(HERE / "design_log.json"))
    ap.add_argument("--no-cv", action="store_true")
    ap.add_argument("--memory", default="", help="cross-game memory (option weights) to start every game from")
    args = ap.parse_args()
    for f in ["arc3/agent.py", "arc3/patterns.py", "arc3/priors.py", "arc3/run.py", "arc3/design_log.json", "horizon.py"]:
        p = HERE.parent / f
        if p.exists():
            print(f, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
    log = json.loads(Path(args.log).read_text())
    base = json.loads(args.params)
    memory = json.loads(Path(args.memory).read_text()) if args.memory else {}
    if args.memory:
        print("memory", hashlib.sha256(Path(args.memory).read_bytes()).hexdigest()[:16])
    out = Path(args.out)
    a = guard.arcade()
    games = guard.game_ids(a, "dev")
    if args.only:
        keep = set(args.only.split(","))
        games = [g for g in games if g[:4] in keep]
    seeds = [int(s) for s in args.seeds.split(",")]
    dev, cv = {}, {}
    for s in seeds:
        for gid in games:
            g = gid[:4]
            r = play_one(a, gid, s, base, out / f"dev_s{s}" / f"{gid}.json", memory)
            dev[g] = dev.get(g, 0) + r["levels"]
            if args.no_cv:
                continue
            off, names = off_params(g, log)
            if off:
                p = dict(base)
                p.update(off)
                r = play_one(a, gid, s, p, out / f"cv_s{s}" / f"{gid}.json", memory)
            cv[g] = cv.get(g, 0) + r["levels"]
            print(f"seed {s} {g} dev {dev[g]} cv {cv.get(g)} off {names}", flush=True)
    print("folds", folds())
    print(f"{'game':6s} {'dev':>4s} {'unseen':>6s}")
    for g in sorted(dev):
        print(f"{g:6s} {dev[g]:4d} {cv.get(g, 0):6d}")
    print("TOTAL dev", sum(dev.values()), "unseen", sum(cv.values()), "seeds", len(seeds))


if __name__ == "__main__":
    main()
