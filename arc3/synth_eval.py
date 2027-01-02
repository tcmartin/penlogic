"""Play the agent on synthetic games (synth.py) under the usual 5x budget.

    python synth_eval.py OUT.jsonl [--families maze,push] [--n 20] [--seed0 0] [--params JSON]
                         [--workers 2] [--memory MEM.json] [--learn MEM_OUT.json]

Prints levels per family. Game seeds: seed0 + i for i < n, the same for every family, so two
runs with different parameters play exactly the same games. With --learn, colour-free option
weights learned in each game are averaged into a shared memory (cross-game self-training).
"""
import argparse, json, sys, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def play_synth(args):
    family, seed, params, memory, mult = args
    import synth, synth4
    from agent import Agent
    from arcengine import GameState
    g = synth4.Game4(family, seed) if family in synth4.FAMILIES4 else synth.SynthGame(family, seed)
    obs = g.obs()
    agent = Agent(g.baselines, seed=seed, params=params, memory=json.loads(json.dumps(memory or {})))
    level, cur, used, total = 0, 0, [], 0
    while True:
        if obs.state == GameState.WIN or level >= g.nlev or cur >= mult * g.baselines[level]:
            break
        act = (0,) if obs.state == GameState.GAME_OVER else agent.act(obs)
        nxt = g.reset() if act[0] == 0 else g.step(act[0], *(act[1:] if act[0] == 6 else ()))
        agent.observe(obs, act, nxt)
        cur += 1
        total += 1
        if nxt.levels_completed > level:
            used.append(cur)
            cur, level = 0, nxt.levels_completed
        obs = nxt
    agent.finish(obs.state == GameState.WIN)
    w = {k: v for k, v in agent.mem.get("w", {}).items() if not k.startswith(("('tc'", "('cc'", "('fc'", "('dc'"))}
    return dict(family=family, seed=seed, levels=level, total=g.nlev, won=obs.state == GameState.WIN,
                used=used, baselines=g.baselines, actions=total, why=agent.why_counts, w=w,
                contacts=agent.mem.get("contacts", []), rules=agent.mem.get("rules", []))


def main():
    import synth
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--families", default=",".join(synth.FAMILIES))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mult", type=float, default=5)
    ap.add_argument("--memory", default="")
    ap.add_argument("--learn", default="")
    ap.add_argument("--contacts-out", default="", help="fit contact values (ridge) and write them here")
    ap.add_argument("--rules-out", default="", help="write the cross-game prior over first-contact outcomes")
    args = ap.parse_args()
    params = json.loads(args.params)
    memory = json.loads(Path(args.memory).read_text()) if args.memory else {}
    jobs = [(f, args.seed0 + i, params, memory, args.mult) for i in range(args.n) for f in args.families.split(",")]
    t = time.time()
    rows = []
    with Pool(args.workers) as pool, open(args.out, "w") as fo:
        for r in pool.imap_unordered(play_synth, jobs):
            rows.append(r)
            fo.write(json.dumps({k: v for k, v in r.items() if k not in ("w", "contacts", "rules")}) + "\n")
            fo.flush()
    if args.contacts_out:
        import numpy as np
        X = np.array([x for r in rows for x, g in r["contacts"]], float)
        G = np.array([g for r in rows for x, g in r["contacts"]], float)
        if len(X):
            w = np.linalg.solve(X.T @ X + 1.0 * np.eye(X.shape[1]), X.T @ G)
            names = ["rank0", "rank1", "rank2", "rank3", "n1", "n2", "n3", "small", "avatar_colour", "untouched", "bias"]
            Path(args.contacts_out).write_text(json.dumps(dict(features=names, w=[round(float(v), 4) for v in w],
                                                          samples=len(X), games=len(rows)), indent=1))
            print("contact values", dict(zip(names, [round(float(v), 3) for v in w])), "samples", len(X))
    if args.rules_out:
        prior = defaultdict(lambda: defaultdict(int))
        for r in rows:
            for x, out in r["rules"]:
                prior[json.dumps(list(x))][out] += 1
        Path(args.rules_out).write_text(json.dumps(dict(prior={k: dict(v) for k, v in prior.items()},
                                                        games=len(rows)), indent=1))
        print("rule prior", {k: dict(v) for k, v in prior.items()})
    if args.learn:
        acc = defaultdict(list)
        for r in rows:
            for k, v in r["w"].items():
                acc[k].append(v)
        # Features never used in a game keep the prior 0.5 there.
        n = len(rows)
        w = {k: (sum(v) + 0.5 * (n - len(v))) / n for k, v in acc.items()}
        Path(args.learn).write_text(json.dumps({"w": w}, indent=0, sort_keys=True))
    fam = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        a = fam[r["family"]]
        a[0] += r["levels"]
        a[1] += r["total"]
        a[2] += r["won"]
        a[3] += 1
    for f in args.families.split(","):
        a = fam[f]
        print(f"{f:8s} levels {a[0]:4d}/{a[1]:4d} wins {a[2]:3d}/{a[3]:3d}")
    print("TOTAL levels", sum(a[0] for a in fam.values()), "of", sum(a[1] for a in fam.values()),
          "wins", sum(a[2] for a in fam.values()), "games", len(rows), "seconds", round(time.time() - t))


if __name__ == "__main__":
    main()
