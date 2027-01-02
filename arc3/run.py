"""Play ARC-AGI-3 games under the official-style action budget and report levels, wins and score.

Budget: each level gets 5 x its human baseline in actions, counting resets and actions spent on
earlier failed attempts. When a level's budget runs out the game ends, as in the published
evaluation. Development runs only touch games listed as development in split.json.

    python run.py OUT_DIR [--games dev|held] [--only ar25,ls20] [--mult 5] [--seed 0]
"""

import argparse, json, sys, time, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard


COLOUR_FEATURES = ("('tc'", "('cc'", "('fc'")


def level_score(baseline, used):
    return min(1.15, (baseline / used) ** 2) if used else 0.0


def game_score(baselines, used_per_level, cleared):
    w = list(range(1, len(baselines) + 1))
    total = sum(wi * (level_score(b, u) if i < cleared else 0.0)
                for i, (wi, b, u) in enumerate(zip(w, baselines, used_per_level + [0] * len(baselines))))
    cap = sum(w[:cleared]) / sum(w)
    return min(total / sum(w), cap)


def play(a, game_id, seed, mult, params=None, memory=None, trace=False):
    from arcengine import GameAction, GameState
    from agent import Agent

    meta = guard.metadata(game_id)
    baselines = meta["baseline_actions"]
    env = a.make(game_id, seed=42)
    obs = env.reset()
    agent = Agent(baselines, seed=seed, params=params, memory=memory)
    used, cur, actions = [], 0, []
    level = obs.levels_completed
    frames = [] if trace else None
    while True:
        if obs.state == GameState.WIN:
            break
        if level >= len(baselines):
            break
        if cur >= mult * baselines[level]:
            break
        if obs.state == GameState.GAME_OVER:
            act = (0,)
        else:
            act = agent.act(obs)
        if act[0] == 0:
            nxt = env.reset()
        else:
            nxt = env.step(GameAction.from_id(act[0]), data={"x": act[1], "y": act[2]} if act[0] == 6 else {})
        if nxt is None:
            raise RuntimeError("missing observation")
        agent.observe(obs, act, nxt)
        if trace:
            frames.append((act, nxt.levels_completed, str(nxt.state)))
        actions.append(list(act))
        cur += 1
        if nxt.levels_completed > level:
            used.append(cur)
            cur = 0
            level = nxt.levels_completed
        obs = nxt
    won = obs.state == GameState.WIN
    agent.finish(won)
    return dict(game=game_id, levels=level, won=won, total_levels=len(baselines),
                used=used, last_level_actions=cur, actions=actions,
                score=game_score(baselines, used, level),
                memory=agent.export_memory() if hasattr(agent, "export_memory") else None,
                why=getattr(agent, "why_counts", None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--games", default="dev")
    ap.add_argument("--only", default="")
    ap.add_argument("--mult", type=float, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--params", default="{}", help="JSON overrides for agent parameters")
    ap.add_argument("--memory", default="", help="JSON memory to load (read-only unless --learn)")
    ap.add_argument("--learn", default="", help="write the updated memory here after all games")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in ["arc3/agent.py", "arc3/patterns.py", "arc3/priors.py", "arc3/learned_targets.json", "arc3/run.py", "arc3/guard.py", "arc3/split.json", "horizon.py"]:
        print(f, hashlib.sha256((HERE.parent / f).read_bytes()).hexdigest()[:16])
    a = guard.arcade()
    games = guard.game_ids(a, args.games)
    if args.only:
        keep = set(args.only.split(","))
        games = [g for g in games if g.split("-")[0] in keep]
    memory = json.loads(Path(args.memory).read_text()) if args.memory else {}
    if args.memory:
        print("memory", hashlib.sha256(Path(args.memory).read_bytes()).hexdigest()[:16])
    rows = []
    for g in games:
        dest = out / f"{g}.json"
        if dest.exists():
            r = json.loads(dest.read_text())
        else:
            t = time.time()
            game_mem = json.loads(json.dumps(memory))
            r = play(a, g, args.seed, args.mult, params=json.loads(args.params), memory=game_mem)
            if args.learn:
                # Carry only colour-free features across games; colours mean different things
                # in different games, so those weights stay inside the game that learned them.
                for k, v in game_mem.get("w", {}).items():
                    if not k.startswith(COLOUR_FEATURES):
                        memory.setdefault("w", {})[k] = v
            r["seconds"] = round(time.time() - t, 1)
            r.pop("memory", None)
            dest.write_text(json.dumps(r))
        rows.append(r)
        print(f"{g[:4]} levels {r['levels']}/{r['total_levels']} won {int(r['won'])} "
              f"score {r['score']:.3f} used {r['used']} stuck_at {r['last_level_actions']}", flush=True)
    if args.learn:
        Path(args.learn).write_text(json.dumps(memory, indent=0, sort_keys=True))
    print("SUMMARY games", len(rows), "games with a level", sum(r["levels"] > 0 for r in rows),
          "levels", sum(r["levels"] for r in rows), "of", sum(r["total_levels"] for r in rows),
          "wins", sum(r["won"] for r in rows),
          "mean score", round(sum(r["score"] for r in rows) / max(1, len(rows)), 4))


if __name__ == "__main__":
    main()
