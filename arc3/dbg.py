"""Trace the agent on one DEVELOPMENT game: per-step reason, and a montage of chosen steps."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, guard, viz
from agent import Agent


def main(game, steps, png=None, show=""):
    from arcengine import GameAction, GameState
    a = guard.arcade()
    gid = {g.split("-")[0]: g for g in guard.game_ids(a, "dev")}[game]
    meta = guard.metadata(gid)
    env = a.make(gid, seed=42)
    obs = env.reset()
    import os
    ag = Agent(meta["baseline_actions"], params=json.loads(os.environ.get("ARC3_PARAMS", "{}")))
    keep = set(int(x) for x in show.split(",") if x)
    frames, labels = [], []
    for i in range(steps):
        if obs.state == GameState.WIN:
            break
        act = (0,) if obs.state == GameState.GAME_OVER else ag.act(obs)
        nxt = env.reset() if act[0] == 0 else env.step(GameAction.from_id(act[0]), data={"x": act[1], "y": act[2]} if act[0] == 6 else {})
        ag.observe(obs, act, nxt)
        print(i, act, nxt.levels_completed, nxt.state.name, getattr(ag, "why", ""), "vol", int(ag.vol.sum()))
        ag.why = ""
        if i in keep:
            frames.append(np.asarray(nxt.frame[-1], np.uint8)); labels.append(str(i))
        obs = nxt
    if png and frames:
        viz.montage(frames, labels, cols=4, scale=3, path=png)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None, sys.argv[4] if len(sys.argv) > 4 else "")
