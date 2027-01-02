"""Manual inspection of DEVELOPMENT games only (guard refuses held-out games).

    python playtool.py GAME "ACTIONS" [--png out.png] [--show K] [--text] [--diff]

ACTIONS: space-separated; 1..5,7 are simple actions, cX,Y clicks at column X row Y, r is RESET,
and N*TOKEN repeats a token N times (e.g. 5*1).
Replays from a fresh game every time, prints one line per step, and saves the last K frames
(default 8) as a montage.
"""

import argparse, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard, viz

HEX = "0123456789abcdef"


def parse(s):
    out = []
    for tok in s.split():
        n = 1
        if "*" in tok:
            n, tok = tok.split("*")
            n = int(n)
        if tok == "r":
            a = (0,)
        elif tok.startswith("c"):
            x, y = tok[1:].split(",")
            a = (6, int(x), int(y))
        else:
            a = (int(tok),)
        out += [a] * n
    return out


def text(f):
    return "\n".join("".join(HEX[v] for v in row) for row in f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("actions", nargs="?", default="")
    ap.add_argument("--png", default="play.png")
    ap.add_argument("--show", type=int, default=8)
    ap.add_argument("--text", action="store_true", help="print the final frame as hex")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    from arcengine import GameAction

    a = guard.arcade()
    games = {g.split("-")[0]: g for g in guard.game_ids(a, "dev")}
    if args.game not in games:
        raise SystemExit("not a development game")
    env = a.make(games[args.game], seed=42)
    obs = env.reset()
    frames = [np.asarray(obs.frame[-1], np.uint8)]
    labels = ["start"]
    print("legal", obs.available_actions, "levels", obs.levels_completed, "/", obs.win_levels)
    for i, act in enumerate(parse(args.actions)):
        prev = frames[-1]
        if act[0] == 0:
            obs = env.reset()
        else:
            obs = env.step(GameAction.from_id(act[0]), data={"x": act[1], "y": act[2]} if act[0] == 6 else {})
        f = np.asarray(obs.frame[-1], np.uint8)
        d = f != prev
        if not args.quiet:
            box = ""
            if d.any():
                ys, xs = np.nonzero(d)
                box = f"rows {ys.min()}-{ys.max()} cols {xs.min()}-{xs.max()}"
            print(f"{i+1:4d} {act} lvl {obs.levels_completed} {obs.state.name} frames {len(obs.frame)} changed {int(d.sum())} {box}")
        frames.append(f)
        labels.append(f"{i+1}:{act}")
    k = args.show
    viz.montage(frames[-k:], labels[-k:], cols=4, scale=3, path=args.png)
    if args.text:
        print(text(frames[-1]))


if __name__ == "__main__":
    main()
