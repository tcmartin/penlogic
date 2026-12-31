"""Interactive agent. The only observations are pixels, legal actions and public progress."""

import numpy as np
from horizon import Planner


def key(frame, level):
    # Avoid treating an edge progress bar as a new room on every move.
    return level, frame[3:-3, 2:-2].tobytes()


def targets(f):
    # Centroids of connected regions, projected back onto the visible region.
    from scipy.ndimage import label, find_objects

    vals, counts = np.unique(f, return_counts=True)
    items = []
    for color, n in zip(vals, counts):
        if n > f.size * 0.65:
            continue
        ids, _ = label(f == color)
        for i, (ys, xs) in enumerate(find_objects(ids), 1):
            x = (xs.start + xs.stop - 1) // 2
            y = (ys.start + ys.stop - 1) // 2
            area = (ys.stop - ys.start) * (xs.stop - xs.start)
            if ids[y, x] != i:
                yy, xx = np.nonzero(ids[ys, xs] == i)
                d = (xx + xs.start - x) ** 2 + (yy + ys.start - y) ** 2
                j = d.argmin()
                x = int(xx[j]) + xs.start
                y = int(yy[j]) + ys.start
            items.append((abs(area - 30) + int(n) // 10, x, y))
    return [(6, x, y) for _, x, y in sorted(items)[:80]] or [(6, 32, 32)]


def play(env, seed, budget, agent):
    from arcengine import GameAction, GameState

    p = Planner(seed)
    obs = env.reset()
    best = 0
    actions = []
    cache = {}
    for i in range(budget):
        if obs is None:
            raise RuntimeError("missing observation")
        if obs.state == GameState.WIN:
            break
        if obs.state == GameState.GAME_OVER:
            obs = env.reset()
            actions.append((0,))
            continue
        f = np.asarray(obs.frame[-1], dtype=np.uint8)
        s = key(f, obs.levels_completed)
        legal = obs.available_actions
        if not legal:
            raise RuntimeError("missing legal moves")
        if agent:
            options = [(a,) for a in legal if a not in (0, 6)]
            if 6 in legal:
                if s not in cache:
                    cache[s] = targets(f)
                options += cache[s]
            a = p.choose(s, options)
        else:
            a = (p.rng.choice(legal),)
            if a[0] == 6:
                a = (6, p.rng.randrange(f.shape[1]), p.rng.randrange(f.shape[0]))
        nxt = env.step(
            GameAction.from_id(a[0]), data={"x": a[1], "y": a[2]} if a[0] == 6 else {}
        )
        if nxt is None:
            raise RuntimeError("invalid transition")
        actions.append(a)
        best = max(best, nxt.levels_completed)
        if agent:
            done = nxt.state in (GameState.WIN, GameState.GAME_OVER)
            t = (
                None
                if done
                else key(
                    np.asarray(nxt.frame[-1], dtype=np.uint8), nxt.levels_completed
                )
            )
            r = (
                5 * (nxt.levels_completed - obs.levels_completed)
                if nxt.levels_completed > obs.levels_completed
                else (-1 if nxt.state == GameState.GAME_OVER else 0)
            )
            p.observe(s, a, r, t)
        obs = nxt
    return dict(levels=best, won=obs.state == GameState.WIN, actions=actions)
