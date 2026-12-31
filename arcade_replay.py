"""Score immutable action logs in fresh, independent local scorecards."""

import logging, sys, json, hashlib
from pathlib import Path
from arc_agi import Arcade, OperationMode
from arcengine import GameAction, GameState


def replay(root):
    logging.disable(logging.CRITICAL)
    arcade = Arcade(
        operation_mode=OperationMode.OFFLINE,
        environments_dir=str(root / "environment_files"),
    )
    for policy in [0, 1]:
        card = arcade.open_scorecard()
        h = hashlib.sha256()
        for i in range(25):
            raw = (root / "episodes" / f"{i}-{policy}.json").read_bytes()
            h.update(raw)
            r = json.loads(raw)
            env = arcade.make(r["game"], seed=42, scorecard_id=card)
            obs = env.reset()
            best = 0
            for a in r["actions"]:
                if a[0] == 0:
                    obs = env.reset()
                else:
                    obs = env.step(
                        GameAction.from_id(a[0]),
                        data={"x": a[1], "y": a[2]} if a[0] == 6 else {},
                    )
                assert obs is not None
                best = max(best, obs.levels_completed)
            assert best == r["levels"] and (obs.state == GameState.WIN) == r["won"]
        result = arcade.close_scorecard(card)
        assert result and len(result.environments) == 25
        print(
            policy,
            "episodes",
            h.hexdigest(),
            "local score",
            result.score,
            "levels",
            sum(e.levels_completed for e in result.environments),
            flush=True,
        )


if __name__ == "__main__":
    replay(Path(sys.argv[1]).resolve())
