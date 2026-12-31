from pathlib import Path
import json, sys, logging, hashlib
from arc_agi import Arcade, OperationMode
from pixels import play


def run(root):
    logging.disable(logging.CRITICAL)
    for f in ["horizon.py", "pixels.py", "blind_arcade.py"]:
        print(f, hashlib.sha256(Path(f).read_bytes()).hexdigest())
    arcade = Arcade(
        operation_mode=OperationMode.OFFLINE,
        environments_dir=str(root / "environment_files"),
    )
    games = sorted(g.game_id for g in arcade.get_environments())
    assert len(games) == 25
    out = root / "episodes"
    out.mkdir(exist_ok=True)
    for i, g in enumerate(games):
        for policy in (0, 1):
            dest = out / f"{i}-{policy}.json"
            if dest.exists():
                assert json.loads(dest.read_text())["game"] == g
                continue
            env = arcade.make(g, seed=42)
            if env is None:
                raise RuntimeError("failed launch")
            result = play(env, 9421 + i, 256, policy)
            with dest.open("x") as w:
                json.dump(dict(game=g, **result), w)
        print("paired", i + 1, flush=True)
    for policy in (0, 1):
        rows = [
            json.loads((out / f"{i}-{policy}.json").read_text())
            for i in range(len(games))
        ]
        print(
            "policy",
            policy,
            "games",
            len(rows),
            "actions",
            sum(len(r["actions"]) for r in rows),
            "games with progress",
            sum(r["levels"] > 0 for r in rows),
            "levels",
            sum(r["levels"] for r in rows),
            "wins",
            sum(r["won"] for r in rows),
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
