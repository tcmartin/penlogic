"""Every development tool opens games through here, so held-out games cannot be played by accident."""

import json, logging, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLIT = json.loads((HERE / "split.json").read_text())
DEV = SPLIT["development"]
HELD = SPLIT["held_out"]
ENV_DIR = Path(os.environ.get("ARC3_ENV_DIR", HERE.parent.parent / "blind" / "environment_files"))


def arcade():
    from arc_agi import Arcade, OperationMode

    logging.disable(logging.CRITICAL)
    os.environ.pop("ARC_API_KEY", None)
    return Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(ENV_DIR))


def game_ids(a, which="dev"):
    ids = sorted(g.game_id for g in a.get_environments())
    base = lambda g: g.split("-", 1)[0]
    if which == "dev":
        out = [g for g in ids if base(g) in DEV]
    elif which == "held":
        if os.environ.get("ARC3_HELDOUT_RUN") != "frozen":
            raise SystemExit("held-out games are only run on frozen code by the reviewer")
        out = [g for g in ids if base(g) in HELD]
    else:
        raise ValueError(which)
    return out


def metadata(game_id):
    base, ver = game_id.split("-", 1)
    return json.loads((ENV_DIR / base / ver / "metadata.json").read_text())
