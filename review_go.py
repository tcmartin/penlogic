"""Build a self-contained, offline move review from completed matches."""

from pathlib import Path
import json
from go19 import coord, new
from risk_play import LOCAL, features, predict


def review(path):
    side = path.stem[-1]
    moves = []
    pos = new()
    for i, line in enumerate(path.read_text().splitlines()):
        c, move = line.split()
        assert c == "BW"[i % 2] and not pos.is_game_over()
        p = coord(move)
        prev = pos
        pos = pos.play_move(p)
        removed = [
            int(k) for k in ((prev.board != 0) & (pos.board == 0)).ravel().nonzero()[0]
        ]
        estimate = (
            None
            if c != side or p is None
            else round(100 * predict(LOCAL, features(pos, p)))
        )
        moves.append([move, p[0] * 19 + p[1] if p else -1, removed, estimate])
    assert pos.is_game_over()
    return dict(
        name={"b18": "b18", "b6": "b6", "split": "b6 split", "side": "b6 side"}[
            path.parent.name[6:]
        ]
        + " · "
        + ("original" if "filtered" not in path.name else "filtered")
        + " · PenLogic as "
        + ("Black" if side == "B" else "White"),
        moves=moves,
        margin=pos.score() * (1 if side == "B" else -1),
    )


if __name__ == "__main__":
    games = [
        review(path)
        for key in ["b18", "b6", "split", "side"]
        for path in sorted(Path("match-" + key).glob("*.txt"))
    ]
    assert len(games) == 14
    Path("go-review.html").write_text(
        Path("go-review.in")
        .read_text()
        .replace("GAMES_HERE", json.dumps(games, separators=(",", ":")))
    )
