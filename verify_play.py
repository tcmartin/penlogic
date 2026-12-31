"""Verify every Go suggestion without launching KataGo, and compare matched margins."""

from pathlib import Path
from risk_play import choose, cautious, coord, new


def check(path, policy, side, opening):
    pos = new()
    seen = {pos.board.tobytes()}
    for i, line in enumerate(path.read_text().splitlines()):
        c, text = line.split()
        assert c == "BW"[i % 2] and not pos.is_game_over()
        p = coord(text)
        if i < len(opening):
            assert text == opening[i]
        elif c == side:
            assert p == policy(pos, seen), (path, i, text)
        assert pos.is_move_legal(p)
        pos = pos.play_move(p)
        assert p is None or pos.board.tobytes() not in seen
        seen.add(pos.board.tobytes())
    assert pos.is_game_over()
    return pos.score() * (1 if side == "B" else -1)


if __name__ == "__main__":
    gains = []
    for label, opening in [
        ("b6", []),
        ("split", "D4 Q16 Q3 D17".split()),
        ("side", "D16 Q16 D4 Q4".split()),
    ]:
        for side in "BW":
            a, b = [
                check(
                    Path("match-" + label) / (mode + "-" + side + ".txt"),
                    policy,
                    side,
                    opening,
                )
                for mode, policy in [("base", choose), ("filtered", cautious)]
            ]
            print(label, side, a, b, b - a, flush=True)
            gains.append(b - a)
    print(
        "Improved",
        sum(g > 0 for g in gains),
        "of",
        len(gains),
        "mean change",
        sum(gains) / len(gains),
    )
