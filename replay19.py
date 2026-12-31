"""Replay both SGFs, checking each move and reporting stones and captures by player."""

import re, sys
from pathlib import Path
from go19 import new, gtp, choose


def replay(file, verify=False):
    text = file.read_text()
    side = file.stem
    result = re.search(r"RE\[([^\]]+)\]", text)[1]
    moves = re.findall(r";([BW])\[([a-s]{2}|)\]", text)
    pos = new()
    seen = {pos.board.tobytes()}
    captures = dict(B=0, W=0)
    record = []
    for i, (c, s) in enumerate(moves):
        assert c == "BW"[i % 2] and not pos.is_game_over()
        p = (ord(s[1]) - 97, ord(s[0]) - 97) if s else None
        if verify and c == side:
            assert p == choose(pos, seen), (i, p)
        assert pos.is_move_legal(p)
        record.append(c + " " + gtp(p))
        before = int((pos.board == -pos.to_play).sum())
        pos = pos.play_move(p)
        captures[c] += before - int((pos.board == pos.to_play).sum())
        assert p is None or pos.board.tobytes() not in seen
        seen.add(pos.board.tobytes())
    assert record == file.with_suffix(".txt").read_text().splitlines()
    assert pos.is_game_over()
    print(
        file,
        "result",
        result,
        "moves",
        len(record),
        "captures",
        captures,
        "remaining B/W",
        int((pos.board == 1).sum()),
        int((pos.board == -1).sum()),
        "raw B-W incl komi",
        pos.score(),
    )


if __name__ == "__main__":
    for side in "BW":
        replay(Path(sys.argv[1]) / (side + ".sgf"), "--verify" in sys.argv)
