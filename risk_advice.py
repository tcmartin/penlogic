"""Expose the optional learned filter without changing the baseline policy."""

from go19 import new, coord, gtp, choose
from risk_play import LOCAL, cautious, predict, features


def advise(history):
    pos = new()
    seen = {pos.board.tobytes()}
    for move in history:
        p = coord(move)
        if pos.is_game_over() or not pos.is_move_legal(p):
            raise ValueError(move)
        pos = pos.play_move(p)
        if p is not None and pos.board.tobytes() in seen:
            raise ValueError(move)
        seen.add(pos.board.tobytes())
    if pos.is_game_over():
        return "Game over"
    original = choose(pos, seen)
    if original is None:
        return "pass"
    selected = cautious(pos, seen)

    def explain(p):
        estimate = predict(LOCAL, features(pos.play_move(p), p))
        return f"{gtp(p)} ({estimate:.0%})"

    output = "Try " + explain(selected) + "."
    if selected != original:
        output += " The original choice was " + explain(original) + "."
    return (
        output
        + " Percentages estimate capture risk within 20 moves from one training game."
    )
