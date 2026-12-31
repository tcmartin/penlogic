"""19x19 Go policy and CPU KataGo GTP match runner. No opponent queries for move selection."""

from pathlib import Path
import subprocess, time, sys
from pettingzoo.classic import go_v5
from pettingzoo.classic.go import go_base as go

COLS = "ABCDEFGHJKLMNOPQRST"


def gtp(point):
    return "pass" if point is None else COLS[point[1]] + str(19 - point[0])


def coord(s):
    if s.lower() == "pass":
        return None
    if not 1 <= int(s[1:]) <= 19:
        raise ValueError(s)
    return 19 - int(s[1:]), COLS.index(s[0].upper())


def new():
    env = go_v5.raw_env(board_size=19, komi=7.5)
    env.reset()
    return env._go


def choose(pos, seen):
    us = pos.to_play
    tracker = pos.lib_tracker
    candidates = []
    for i, allowed in enumerate(pos.all_legal_moves()[:-1]):
        if not allowed:
            continue
        p = divmod(i, 19)
        if go.is_eyeish(pos.board, p) == us:
            continue
        neighbors = go.NEIGHBORS[p]
        groups = [
            tracker.groups[k]
            for k in {tracker.group_index[t] for t in neighbors}
            if k != -1
        ]
        ours = [g for g in groups if g.color == us]
        theirs = [g for g in groups if g.color != us]
        capture = sum(len(g.stones) for g in theirs if len(g.liberties) == 1)
        save = sum(len(g.stones) for g in ours if len(g.liberties) == 1)
        libs = {q for q in neighbors if not pos.board[q]}
        for g in ours:
            libs.update(g.liberties)
        libs.discard(p)
        if len(libs) < 2 and not capture:
            continue
        y, x = p
        margin = min(y, x, 18 - x, 18 - y)
        nearby = pos.board[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
        vacant = not nearby.any()
        score = (
            50 * capture
            + 30 * save
            + sum(6 + min(len(g.stones), 6) for g in theirs if len(g.liberties) == 2)
        )
        score += 5 * (len(ours) > 1) + 4 * (len(theirs) > 1) + 3 * bool(ours and theirs)
        score += 2 * sum(len(g.liberties) == 2 for g in ours)
        score += (10 if vacant else 1) * (margin in (2, 3)) + (
            6 if vacant and y in (3, 15) and x in (3, 15) else 0
        )
        score += (
            2 * vacant + int(bool(theirs)) - 0.6 * (margin == 0) - 3 * (len(libs) == 2)
        )
        if not capture and not save and not (nearby == -us).any() and pos.n > 150:
            continue
        if score > 0:
            candidates.append((score, p))
    for _, p in sorted(candidates, reverse=True):
        if pos.play_move(p).board.tobytes() not in seen:
            return p
    return None


def suggest(history):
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
    return "Game over" if pos.is_game_over() else gtp(choose(pos, seen))


def run(engine, model, out):
    path = Path(out)
    path.mkdir(exist_ok=False)
    cfg = Path(__file__).with_name("katago.cfg")
    proc = subprocess.Popen(
        [engine, "gtp", "-model", model, "-config", str(cfg)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    def ask(cmd):
        print(cmd, file=proc.stdin, flush=True)
        line = proc.stdout.readline()
        if not line.startswith("="):
            raise RuntimeError((cmd, line))
        while True:
            end = proc.stdout.readline()
            if not end:
                raise EOFError()
            if not end.strip():
                break
        return line[1:].strip()

    try:
        print(ask("name"), ask("version"), Path(model).name, flush=True)
        for side in ["B", "W"]:
            for cmd in ["boardsize 19", "clear_board", "komi 7.5"]:
                ask(cmd)
            pos = new()
            seen = {pos.board.tobytes()}
            game = [
                "(;GM[1]FF[4]SZ[19]KM[7.5]RU[Chinese]PB[%s]PW[%s]"
                % tuple("PenLogic" if c == side else "KataGo" for c in "BW")
            ]
            started = time.monotonic()
            with (path / (side + ".txt")).open("w") as log:
                for i in range(600):
                    c = "BW"[i % 2]
                    if side == c:
                        p = choose(pos, seen)
                        ask("play " + c + " " + gtp(p))
                    else:
                        p = coord(ask("genmove " + c))
                    pos = pos.play_move(p)
                    seen.add(pos.board.tobytes())
                    print(c, gtp(p), file=log, flush=True)
                    game.append(
                        ";"
                        + c
                        + "["
                        + ("" if p is None else chr(97 + p[1]) + chr(97 + p[0]))
                        + "]"
                    )
                    if pos.is_game_over():
                        break
                else:
                    raise RuntimeError("move cap")
            result = ask("final_score")
            game[0] += "RE[" + result + "]"
            (path / (side + ".sgf")).write_text("".join(game) + ")\n")
            print(
                "PenLogic",
                side,
                "moves",
                pos.n,
                "KataGo final_score",
                result,
                "raw area",
                pos.score(),
                "seconds",
                round(time.monotonic() - started, 1),
                flush=True,
            )
        ask("quit")
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    run(*sys.argv[1:])
