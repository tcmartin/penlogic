"""Compare the frozen policy with a survival filter against a different KataGo model."""

from pathlib import Path
import json, sys, subprocess
from go19 import choose, coord, gtp, new
from capture_risk import features, predict

LOCAL = json.loads(Path(__file__).with_name("risk.json").read_text())["local"]


def cautious(pos, seen):
    avoid = seen.copy()
    best = None
    least = 1.0
    for _ in range(3):
        p = choose(pos, avoid)
        if p is None:
            break
        child = pos.play_move(p)
        risk = predict(LOCAL, features(child, p))
        if risk < least:
            best, least = p, risk
        if risk < 0.5:
            break
        avoid.add(child.board.tobytes())
    return best


def play(engine, model, out, *opening):
    directory = Path(out)
    directory.mkdir(exist_ok=False)
    print(Path(model).name, *opening, flush=True)
    config = str(Path(__file__).with_name("katago.cfg"))
    for mode, policy in [("base", choose), ("filtered", cautious)]:
        for side in "BW":
            proc = subprocess.Popen(
                [engine, "gtp", "-model", model, "-config", config],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )

            def ask(cmd):
                print(cmd, file=proc.stdin, flush=True)
                line = proc.stdout.readline()
                if not line.startswith("=") or proc.stdout.readline() != "\n":
                    raise RuntimeError((cmd, line))
                return line[1:].strip()

            try:
                for cmd in ["boardsize 19", "clear_board", "komi 7.5"]:
                    ask(cmd)
                pos = new()
                seen = {pos.board.tobytes()}
                with (directory / (mode + "-" + side + ".txt")).open("w") as file:
                    for i in range(600):
                        c = "BW"[i % 2]
                        if i<len(opening):
                            p=coord(opening[i])
                            ask("play " + c + " " + gtp(p))
                        elif c == side:
                            p = policy(pos, seen)
                            ask("play " + c + " " + gtp(p))
                        else:
                            p = coord(ask("genmove " + c))
                        pos = pos.play_move(p)
                        seen.add(pos.board.tobytes())
                        print(c, gtp(p), file=file, flush=True)
                        if pos.is_game_over():
                            break
                    else:
                        raise RuntimeError("move cap")
                print(
                    mode,
                    side,
                    "moves",
                    pos.n,
                    "captures B W",
                    pos.caps,
                    "PenLogic raw area margin",
                    pos.score() * (1 if side == "B" else -1),
                    flush=True,
                )
                ask("quit")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=10)


if __name__ == "__main__":
    play(*sys.argv[1:])
