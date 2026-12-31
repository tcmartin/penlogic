"""Explicit chat commands. Never run user code or accept filesystem paths."""

import json, threading

# PettingZoo changes module-level board geometry on initialization.
_go_lock = threading.Lock()


def command(text):
    name, _, arg = text.strip().partition(" ")
    try:
        if name in ("/infer", "/ask"):
            from exact_memory import chat_reply

            return chat_reply(name, json.loads(arg))
        if name in ("/grid", "/choice", "/boxes"):
            from reasoning import request

            try:
                return request(name, arg)
            except ImportError:
                return "Install requirements-blind.txt to use this command."
        if name == "/python":
            from strategy import solve

            return (
                solve(json.loads(arg)) or "No program found within the search budget."
            )
        if name == "/shelves":
            from strategy import search, stacks

            start, goal = json.loads(arg)
            if not all(
                type(s) == list and len(s) == 3 and all(type(x) == str for x in s)
                for s in [start, goal]
            ):
                raise ValueError
            if (
                sorted("".join(start)) != sorted("".join(goal))
                or len("".join(start)) > 10
            ):
                raise ValueError
            path, _ = search(stacks(start, goal), budget=3000)
            if path is None:
                return "No plan found within the search budget."
            return ", ".join(f"{i+1} → {j+1}" for i, j in path) or "Already done."
        if name == "/chess":
            import chess
            from games import chess_move

            b = chess.Board(arg or chess.STARTING_FEN)
            if not b.is_valid():
                raise ValueError
            if b.is_game_over(claim_draw=True):
                return b.result(claim_draw=True)
            return b.san(chess_move(b, 2))
        if name in ("/go", "/go19", "/risk19"):
            with _go_lock:
                if name in ("/go19", "/risk19"):
                    from go19 import suggest

                    moves = arg.split()
                    if len(moves) > 600:
                        raise ValueError
                    if name == "/risk19":
                        from risk_advice import advise

                        return advise(moves)
                    return suggest(moves)
                return small_go(arg)
    except ImportError:
        return "Install the optional game packages and run Python with site packages enabled."
    except (ValueError, TypeError, RecursionError):
        return "Invalid input for " + name + ". See ADAPTIVE.md for examples."


def small_go(arg):
    from pettingzoo.classic import go_v5
    from games import go_move

    env = go_v5.raw_env(board_size=5, komi=2.5)
    env.reset()
    if len(arg.split()) > 120:
        raise ValueError
    for token in arg.upper().split():
        if token == "PASS":
            m = 25
        elif len(token) == 2 and token[0] in "ABCDE" and token[1] in "12345":
            m = (5 - int(token[1])) * 5 + "ABCDE".index(token[0])
        else:
            raise ValueError
        if any(env.terminations.values()) or m not in env.next_legal_moves:
            raise ValueError
        env.step(m)
    if any(env.terminations.values()):
        return env._go.result_string()
    m = go_move(env._go)
    return "pass" if m == 25 else "ABCDE"[m % 5] + str(5 - m // 5)
