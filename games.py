"""Board game adapters. The libraries supply rules, never moves."""

import random

PRICE = (0, 100, 320, 330, 500, 900, 0)


def chess_move(board, depth=3):
    import chess

    def score():
        advantage = 0
        for p in range(1, 6):
            mask = board.pieces_mask(p, True)
            other = board.pieces_mask(p, False)
            advantage += PRICE[p] * (chess.popcount(mask) - chess.popcount(other))
        for sq in chess.scan_forward(board.knights | board.bishops | board.pawns):
            x, y = sq % 8, sq // 8
            white = board.color_at(sq)
            positional = 14 - abs(7 - 2 * x) - abs(7 - 2 * y)
            if board.pawns & (1 << sq):
                positional += (y if white else 7 - y) ** 2
            advantage += (1 if white else -1) * positional
        if abs(advantage) > 400 and chess.popcount(board.occupied) <= 8:
            a, b = board.king(advantage > 0), board.king(advantage < 0)
            advantage += (1 if advantage > 0 else -1) * (
                8 * chess.square_distance(b, chess.E4) - 6 * chess.square_distance(a, b)
            )
        return advantage if board.turn else -advantage

    def order(m):
        return (
            PRICE[m.promotion or 0]
            + 10 * PRICE[board.piece_type_at(m.to_square) or 0]
            - PRICE[board.piece_type_at(m.from_square)]
        )

    def search(d, lo, hi):
        if (
            board.is_insufficient_material()
            or board.is_seventyfive_moves()
            or (board.halfmove_clock >= 8 and board.is_repetition(3))
        ):
            return 0, None
        best = -1000000
        chosen = None
        if d <= 0 and not board.is_check():
            best = score()
            if best >= hi or d <= -2:
                return best, None
            lo = max(lo, best)
            moves = board.generate_legal_captures()
        else:
            moves = board.legal_moves
        for m in sorted(moves, key=order, reverse=True):
            board.push(m)
            try:
                val = -search(d - 1, -hi, -lo)[0] if d > -3 else -score()
            finally:
                board.pop()
            if val > best:
                best, chosen = val, m
            lo = max(best, lo)
            if lo >= hi:
                break
        if best == -1000000:
            return (-100000 + d if board.is_check() else 0), None
        if chosen is None and not any(board.legal_moves):
            return 0, None
        return best, chosen

    return search(depth, -1000000, 1000000)[1]


def go_move(pos):
    from pettingzoo.classic.go import go_base as go

    n = len(pos.board)

    def quality(i):
        point = divmod(i, n)
        if go.is_eyeish(pos.board, point) == pos.to_play:
            return -1000
        child = pos.play_move(point)
        score = 0
        for g in child.lib_tracker.groups.values():
            libs = len(g.liberties)
            v = len(g.stones) * (10 + min(4, libs) - (9 if libs == 1 else 0))
            score += v if g.color == pos.to_play else -v
        return score + 0.1 * len(go.NEIGHBORS[point])

    if pos.recent and pos.recent[-1].move is None and pos.result() == pos.to_play:
        return n * n
    moves = [i for i, v in enumerate(pos.all_legal_moves()[:-1]) if v]
    s, m = max(((quality(i), i) for i in moves), default=(-1000, n * n))
    return m if s > -1000 else n * n


def match(game, seed, side, opponent):
    rng = random.Random(seed)
    if game == "go":
        from pettingzoo.classic import go_v5

        env = go_v5.raw_env(board_size=5, komi=2.5)
        env.reset()
        for t in range(120):
            pos = env._go
            if t % 2 == side:
                m = go_move(pos)
            else:
                moves = list(env.next_legal_moves)
                if opponent == "capture":

                    def gain(i):
                        if i == 25:
                            return -100
                        return -int(
                            (pos.play_move(divmod(i, 5)).board == -pos.to_play).sum()
                        )

                    rng.shuffle(moves)
                    m = max(moves, key=gain)
                else:
                    m = rng.choice(moves)
            env.step(m)
            if any(env.terminations.values()):
                return env.rewards[env.possible_agents[side]]
        return None
    import chess

    b = chess.Board()
    for t in range(160):
        outcome = b.outcome(claim_draw=True)
        if outcome:
            return (
                0
                if outcome.winner is None
                else (1 if outcome.winner == (side == 0) else -1)
            )
        if t % 2 == side:
            m = chess_move(b, 2)
        else:
            moves = list(b.legal_moves)
            rng.shuffle(moves)
            m = (
                max(
                    moves,
                    key=lambda a: PRICE[b.piece_type_at(a.to_square) or 0]
                    + PRICE[a.promotion or 0],
                )
                if opponent == "capture"
                else moves[0]
            )
        b.push(m)
    return None


if __name__ == "__main__":
    from collections import Counter

    for game, n in [("go", 20), ("chess", 10)]:
        for opp in ("random", "capture"):
            print(
                game,
                opp,
                Counter(match(game, i, s, opp) for i in range(n) for s in range(2)),
                flush=True,
            )
