"""Self-play on thousands of batched synthetic games (GPU): learn which thing to walk to next.

The learner plays keyboard games (mazes, keys and doors, coins, hazards, energy) through
options: "walk to the nearest object of colour c". It never sees tile kinds, only colours, and
judges each option by colour-free features that the code agent can compute too:

  - rank of the colour by pixel count among the candidate colours (rarest first), one-hot 0..3
  - how many separate objects have that colour: 1, 2, 3 or more
  - whether it was touched before in this life and what happened then: it vanished, it stayed,
    the step onto it was refused
  - whether the agent has picked something up since the level started (some colour vanished)
  - distance: near (<= 4 steps) or far

Q(option) = w . features, fitted by Monte-Carlo regression on the discounted return
(+1 for clearing the level, -1 for dying), with epsilon-greedy option choice. All games step
together as tensor operations. The learned weights are written as JSON for agent.py.

    gpu_run.sh 300 python gpu_learn.py --games 4096 --rounds 30 --device cuda --out W.json
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gpu_synth import N, FLOOR, WALL, EXIT, KEY, DOOR, COIN, HAZARD, REFILL, make_batch, Batch

K = 6  # option slots (candidate colours per game)
FEATS = ["rank0", "rank1", "rank2", "rank3", "n1", "n2", "n3", "touched", "vanished", "stayed", "refused",
         "picked_any", "near", "bias"]
F = len(FEATS)


def option_masks(batch):
    """Colour grid and up to K candidate colours per game (not floor, wall or avatar)."""
    B = batch.B
    col = torch.gather(batch.palette, 1, batch.g.flatten(1).clamp(max=15)).view(B, N, N)
    floor_c = batch.palette[:, FLOOR]
    wall_c = batch.palette[:, WALL]
    onehot = torch.nn.functional.one_hot(col.flatten(1), 16).sum(1)  # (B, 16) pixel counts
    onehot[torch.arange(B), floor_c] = 0
    onehot[torch.arange(B), wall_c] = 0
    # Candidate colours: present ones, rarest first.
    big = onehot.masked_fill(onehot == 0, 10**6)
    order = big.argsort(1)[:, :K]
    present = torch.gather(onehot, 1, order) > 0
    return col, order, present, torch.gather(onehot, 1, order)


def count_objects(mask):
    """Number of 4-connected components per (B, K) mask set, capped at 3, via label propagation."""
    B, Kk = mask.shape[:2]
    lab = torch.arange(1, N * N + 1, device=mask.device).view(1, 1, N, N).expand(B, Kk, N, N).clone()
    lab = torch.where(mask, lab, torch.zeros_like(lab))
    for _ in range(N * 2):
        m = lab.clone()
        m[..., 1:, :] = torch.maximum(m[..., 1:, :], lab[..., :-1, :])
        m[..., :-1, :] = torch.maximum(m[..., :-1, :], lab[..., 1:, :])
        m[..., :, 1:] = torch.maximum(m[..., :, 1:], lab[..., :, :-1])
        m[..., :, :-1] = torch.maximum(m[..., :, :-1], lab[..., :, 1:])
        m = torch.where(mask, m, torch.zeros_like(m))
        if torch.equal(m, lab):
            break
        lab = m
    roots = mask & (lab == torch.arange(1, N * N + 1, device=mask.device).view(1, 1, N, N))
    return roots.flatten(2).sum(2).clamp(max=3)


def distance(goal, passable):
    """Shortest walking distance to any goal cell (B, N, N), by repeated relaxation."""
    INF = 999
    d = torch.where(goal, torch.zeros_like(goal, dtype=torch.long), torch.full(goal.shape, INF, device=goal.device))
    for _ in range(N * N // 2):
        m = d.clone()
        m[:, 1:, :] = torch.minimum(m[:, 1:, :], d[:, :-1, :] + 1)
        m[:, :-1, :] = torch.minimum(m[:, :-1, :], d[:, 1:, :] + 1)
        m[:, :, 1:] = torch.minimum(m[:, :, 1:], d[:, :, :-1] + 1)
        m[:, :, :-1] = torch.minimum(m[:, :, :-1], d[:, :, 1:] + 1)
        m = torch.where(passable | goal, m, torch.full_like(m, INF))
        if torch.equal(m, d):
            break
        d = m
    return d


def run_round(batch, w, opt_len, eps, gamma, horizon_mult, gen):
    """One episode per game (one level, budget horizon_mult x optimal). Returns (features, returns)."""
    dev = batch.dev
    B = batch.B
    batch.reset_all()
    b = torch.arange(B, device=dev)
    touched = torch.zeros(B, 16, dtype=torch.bool, device=dev)
    outcome = torch.zeros(B, 16, 3, device=dev)  # vanished, stayed, refused
    refused_col = torch.zeros(B, 16, dtype=torch.bool, device=dev)
    picked = torch.zeros(B, dtype=torch.bool, device=dev)
    cur = torch.full((B,), -1, dtype=torch.long, device=dev)  # chosen colour
    stuck = torch.zeros(B, dtype=torch.long, device=dev)
    feats_log, idx_log, t_log = [], [], []
    reward = torch.zeros(B, device=dev)
    t_end = torch.full((B,), -1, dtype=torch.long, device=dev)
    T = int(horizon_mult * opt_len.max().item())
    budget = horizon_mult * opt_len
    for t in range(T):
        active = (t < budget) & ~batch.done
        if not active.any():
            break
        col, order, present, counts = option_masks(batch)
        avatar_cell = torch.zeros(B, N, N, dtype=torch.bool, device=dev)
        avatar_cell[b, batch.p[:, 0], batch.p[:, 1]] = True
        # Choose a new option where none is running.
        need = active & (cur < 0)
        if need.any():
            masks = col[:, None] == order[:, :, None, None]  # (B, K, N, N)
            nobj = count_objects(masks)
            ranks = torch.nn.functional.one_hot(torch.arange(K, device=dev).clamp(max=3), 4).float()[None].expand(B, K, 4)
            n_oh = torch.nn.functional.one_hot((nobj - 1).clamp(0, 2), 3).float()
            tch = torch.gather(touched, 1, order).float()[..., None]
            oc = torch.gather(outcome, 1, order[..., None].expand(B, K, 3))
            pk = picked.float()[:, None, None].expand(B, K, 1)
            # Near: within 4 cells (Manhattan, cheap proxy).
            ys, xs = torch.meshgrid(torch.arange(N, device=dev), torch.arange(N, device=dev), indexing="ij")
            man = (ys[None, None] - batch.p[:, 0, None, None, None]).abs() + (xs[None, None] - batch.p[:, 1, None, None, None]).abs()
            near = (torch.where(masks, man, torch.full_like(man, 99)).flatten(2).min(2).values <= 4).float()[..., None]
            phi = torch.cat([ranks, n_oh, tch, oc, pk, near, torch.ones(B, K, 1, device=dev)], 2)  # (B, K, F)
            q = phi @ w
            q = q.masked_fill(~present, -1e9)
            greedy = q.argmax(1)
            rnd = torch.multinomial(present.float() + 1e-9, 1, generator=gen).squeeze(1)
            explore = torch.rand(B, device=dev, generator=gen) < eps
            k = torch.where(explore, rnd, greedy)
            pick = need & present.any(1)
            cur = torch.where(pick, order[b, k], cur)
            sel = pick.nonzero().squeeze(1)
            if len(sel):
                feats_log.append(phi[sel, k[sel]])
                idx_log.append(sel)
                t_log.append(torch.full((len(sel),), t, device=dev))
        # Walk one step towards the current colour.
        goal = col == cur[:, None, None].clamp(min=0)
        passable = (col != batch.palette[:, WALL, None, None]) & ~torch.gather(refused_col, 1, col.flatten(1)).view(B, N, N) | avatar_cell
        d = distance(goal, passable)
        nb = []
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            y = (batch.p[:, 0] + dy).clamp(0, N - 1)
            x = (batch.p[:, 1] + dx).clamp(0, N - 1)
            nb.append(d[b, y, x])
        nb = torch.stack(nb, 1)
        direction = nb.argmin(1)
        # The learner knows which key moves which way (the code agent learns it by probing).
        inv = torch.argsort(batch.keymap, 1)
        a = inv[b, direction]
        before_col = col[b, batch.p[:, 0], batch.p[:, 1]]
        tgt_y = (batch.p[:, 0] + torch.tensor([-1, 1, 0, 0], device=dev)[direction]).clamp(0, N - 1)
        tgt_x = (batch.p[:, 1] + torch.tensor([0, 0, -1, 1], device=dev)[direction]).clamp(0, N - 1)
        tgt_col = col[b, tgt_y, tgt_x]
        p_old = batch.p.clone()
        cnt_before = (col == cur[:, None, None]).flatten(1).sum(1)
        a = torch.where(active, a, torch.zeros_like(a))
        done_before = batch.done.clone()
        batch.step(a)
        moved = (batch.p != p_old).any(1)
        col2, _, _, _ = option_masks(batch)
        cnt_after = (col2 == cur[:, None, None]).flatten(1).sum(1)
        arrived = active & moved & (tgt_col == cur)
        refused = active & ~moved & (tgt_col == cur)
        vanished = arrived & (cnt_after < cnt_before)
        cc = cur.clamp(min=0)
        touched[b[arrived | refused], cc[arrived | refused]] = True
        outcome[b[vanished], cc[vanished], 0] = 1
        outcome[b[arrived & ~vanished], cc[arrived & ~vanished], 1] = 1
        outcome[b[refused], cc[refused], 2] = 1
        refused_col[b[refused], cc[refused]] = True
        picked = picked | vanished
        stuck = torch.where(active & ~moved, stuck + 1, torch.zeros_like(stuck))
        finish = arrived | refused | (stuck >= 2) | (d[b, batch.p[:, 0], batch.p[:, 1]] >= 999)
        cur = torch.where(finish, torch.full_like(cur, -1), cur)
        newly = batch.done & ~done_before
        reward = torch.where(newly, torch.ones_like(reward), reward)
        t_end = torch.where(newly, torch.full_like(t_end, t), t_end)
        died = batch.dead & active
        if died.any():
            # Death: the life starts again; what was learned about colours is kept.
            reward = torch.where(died & (reward == 0), torch.full_like(reward, -0.2), reward)
            batch.reset_where(died)
            cur = torch.where(died, torch.full_like(cur, -1), cur)
            picked = picked & ~died
    if not feats_log:
        return None, None, 0.0
    X = torch.cat(feats_log)
    idx = torch.cat(idx_log)
    tt = torch.cat(t_log)
    # Discounted return from the time each option was chosen to the level's end.
    end = torch.where(t_end[idx] >= 0, t_end[idx], torch.full_like(tt, T))
    G = reward[idx] * gamma ** ((end - tt).clamp(min=0).float())
    G = torch.where(t_end[idx] >= 0, G, torch.where(reward[idx] < 0, reward[idx], torch.zeros_like(G)))
    return X, G, float(batch.done.float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--families", default="maze,keydoor,coins,hazard,energy")
    ap.add_argument("--out", default="learned_targets.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=float, default=2.0, help="budget per level, times the shortest solution")
    ap.add_argument("--maxd", type=int, default=5, help="difficulties 0..maxd-1")
    args = ap.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(args.device)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    w = torch.zeros(F, device=dev)
    lr = 0.5
    t0 = time.time()
    hist = []
    for r in range(args.rounds):
        data = make_batch(args.games, args.seed * 1000 + r, tuple(args.families.split(",")), args.maxd)
        batch = Batch(*data[:4], args.device)
        opt = torch.tensor(data[4], device=dev)
        eps = max(0.05, 0.5 * (1 - r / max(1, args.rounds - 1)))
        X, G, solved = run_round(batch, w, opt, eps, 0.97, args.horizon, gen)
        if X is None:
            continue
        # Least-squares step towards the returns (ridge), mixed into the running weights.
        A = X.T @ X + 1.0 * torch.eye(F, device=dev)
        sol = torch.linalg.solve(A, X.T @ G)
        w = (1 - lr) * w + lr * sol
        hist.append((r, eps, solved))
        print(f"round {r} eps {eps:.2f} levels solved {solved:.3f} options {len(X)} seconds {time.time() - t0:.0f}", flush=True)
    out = dict(features=FEATS, w=[round(float(v), 4) for v in w], rounds=args.rounds, games_per_round=args.games,
               families=args.families, history=hist, device=args.device, seconds=round(time.time() - t0))
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(zip(FEATS, out["w"]))))


if __name__ == "__main__":
    main()
