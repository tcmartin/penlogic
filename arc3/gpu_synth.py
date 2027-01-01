"""Batched synthetic grid games as array operations (torch), for throughput and self-play.

Thousands of keyboard games (maze, keys and doors, coins, hazards, energy) step together:
one tensor op per rule. The same code runs on the CPU or the GPU, so throughput can be
compared directly. The games come from synth.py's generator (same hidden rules: shuffled keys,
random colours), padded to one grid size.

    python gpu_synth.py --games 4096 --steps 200 --device cuda      (launch through gpu_run.sh)
    python gpu_synth.py --games 4096 --steps 200 --device cpu
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FLOOR, WALL, EXIT, KEY, DOOR, BOX, TARGET, SWITCH, SWALL, REFILL, HAZARD, COIN = range(12)
DIRS = torch.tensor([(-1, 0), (1, 0), (0, -1), (0, 1)])
N = 18  # padded grid size


def make_batch(n, seed, families=("maze", "keydoor", "coins", "hazard", "energy"), maxd=3):
    """Level-0..2 layouts from synth.make_key_level, padded with walls to N x N."""
    import synth
    rng = np.random.default_rng(seed)
    grids = np.full((n, N, N), WALL, np.int64)
    pos = np.zeros((n, 2), np.int64)
    energy = np.zeros(n, np.int64)
    keymap = np.zeros((n, 4), np.int64)
    opt = np.zeros(n, np.int64)
    pool = []
    # Generating layouts is the slow part: build a pool and reuse it with fresh key maps.
    for i in range(min(n, 256)):
        fam = families[i % len(families)]
        lv, k = synth.make_key_level(rng, fam, int(rng.integers(0, maxd)))
        pool.append((lv, k))
    for i in range(n):
        lv, k = pool[i % len(pool)]
        g = lv.grid0
        grids[i, :g.shape[0], :g.shape[1]] = g
        pos[i] = lv.pos0
        energy[i] = lv.energy0
        keymap[i] = rng.permutation(4)
        opt[i] = k
    return grids, pos, energy, keymap, opt


class Batch:
    def __init__(self, grids, pos, energy, keymap, device):
        dev = torch.device(device)
        self.dev = dev
        self.g0 = torch.tensor(grids, device=dev)
        self.p0 = torch.tensor(pos, device=dev)
        self.e0 = torch.tensor(energy, device=dev)
        self.keymap = torch.tensor(keymap, device=dev)
        self.dirs = DIRS.to(dev)
        self.B = len(grids)
        self.palette = torch.stack([torch.randperm(16) for _ in range(self.B)]).to(dev)
        self.reset_all()

    def reset_all(self):
        self.g = self.g0.clone()
        self.p = self.p0.clone()
        self.e = self.e0.clone()
        self.keys = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.dead = torch.zeros(self.B, dtype=torch.bool, device=self.dev)
        self.done = torch.zeros(self.B, dtype=torch.bool, device=self.dev)

    def reset_where(self, m):
        self.g[m] = self.g0[m]
        self.p[m] = self.p0[m]
        self.e[m] = self.e0[m]
        self.keys[m] = 0
        self.dead[m] = False

    def step(self, a):
        """a: (B,) action ids 0..3 (before the hidden key map)."""
        b = torch.arange(self.B, device=self.dev)
        d = self.keymap[b, a]
        t = self.p + self.dirs[d]
        inside = (t >= 0).all(1) & (t < N).all(1)
        tc = t.clamp(0, N - 1)
        tile = self.g[b, tc[:, 0], tc[:, 1]]
        blocked = ~inside | (tile == WALL) | ((tile == DOOR) & (self.keys == 0)) | self.done | self.dead
        move = ~blocked
        self.p = torch.where(move[:, None], tc, self.p)
        y, x = self.p[:, 0], self.p[:, 1]
        here = self.g[b, y, x]
        take = move & ((here == KEY) | (here == DOOR) | (here == COIN) | (here == REFILL))
        self.keys = self.keys + (move & (here == KEY)).long() - (move & (here == DOOR)).long()
        self.e = torch.where(move & (here == REFILL), self.e0, self.e)
        self.g[b[take], y[take], x[take]] = FLOOR
        coins_left = (self.g == COIN).flatten(1).any(1)
        self.done = self.done | (move & (here == EXIT) & ~coins_left)
        timed = self.e0 > 0
        self.e = torch.where(timed & ~self.done, self.e - 1, self.e)
        self.dead = self.dead | (move & (here == HAZARD)) | (timed & (self.e <= 0) & ~self.done)
        return self.done

    def render(self):
        """(B, 64, 64) frames: 4-pixel cells from each game's palette, avatar drawn on top."""
        b = torch.arange(self.B, device=self.dev)
        cells = torch.gather(self.palette, 1, self.g.flatten(1).clamp(max=15)).view(self.B, N, N)
        f = cells.repeat_interleave(4, 1).repeat_interleave(4, 2)
        y, x = self.p[:, 0] * 4, self.p[:, 1] * 4
        for dy in range(4):
            for dx in range(4):
                f[b, y + dy, x + dx] = 15
        return f


def rollout(batch, steps, policy="random", seed=0):
    """Random-walk play with resets on death. Returns (levels cleared, frames rendered)."""
    gen = torch.Generator(device=batch.dev).manual_seed(seed)
    for _ in range(steps):
        a = torch.randint(0, 4, (batch.B,), device=batch.dev, generator=gen)
        batch.step(a)
        batch.render()
        batch.reset_where(batch.dead)
    return int(batch.done.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    t = time.time()
    data = make_batch(args.games, args.seed)
    gen_s = time.time() - t
    batch = Batch(*data[:4], args.device)
    rollout(batch, 5)  # warm-up
    batch.reset_all()
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    t = time.time()
    cleared = rollout(batch, args.steps, seed=args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.time() - t
    sps = args.games * args.steps / dt
    mem = torch.cuda.max_memory_allocated() / 2**20 if args.device.startswith("cuda") else 0
    print(f"device {args.device} games {args.games} steps {args.steps} seconds {dt:.2f} "
          f"game-steps/s {sps:,.0f} (with 64x64 render) cleared {cleared} gen_s {gen_s:.1f} gpu_mb {mem:.0f}")


if __name__ == "__main__":
    main()
