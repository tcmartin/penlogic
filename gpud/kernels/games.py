"""(d) Batched simulation of the ARC-3 agent's synthetic keyboard games (penlogic branch arc3-r4,
arc3/gpu_synth.py Batch.step/render/reset_where), without host synchronisation inside a step.

The agent's version indexes with boolean masks (`g[b[take], y[take], x[take]] = FLOOR`, `g[m] = g0[m]`), and
each of those waits for the GPU. Here every update is a masked write over all games, so a whole rollout is
queued without waiting, and after a warm-up step the step is captured as a CUDA graph and replayed.
Same rules, same results (checked against the agent's Batch on the same actions).
"""
import numpy as np
import torch

from ..registry import kernel

FLOOR, WALL, EXIT, KEY, DOOR, BOX, TARGET, SWITCH, SWALL, REFILL, HAZARD, COIN = range(12)
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class Sim:
    def __init__(self, dev, g0, p0, e0, keymap, palette=None):
        self.dev = dev
        self.g0, self.p0, self.e0, self.keymap = g0, p0, e0, keymap
        self.B, self.N = g0.shape[0], g0.shape[1]
        self.dirs = torch.tensor(DIRS, device=dev)
        self.b = torch.arange(self.B, device=dev)
        self.palette = palette
        self.g = g0.clone(); self.p = p0.clone(); self.e = e0.clone()
        self.keys = torch.zeros(self.B, dtype=torch.long, device=dev)
        self.dead = torch.zeros(self.B, dtype=torch.bool, device=dev)
        self.done = torch.zeros(self.B, dtype=torch.bool, device=dev)
        self.first_done = torch.full((self.B,), -1, dtype=torch.long, device=dev)
        self.t = torch.zeros((), dtype=torch.long, device=dev)
        self.frames = None

    def step(self, a):
        b, N = self.b, self.N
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
        # masked write instead of g[b[take], y[take], x[take]] = FLOOR (no host sync)
        flat = self.g.view(self.B, -1)
        cell = (y * N + x).view(-1, 1)
        cur = torch.gather(flat, 1, cell)
        flat.scatter_(1, cell, torch.where(take.view(-1, 1), torch.full_like(cur, FLOOR), cur))
        coins_left = (self.g == COIN).flatten(1).any(1)
        newly = move & (here == EXIT) & ~coins_left & ~self.done
        self.done = self.done | newly
        self.first_done = torch.where(newly & (self.first_done < 0), self.t.expand(self.B), self.first_done)
        timed = self.e0 > 0
        self.e = torch.where(timed & ~self.done, self.e - 1, self.e)
        self.dead = self.dead | (move & (here == HAZARD)) | (timed & (self.e <= 0) & ~self.done)

    def render(self):
        B, N = self.B, self.N
        cells = torch.gather(self.palette, 1, self.g.flatten(1).clamp(max=15)).view(B, N, N)
        f = cells.repeat_interleave(4, 1).repeat_interleave(4, 2)
        y, x = self.p[:, 0] * 4, self.p[:, 1] * 4
        for dy in range(4):
            for dx in range(4):
                f[self.b, y + dy, x + dx] = 15
        self.frames = f

    def reset_dead(self):
        m = self.dead
        self.g = torch.where(m.view(-1, 1, 1), self.g0, self.g)
        self.p = torch.where(m.view(-1, 1), self.p0, self.p)
        self.e = torch.where(m, self.e0, self.e)
        self.keys = torch.where(m, torch.zeros_like(self.keys), self.keys)
        self.dead = torch.zeros_like(self.dead)


@kernel("games.rollout")
def rollout(ctx, p, grids, pos, energy, keymap, actions=None, palette=None):
    """Play many games for `steps` steps: each step move, optionally render 64x64 frames, reset dead games
    (the agent's rollout()). inputs grids [B, N, N] int, pos [B, 2], energy [B], keymap [B, 4], optional actions
    uint8 [steps, B] (else uniform random actions from params seed), optional palette [B, 16] (needed for render).
    params steps, seed, render (false), graph (true: capture one step as a CUDA graph), return_state (false).
    returns header {cleared}; arrays first_done [B] (step index of the first clear, -1 if none), and with
    return_state the final grids, pos, energy, keys."""
    dev = ctx.device
    steps = int(p.get("steps", 200))
    render = bool(p.get("render", False))
    g0 = ctx.t(np.asarray(grids, np.int64)); p0 = ctx.t(np.asarray(pos, np.int64))
    e0 = ctx.t(np.asarray(energy, np.int64)); km = ctx.t(np.asarray(keymap, np.int64))
    pal = ctx.t(np.asarray(palette, np.int64)) if palette is not None else None
    if render and pal is None:
        raise ValueError("render needs a palette")
    B = g0.shape[0]
    sim = Sim(dev, g0, p0, e0, km, pal)
    if actions is not None:
        A = ctx.t(np.asarray(actions, np.int64))
    else:
        gen = torch.Generator(device=dev).manual_seed(int(p.get("seed", 0)))
        A = torch.randint(0, 4, (steps, B), device=dev, generator=gen)
    use_graph = bool(p.get("graph", True)) and dev.type == "cuda" and steps > 2
    a_buf = torch.zeros(B, dtype=torch.long, device=dev)

    def one():
        sim.step(a_buf)
        if render:
            sim.render()
        sim.reset_dead()
        sim.t += 1

    ctx.checkpoint()
    if use_graph:
        # warm up on a side stream, then capture one step; state tensors are rebound each step, so the graph
        # captures the whole update of the static buffers (assign results back into them in place)
        state = [sim.g, sim.p, sim.e, sim.keys, sim.dead, sim.done, sim.first_done, sim.t]

        def one_inplace():
            sim.g, sim.p, sim.e, sim.keys, sim.dead, sim.done, sim.first_done, sim.t = state
            sim.g = sim.g.clone()
            sim.step(a_buf)
            if render:
                sim.render()
            sim.reset_dead()
            sim.t = sim.t + 1
            for dst, src in zip(state, [sim.g, sim.p, sim.e, sim.keys, sim.dead, sim.done, sim.first_done, sim.t]):
                dst.copy_(src)
        a_buf.copy_(A[0])
        s = torch.cuda.Stream(dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            one_inplace()
        torch.cuda.current_stream(dev).wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            one_inplace()
        for i in range(1, steps):
            a_buf.copy_(A[i])
            graph.replay()
            if i % 1000 == 0:
                ctx.checkpoint()
        sim.g, sim.p, sim.e, sim.keys, sim.dead, sim.done, sim.first_done, sim.t = state
    else:
        for i in range(steps):
            a_buf.copy_(A[i])
            one()
            if i % 1000 == 999:
                ctx.checkpoint()
    ctx.items += B * steps
    ctx.notes["graph"] = use_graph
    out = [ctx.np(sim.first_done)]
    if p.get("return_state", False):
        out += [ctx.np(sim.g), ctx.np(sim.p), ctx.np(sim.e), ctx.np(sim.keys)]
    return {"cleared": int(sim.done.sum())}, out
