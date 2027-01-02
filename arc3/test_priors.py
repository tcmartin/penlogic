"""Synthetic checks for priors.RegionMatch (no game is played or looked at).

    python test_priors.py
"""
import numpy as np

from priors import RegionMatch


def scaled(g, k, gap=0, bg=0):
    if not gap:
        return np.kron(g, np.ones((k, k), int)).astype(np.uint8)
    n, m = g.shape
    out = np.full((n * (k + gap) - gap, m * (k + gap) - gap), bg, np.uint8)
    for i in range(n):
        for j in range(m):
            out[i * (k + gap):i * (k + gap) + k, j * (k + gap):j * (k + gap) + k] = g[i, j]
    return out


class Toy:
    """A reference picture B and an editable copy A drawn at another scale (and turned).
    Clicking a cell of A cycles it through `cycle`. Solved when A equals the turned reference
    under the colour map."""

    def __init__(self, ref, ka, kb, turn, cmap, cycle, frame_col=None, rng=None, gap=0):
        self.gap = gap
        self.ref, self.ka, self.kb, self.turn, self.cmap, self.cycle = ref, ka, kb, turn, cmap, cycle
        n = ref.shape[0]
        self.a = np.full(np.rot90(ref, turn).shape, cycle[0], int)
        if rng is not None:
            self.a = rng.choice(cycle, size=self.a.shape)
        self.ay, self.ax = 30, 28
        self.frame_col = frame_col

    def frame(self):
        f = np.zeros((64, 64), np.uint8)
        f[63, :] = 9
        b = scaled(self.ref, self.kb)
        f[4:4 + b.shape[0], 6:6 + b.shape[1]] = b
        a = scaled(self.a, self.ka, self.gap)
        f[self.ay:self.ay + a.shape[0], self.ax:self.ax + a.shape[1]] = a
        return f

    def click(self, x, y):
        P = self.ka + self.gap
        cy, cx = (y - self.ay) // P, (x - self.ax) // P
        inside = (y - self.ay) % P < self.ka and (x - self.ax) % P < self.ka
        if 0 <= cy < self.a.shape[0] and 0 <= cx < self.a.shape[1] and y >= self.ay and x >= self.ax and inside:
            i = self.cycle.index(self.a[cy, cx])
            self.a[cy, cx] = self.cycle[(i + 1) % len(self.cycle)]

    def solved(self):
        want = np.vectorize(self.cmap.get)(np.rot90(self.ref, self.turn))
        return (want == self.a).all()


def play(toy, first_click, limit=120):
    rm = RegionMatch()
    vol = np.zeros((64, 64), bool)
    vol[63, :] = True
    f0 = toy.frame()
    toy.click(*first_click)
    f1 = toy.frame()
    rm.observe_click(f0, f1, first_click[0], first_click[1], vol)
    for step in range(limit):
        if toy.solved():
            return step + 1
        f0 = toy.frame()
        a = rm.plan(f0, vol, [1, 2, 6])
        if a is None:
            return None
        if a[0] == 6:
            toy.click(a[1], a[2])
            rm.observe_click(f0, toy.frame(), a[1], a[2], vol)
    return None


def main():
    rng = np.random.default_rng(0)
    ok = 0
    cases = 0
    for trial in range(20):
        n = int(rng.integers(3, 6))
        ref = rng.choice([3, 4], size=(n, n), p=[0.6, 0.4])
        ref[0, 0], ref[-1, -1] = 3, 4
        ka, kb = [(4, 2), (2, 2), (3, 1), (2, 4)][trial % 4]
        if n * max(ka, kb) > 26:
            ka, kb = 2, 2
        turn = trial % 4 if trial >= 8 else 0
        if trial % 2:
            # The editable copy uses the reference's own colours.
            cycle = [3, 4] if trial % 3 else [3, 4, 5]
            cmap = {3: 3, 4: 4}
        else:
            cycle = [1, 2] if trial % 3 else [1, 2, 5]
            cmap = {3: 1, 4: 2}
        toy = Toy(ref, ka, kb, turn, cmap, cycle, gap=trial % 3 == 0)
        steps = play(toy, (toy.ax, toy.ay))
        cases += 1
        ok += steps is not None
        print(f"trial {trial} n={n} ka={ka} kb={kb} gap={int(trial % 3 == 0)} turn={turn} cycle={cycle} solved_in={steps}")
    print("solved", ok, "of", cases)


if __name__ == "__main__":
    main()
