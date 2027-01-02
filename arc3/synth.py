"""Synthetic ARC-AGI-3-style games for training and cross-validation.

Every game has hidden rules: which key moves which way, which colour means what, what ends a
level, and whether there is a timer. Levels get harder inside a game (bigger maps, more
mechanics). Games come in families so whole families can be held out:

keyboard: maze, keydoor, push, switch, coins, energy, hazard, mirror, mixed
click:    toggle (copy a reference picture), lights (click flips a cross), odd (press the odd one)

The interface matches what agent.Agent sees in the real games: observations with .frame (a list
of 64x64 frames), .state (arcengine.GameState), .levels_completed, .win_levels and
.available_actions; env.step(action_id, x, y) and env.reset() (restart the current level).
Each level also has a baseline action count (shortest solution found by search, times 1.3, plus
2) so the usual 5x budget applies.
"""

from collections import deque
import numpy as np

try:
    from arcengine import GameState
except ImportError:  # the GPU environment has no arcengine; the batched games do not need it
    from enum import Enum

    class GameState(str, Enum):
        NOT_FINISHED = "NOT_FINISHED"
        WIN = "WIN"
        GAME_OVER = "GAME_OVER"

KEY_FAMILIES = ["maze", "keydoor", "push", "switch", "coins", "energy", "hazard", "mirror", "mixed"]
CLICK_FAMILIES = ["toggle", "lights", "odd"]
FAMILIES = KEY_FAMILIES + CLICK_FAMILIES

FLOOR, WALL, EXIT, KEY, DOOR, BOX, TARGET, SWITCH, SWALL, REFILL, HAZARD, COIN = range(12)
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class Obs:
    def __init__(self, frame, state, levels, win, actions):
        self.frame = [frame]
        self.state = state
        self.levels_completed = levels
        self.win_levels = win
        self.available_actions = actions


# ---------------------------------------------------------------- keyboard levels
class KeyLevel:
    """One keyboard level: a tile grid, an avatar, optional companion (mirror image)."""

    def __init__(self, grid, pos, energy=0, comp=None, comp_target=None, need="exit"):
        self.grid0 = grid.copy()
        self.pos0 = pos
        self.energy0 = energy
        self.comp0 = comp
        self.comp_target = comp_target
        self.need = need  # "exit", "coins", "boxes", "comp"

    def start(self):
        return dict(grid=self.grid0.copy(), pos=self.pos0, keys=0, sw=False, energy=self.energy0,
                    comp=self.comp0, dead=False)

    def free(self, s, y, x):
        g = s["grid"]
        H, W = g.shape
        if not (0 <= y < H and 0 <= x < W):
            return False
        t = g[y, x]
        if t == WALL or t == BOX or t == BOX + 100:
            return False
        if t == SWALL and not s["sw"]:
            return False
        if t == DOOR and s["keys"] == 0:
            return False
        return True

    def step(self, s, d):
        """Apply a move. Returns (state, done)."""
        s = dict(s)
        g = s["grid"]
        dy, dx = DIRS[d]
        y, x = s["pos"][0] + dy, s["pos"][1] + dx
        H, W = g.shape
        moved = False
        if 0 <= y < H and 0 <= x < W:
            t = g[y, x]
            if t == BOX:
                by, bx = y + dy, x + dx
                if 0 <= by < H and 0 <= bx < W and g[by, bx] in (FLOOR, TARGET):
                    g = g.copy()
                    g[by, bx] = BOX + 100 if g[by, bx] == TARGET else BOX
                    g[y, x] = FLOOR
                    s["grid"] = g
                    moved = True
            elif t == BOX + 100:
                by, bx = y + dy, x + dx
                if 0 <= by < H and 0 <= bx < W and g[by, bx] in (FLOOR, TARGET):
                    g = g.copy()
                    g[by, bx] = BOX + 100 if g[by, bx] == TARGET else BOX
                    g[y, x] = TARGET
                    s["grid"] = g
                    moved = True
            elif self.free(s, y, x):
                moved = True
        if moved:
            g = s["grid"]
            t = g[y, x]
            s["pos"] = (y, x)
            if t in (KEY, DOOR, COIN, REFILL, SWITCH):
                g = g.copy()
                if t == KEY:
                    s["keys"] += 1
                    g[y, x] = FLOOR
                elif t == DOOR:
                    s["keys"] -= 1
                    g[y, x] = FLOOR
                elif t == COIN:
                    g[y, x] = FLOOR
                elif t == REFILL:
                    s["energy"] = self.energy0
                    g[y, x] = FLOOR
                elif t == SWITCH:
                    s["sw"] = not s["sw"]
                s["grid"] = g
            if t == HAZARD:
                s["dead"] = True
            if s["comp"] is not None:
                cy, cx = s["comp"]
                ny, nx = cy + dy, cx - dx  # mirror image: same vertical step, opposite horizontal
                if self.free(s, ny, nx) and (ny, nx) != s["pos"] and s["grid"][ny, nx] != HAZARD:
                    s["comp"] = (ny, nx)
        if self.energy0:
            s["energy"] -= 1
            if s["energy"] <= 0 and not self.done(s):
                s["dead"] = True
        return s, self.done(s)

    def done(self, s):
        g = s["grid"]
        if self.need == "comp":
            return s["comp"] == self.comp_target
        if g[s["pos"]] != EXIT:
            return False
        if self.need == "coins":
            return not (g == COIN).any()
        if self.need == "boxes":
            return not (g == BOX).any()
        return True

    def key(self, s):
        return (s["grid"].tobytes(), s["pos"], s["keys"], s["sw"], s["energy"], s["comp"])

    def solve(self, cap=20000):
        """Shortest solution length by breadth-first search, or None."""
        s0 = self.start()
        seen = {self.key(s0)}
        q = deque([(s0, 0)])
        while q:
            s, n = q.popleft()
            for d in range(4):
                t, done = self.step(s, d)
                if t["dead"]:
                    continue
                if done:
                    return n + 1
                k = self.key(t)
                if k not in seen:
                    seen.add(k)
                    if len(seen) > cap:
                        return None
                    q.append((t, n + 1))
        return None


def carve_maze(rng, H, W, openness):
    """Walls with corridors; openness in [0, 1] removes extra walls."""
    g = np.full((H, W), WALL, np.int16)
    sy, sx = 1 if H > 2 else 0, 1 if W > 2 else 0
    stack = [(sy, sx)]
    g[sy, sx] = FLOOR
    while stack:
        y, x = stack[-1]
        nb = [(y + 2 * dy, x + 2 * dx, dy, dx) for dy, dx in DIRS
              if 0 <= y + 2 * dy < H and 0 <= x + 2 * dx < W and g[y + 2 * dy, x + 2 * dx] == WALL]
        if not nb:
            stack.pop()
            continue
        ny, nx, dy, dx = nb[rng.integers(len(nb))]
        g[y + dy, x + dx] = FLOOR
        g[ny, nx] = FLOOR
        stack.append((ny, nx))
    walls = np.argwhere(g == WALL)
    rng.shuffle(walls)
    for y, x in walls[: int(openness * len(walls))]:
        g[y, x] = FLOOR
    return g


def far_cells(g, pos):
    """Floor cells in the farthest third by walking distance from pos."""
    H, W = g.shape
    dist = {pos: 0}
    q = deque([pos])
    while q:
        y, x = q.popleft()
        for dy, dx in DIRS:
            v = (y + dy, x + dx)
            if 0 <= v[0] < H and 0 <= v[1] < W and v not in dist and g[v] == FLOOR:
                dist[v] = dist[(y, x)] + 1
                q.append(v)
    cells = sorted((c for c in dist if c != pos), key=lambda c: dist[c])
    return cells[2 * len(cells) // 3:] or cells


def free_cells(g, avoid=()):
    cells = [tuple(c) for c in np.argwhere(g == FLOOR)]
    return [c for c in cells if c not in avoid]


def make_key_level(rng, family, d):
    """A keyboard level of difficulty d (0 = easiest)."""
    for _ in range(40):
        try:
            lv, n = _make_key_level(rng, family, d)
        except (ValueError, IndexError):
            continue  # a layout with no room for some piece: draw another
        if lv is not None:
            return lv, n
    return None, None


def _make_key_level(rng, family, d):
    size = min(5 + 2 * d + int(rng.integers(0, 3)), 15 if family != "push" else 8)
    H, W = size, size + int(rng.integers(0, 3))
    open_ = float(rng.uniform(0.15, 0.5)) if family != "push" else 0.8
    for _ in range(3):
        g = carve_maze(rng, H, W, open_)
        if family == "push":
            g[0, :] = g[-1, :] = WALL
            g[:, 0] = g[:, -1] = WALL
        cells = free_cells(g)
        if len(cells) < 8:
            continue
        rng.shuffle(cells)
        pos = cells.pop()
        need, energy, comp, ctarget = "exit", 0, None, None
        fam = family
        if family == "mixed":
            fam = str(rng.choice(["keydoor", "switch", "coins", "energy", "hazard", "push"]))
        mechs = {fam}
        if family == "mixed" and d >= 2:
            mechs.add(str(rng.choice(["keydoor", "switch", "coins", "hazard"])))
        far = far_cells(g, pos)
        if fam != "mirror":
            ey, ex = far[int(rng.integers(len(far)))]
            g[ey, ex] = EXIT
        if "keydoor" in mechs:
            # Door on the only way to the exit: wall the exit in and put the door in the wall.
            ey, ex = map(int, np.argwhere(g == EXIT)[0])
            ring = [(ey + dy, ex + dx) for dy, dx in DIRS if 0 <= ey + dy < H and 0 <= ex + dx < W]
            for y, x in ring:
                g[y, x] = WALL
            y, x = ring[int(rng.integers(len(ring)))]
            g[y, x] = DOOR
            for _ in range(1 + (d >= 3)):
                ky, kx = free_cells(g, {pos})[int(rng.integers(len(free_cells(g, {pos}))))]
                g[ky, kx] = KEY
        if "switch" in mechs:
            ey, ex = map(int, np.argwhere(g == EXIT)[0])
            ring = [(ey + dy, ex + dx) for dy, dx in DIRS if 0 <= ey + dy < H and 0 <= ex + dx < W]
            for y, x in ring:
                g[y, x] = SWALL
            fc = free_cells(g, {pos})
            sy, sx = fc[int(rng.integers(len(fc)))]
            g[sy, sx] = SWITCH
        if "coins" in mechs:
            need = "coins"
            for _ in range(2 + d):
                fc = free_cells(g, {pos})
                cy, cx = fc[int(rng.integers(len(fc)))]
                g[cy, cx] = COIN
        if "hazard" in mechs:
            for _ in range(2 + 2 * d):
                fc = free_cells(g, {pos})
                hy, hx = fc[int(rng.integers(len(fc)))]
                g[hy, hx] = HAZARD
        if fam == "push":
            need = "boxes"
            for _ in range(1 + (d >= 2)):
                fc = [c for c in free_cells(g, {pos}) if 1 < c[0] < H - 2 and 1 < c[1] < W - 2]
                if len(fc) < 2:
                    break
                by, bx = fc[int(rng.integers(len(fc)))]
                g[by, bx] = BOX
                fc = free_cells(g, {pos})
                ty, tx = fc[int(rng.integers(len(fc)))]
                g[ty, tx] = TARGET
        if fam == "mirror":
            need = "comp"
            fc = free_cells(g, {pos})
            comp = fc[int(rng.integers(len(fc)))]
            fc = [c for c in far_cells(g, comp) if c != pos]
            if not fc:
                continue
            ctarget = fc[int(rng.integers(len(fc)))]
        lv = KeyLevel(g, pos, 0, comp, ctarget, need)
        n = lv.solve()
        if n is None or n < 2:
            continue
        if "energy" in mechs:
            # Not enough energy to reach the exit directly: refills on the way are needed at
            # higher difficulty.
            budget = max(4, int(n * (1.5 if d == 0 else 0.7)))
            if d > 0:
                for _ in range(1 + d // 2):
                    fc = free_cells(g, {pos})
                    ry, rx = fc[int(rng.integers(len(fc)))]
                    g[ry, rx] = REFILL
            lv = KeyLevel(g, pos, budget, comp, ctarget, need)
            n = lv.solve()
            if n is None:
                continue
        return lv, n
    return None, None


# ---------------------------------------------------------------- click levels
class ClickLevel:
    """Click levels. kind: toggle (copy a reference), lights (cross flips to one colour),
    odd (press the object with a different shape)."""

    def __init__(self, kind, rng, d):
        self.kind = kind
        self.d = d
        n = min(3 + d, 7)
        self.n = n
        if kind == "toggle":
            k = 2 if d < 2 else 3
            self.k = k
            self.ref = rng.integers(0, k, size=(n, n))
            self.turn = int(rng.integers(0, 4)) if d >= 3 else 0
            self.init = rng.integers(0, k, size=(n, n))
            want = np.rot90(self.ref, self.turn)
            if (self.init == want).all():
                self.init[0, 0] = (self.init[0, 0] + 1) % k
            self.opt = int(((want - self.init) % k).sum())
        elif kind == "lights":
            self.init = np.zeros((n, n), int)
            m = 2 + d
            clicks = set()
            while len(clicks) < m:
                clicks.add((int(rng.integers(n)), int(rng.integers(n))))
            for y, x in clicks:
                self.init = self.flip(self.init, y, x)
            if not self.init.any():
                self.init = self.flip(self.init, 0, 0)
                clicks = {(0, 0)}
            self.opt = len(clicks)
        else:
            m = min(4 + 2 * d, 12)
            self.m = m
            self.odd = int(rng.integers(m))
            self.opt = 1 + d  # with d >= 1, the odd one must be pressed d+1 times
            self.press = 1 + d

    @staticmethod
    def flip(g, y, x):
        g = g.copy()
        n = g.shape[0]
        for dy, dx in [(0, 0)] + DIRS:
            yy, xx = y + dy, x + dx
            if 0 <= yy < n and 0 <= xx < n:
                g[yy, xx] ^= 1
        return g

    def start(self):
        if self.kind == "odd":
            return dict(presses=0)
        return dict(g=self.init.copy())

    def click_cell(self, s, cell):
        s = dict(s)
        if self.kind == "toggle":
            g = s["g"].copy()
            g[cell] = (g[cell] + 1) % self.k
            s["g"] = g
        elif self.kind == "lights":
            s["g"] = self.flip(s["g"], *cell)
        return s

    def done(self, s):
        if self.kind == "toggle":
            return (s["g"] == np.rot90(self.ref, self.turn)).all()
        if self.kind == "lights":
            return not s["g"].any()
        return s["presses"] >= self.press


# ---------------------------------------------------------------- game
class SynthGame:
    """A multi-level game with hidden rules. Levels get harder."""

    def __init__(self, family, seed, levels=None):
        self.family = family
        self.rng = np.random.default_rng(seed)
        rng = self.rng
        self.nlev = int(levels or rng.integers(3, 6))
        cols = rng.permutation(16).tolist()
        self.bg, self.wall_c, self.floor_c = cols[0], cols[1], cols[2]
        self.col = {EXIT: cols[3], KEY: cols[4], DOOR: cols[5], BOX: cols[6], TARGET: cols[7],
                    SWITCH: cols[8], SWALL: cols[9], REFILL: cols[10], HAZARD: cols[11], COIN: cols[12],
                    BOX + 100: cols[13]}
        self.av_c, self.mark_c, self.bar_c = cols[14], cols[15], cols[3]
        self.click = family in CLICK_FAMILIES
        perm = list(range(4)) if rng.random() < 0.5 else rng.permutation(4).tolist()
        self.keymap = {a + 1: perm[a] for a in range(4)}  # action id -> direction index
        self.cs = int(rng.integers(2, 5))
        self.levels, self.baselines = [], []
        for d in range(self.nlev):
            if self.click:
                lv = ClickLevel(family, rng, d)
                n = lv.opt
            else:
                lv, n = None, None
                while lv is None:
                    lv, n = make_key_level(rng, family, d)
            self.levels.append(lv)
            self.baselines.append(int(1.3 * n + 2))
        self.actions = [6] if self.click else [1, 2, 3, 4]
        self.level = 0
        self.s = self.levels[0].start()
        self.state = GameState.NOT_FINISHED

    # -- rendering --
    def render(self):
        f = np.full((64, 64), self.bg, np.uint8)
        lv = self.levels[min(self.level, self.nlev - 1)]
        if self.click:
            self.render_click(f, lv)
        else:
            self.render_key(f, lv)
        # Level counter dots in the top band.
        for i in range(self.level):
            f[1, 1 + 2 * i] = self.mark_c
        return f

    def cell_box(self, y, x, oy, ox, cs):
        return slice(oy + y * cs, oy + (y + 1) * cs), slice(ox + x * cs, ox + (x + 1) * cs)

    def render_key(self, f, lv):
        s, g = self.s, self.s["grid"]
        H, W = g.shape
        cs = max(2, min(self.cs, 56 // max(H, W)))
        oy, ox = 4 + (56 - H * cs) // 2, (64 - W * cs) // 2
        f[oy:oy + H * cs, ox:ox + W * cs] = self.floor_c
        for y in range(H):
            for x in range(W):
                t = int(g[y, x])
                if t == FLOOR:
                    continue
                if t == WALL:
                    c = self.wall_c
                elif t == SWALL and s["sw"]:
                    continue
                else:
                    c = self.col.get(t, self.wall_c)
                f[self.cell_box(y, x, oy, ox, cs)] = c
        if lv.comp_target is not None:
            ty, tx = lv.comp_target
            sl = self.cell_box(ty, tx, oy, ox, cs)
            f[sl] = self.col[TARGET]
            if cs >= 3:
                f[sl[0].start + 1:sl[0].stop - 1, sl[1].start + 1:sl[1].stop - 1] = self.floor_c
        if s["comp"] is not None:
            f[self.cell_box(*s["comp"], oy, ox, cs)] = self.col[COIN]
        sl = self.cell_box(*s["pos"], oy, ox, cs)
        f[sl] = self.av_c
        if cs >= 3:
            f[sl[0].start + cs // 2, sl[1].start + cs // 2] = self.mark_c
        if lv.energy0:
            n = int(60 * max(s["energy"], 0) / lv.energy0)
            f[62, 2:2 + n] = self.bar_c
        for i in range(s["keys"]):
            f[62, 62 - 2 * i] = self.col[KEY]

    def render_click(self, f, lv):
        s = self.s
        n = lv.n
        if lv.kind == "odd":
            cs = 5
            per = int(np.ceil(np.sqrt(lv.m)))
            for i in range(lv.m):
                y, x = 12 + (i // per) * 9, 8 + (i % per) * 9
                f[y:y + cs, x:x + cs] = self.col[BOX]
                if i == lv.odd:
                    f[y + 2, x:x + cs] = self.bg  # a different shape: split in two
                else:
                    f[y + 2, x + 2] = self.bg
            for i in range(s["presses"]):
                f[62, 2 + 2 * i] = self.mark_c
            return
        cs = max(3, min(6, 40 // n))
        self.grid_at = (14, 20, cs)
        pal = [self.col[BOX], self.col[TARGET], self.col[COIN]]
        oy, ox = 14, 20
        for y in range(n):
            for x in range(n):
                f[oy + y * (cs + 1):oy + y * (cs + 1) + cs, ox + x * (cs + 1):ox + x * (cs + 1) + cs] = pal[int(s["g"][y, x])]
        if lv.kind == "toggle":
            for y in range(n):
                for x in range(n):
                    f[4 + y * 2:6 + y * 2, 2 + x * 2:4 + x * 2] = pal[int(lv.ref[y, x])]

    # -- interface --
    def obs(self):
        return Obs(self.render(), self.state, self.level, self.nlev, self.actions)

    def reset(self):
        if self.state == GameState.WIN:
            return self.obs()
        self.s = self.levels[self.level].start()
        self.state = GameState.NOT_FINISHED
        return self.obs()

    def step(self, a, x=0, y=0):
        if self.state != GameState.NOT_FINISHED:
            return self.obs()
        lv = self.levels[self.level]
        done = False
        if self.click and a == 6:
            if lv.kind == "odd":
                per = int(np.ceil(np.sqrt(lv.m)))
                i = lv.odd
                oy, ox = 12 + (i // per) * 9, 8 + (i % per) * 9
                if oy <= y < oy + 5 and ox <= x < ox + 5:
                    self.s = dict(presses=self.s["presses"] + 1)
            else:
                oy, ox, cs = self.grid_at
                cy, cx = (y - oy) // (cs + 1), (x - ox) // (cs + 1)
                if 0 <= cy < lv.n and 0 <= cx < lv.n and y >= oy and x >= ox \
                        and (y - oy) % (cs + 1) < cs and (x - ox) % (cs + 1) < cs:
                    self.s = lv.click_cell(self.s, (cy, cx))
            done = lv.done(self.s)
        elif not self.click and a in self.keymap:
            self.s, done = lv.step(self.s, self.keymap[a])
            if self.s["dead"]:
                self.state = GameState.GAME_OVER
                return self.obs()
        if done:
            self.level += 1
            if self.level >= self.nlev:
                self.state = GameState.WIN
            else:
                self.s = self.levels[self.level].start()
        return self.obs()


def family_of(i, families=FAMILIES):
    return families[i % len(families)]
