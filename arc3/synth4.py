"""Round-4 synthetic families: mechanics taken from the real development games, in their style.

Every frame is 64x64 with a status bar of remaining actions along the bottom row (as in most
real games), a level counter in the top band, and a shuffled palette. Families and the real
games whose mechanics they copy (recorded so that the fold rule can be applied to anything
designed on them):

  cross     click a tile: it and its four neighbours advance one colour; make the board match a
            small reference picture (ft09 level 5)
  actuator  the board cannot be clicked; buttons beside it each advance a row, a column or a
            block; match the reference (ft09, tn36 buttons)
  multipush push two or three boxes onto their targets, then reach the exit (no single source;
            pushing is common in ARC-3 games)
  mirror2   the avatar's mirror image must reach an outline; walls block each separately (ar25)
  rowcol    HELD OUT: a click advances the tile's whole row and column; match the reference
  rotkey    HELD OUT: the key shown in the corner must match the lock before the lock opens;
            stepping on a rotator turns the key (ls20)
  select    HELD OUT: click a piece to control it, move it with keys into the hole of its shape
            (ka59, cn04)
"""
import numpy as np

from synth import GameState, Obs, carve_maze, far_cells, free_cells, DIRS, FLOOR, WALL, EXIT, BOX, TARGET, KeyLevel

TRAIN4 = ["cross", "actuator", "multipush", "mirror2", "marked", "pick"]
HELD4 = ["rowcol", "rotkey", "select"]
FAMILIES4 = TRAIN4 + HELD4
# Fixed order for game seeds, so adding a family never changes the games of the others.
SEED_ORDER = ["cross", "actuator", "multipush", "mirror2", "rowcol", "rotkey", "select", "marked", "pick"]
SOURCES = {"cross": ["ft09"], "actuator": ["ft09", "tn36"], "multipush": [], "mirror2": ["ar25"],
           "rowcol": ["ft09"], "rotkey": ["ls20"], "select": ["ka59", "cn04"], "marked": ["ft09"], "pick": ["ka59", "cn04"]}


# ---------------------------------------------------------------- click boards
class Board:
    """n x n board of colours 0..k-1 (indices into the palette). Clicking tile t (or button b)
    adds 1 mod k to every tile in its effect set. Goal: board == target."""

    def __init__(self, kind, rng, d):
        self.kind = kind
        n = min(3 + d // 2 + int(rng.integers(0, 2)), 6)
        self.n = n
        self.k = 2 if d < 2 or rng.random() < 0.5 else 3
        tiles = [(r, c) for r in range(n) for c in range(n)]
        self.buttons = []
        self.marked = set()
        if kind == "marked":
            # Plain tiles change themselves; tiles drawn with a dot change their four neighbours
            # as well (ft09's mixed tiles).
            for t in tiles:
                if rng.random() < 0.35:
                    self.marked.add(t)
            self.eff = {t: ({(t[0] + dy, t[1] + dx) for dy, dx in [(0, 0)] + DIRS
                             if 0 <= t[0] + dy < n and 0 <= t[1] + dx < n} if t in self.marked else {t}) for t in tiles}
        elif kind == "cross":
            self.eff = {t: {(t[0] + dy, t[1] + dx) for dy, dx in [(0, 0)] + DIRS
                            if 0 <= t[0] + dy < n and 0 <= t[1] + dx < n} for t in tiles}
        elif kind == "rowcol":
            self.eff = {t: {(t[0], c) for c in range(n)} | {(r, t[1]) for r in range(n)} for t in tiles}
        else:  # actuator: buttons only
            self.eff = {}
            m = n + 1 + d // 2
            for i in range(m):
                kind_b = rng.integers(0, 3)
                j = int(rng.integers(0, n))
                if kind_b == 0:
                    s = {(j, c) for c in range(n)}
                elif kind_b == 1:
                    s = {(r, j) for r in range(n)}
                else:
                    r0, c0 = int(rng.integers(0, n - 1)), int(rng.integers(0, n - 1))
                    s = {(r0, c0), (r0 + 1, c0), (r0, c0 + 1), (r0 + 1, c0 + 1)}
                self.buttons.append(s)
        self.target = rng.integers(0, self.k, size=(n, n))
        g = self.target.copy()
        moves = list(self.eff) if self.eff else list(range(len(self.buttons)))
        m = 2 + d + int(rng.integers(0, 2))
        used = 0
        for _ in range(m):
            mv = moves[int(rng.integers(len(moves)))]
            g = self.apply(g, mv)
            used += 1
        if (g == self.target).all():
            mv = moves[0]
            g = self.apply(g, mv)
            used += 1
        self.init = g
        self.opt = used

    def apply(self, g, mv):
        g = g.copy()
        s = self.eff[mv] if isinstance(mv, tuple) else self.buttons[mv]
        for t in s:
            g[t] = (g[t] + 1) % self.k
        return g

    def start(self):
        return dict(g=self.init.copy())

    def done(self, s):
        return bool((s["g"] == self.target).all())


# ---------------------------------------------------------------- keyboard levels
class RotKeyLevel(KeyLevel):
    """ls20-like: a lock cell that opens only when the key orientation (0..3) matches."""

    def __init__(self, grid, pos, lock, rotators, need_orient, orient0):
        super().__init__(grid, pos)
        self.lock = lock
        self.rot = set(rotators)
        self.need_orient = need_orient
        self.orient0 = orient0

    def start(self):
        s = super().start()
        s["orient"] = self.orient0
        return s

    def free(self, s, y, x):
        if (y, x) == self.lock and s["orient"] != self.need_orient:
            return False
        return super().free(s, y, x)

    def step(self, s, d):
        before = s["pos"]
        s2, _ = super().step(s, d)
        s2 = dict(s2)
        s2.setdefault("orient", s.get("orient", 0))
        if s2["pos"] != before and s2["pos"] in self.rot:
            s2["orient"] = (s2["orient"] + 1) % 4
        return s2, self.done(s2)

    def done(self, s):
        return s["pos"] == self.lock and s.get("orient") == self.need_orient

    def key(self, s):
        return super().key(s) + (s.get("orient"),)


def make_rotkey(rng, d):
    size = min(6 + 2 * d, 14)
    for _ in range(40):
        g = carve_maze(rng, size, size + 1, float(rng.uniform(0.2, 0.5)))
        cells = free_cells(g)
        if len(cells) < 8:
            continue
        rng.shuffle(cells)
        pos = cells.pop()
        far = far_cells(g, pos)
        if not far:
            continue
        lock = far[int(rng.integers(len(far)))]
        rots = [c for c in cells if c != lock][:1 + d // 2]
        lv = RotKeyLevel(g, pos, lock, rots, int(rng.integers(1, 4)), 0)
        n = lv.solve()
        if n is not None and n >= 3:
            return lv, n
    return None, None


def make_multipush(rng, d):
    from synth import make_key_level
    for _ in range(40):
        lv, n = make_key_level(rng, "push", d + 2)  # difficulty >= 2 gives two boxes
        if lv is not None:
            return lv, n
    return None, None


# ---------------------------------------------------------------- selection game
class SelectLevel:
    """ka59-like: several pieces (2x... blocks drawn with a centre mark); a click selects which
    piece the keys move; each piece must sit on the outline of its own colour."""

    def __init__(self, rng, d):
        self.H, self.W = 8 + d, 9 + d
        g = np.zeros((self.H, self.W), np.int16)
        g[0, :] = g[-1, :] = WALL
        g[:, 0] = g[:, -1] = WALL
        for _ in range(d * 2):
            g[int(rng.integers(1, self.H - 1)), int(rng.integers(1, self.W - 1))] = WALL
        self.grid = g
        m = 2 + (d >= 2)
        cells = [tuple(c) for c in np.argwhere(g == FLOOR)]
        rng.shuffle(cells)
        self.pieces0 = cells[:m]
        self.targets = cells[m:2 * m]
        self.opt = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(self.pieces0, self.targets)) + m

    def start(self):
        return dict(pieces=list(self.pieces0), sel=0)

    def move(self, s, d):
        s = dict(s, pieces=list(s["pieces"]))
        y, x = s["pieces"][s["sel"]]
        ny, nx = y + DIRS[d][0], x + DIRS[d][1]
        if self.grid[ny, nx] == FLOOR and (ny, nx) not in s["pieces"]:
            s["pieces"][s["sel"]] = (ny, nx)
        return s

    def done(self, s):
        return all(p == t for p, t in zip(s["pieces"], self.targets))


SHAPES = [{(0, 0), (1, 0), (1, 1)}, {(0, 0), (0, 1), (0, 2)}, {(0, 0), (0, 1), (0, 2), (1, 1)},
          {(0, 0), (1, 0), (2, 0), (2, 1)}, {(0, 1), (1, 0), (1, 1), (1, 2)}]


class PickLevel:
    """Training sibling of 'select' with other visuals: pieces of different shapes and colours;
    a click chooses the piece the keys move; each piece must cover the grey copy of its shape."""

    def __init__(self, rng, d):
        self.H, self.W = 9 + d, 11 + d
        g = np.zeros((self.H, self.W), np.int16)
        g[0, :] = g[-1, :] = WALL
        g[:, 0] = g[:, -1] = WALL
        self.grid = g
        m = 2 + (d >= 2)
        kinds = rng.permutation(len(SHAPES))[:m].tolist()
        self.shapes = [SHAPES[k] for k in kinds]
        used = set()

        def place(shape):
            for _ in range(200):
                y, x = int(rng.integers(1, self.H - 3)), int(rng.integers(1, self.W - 3))
                cells = {(y + a, x + b) for a, b in shape}
                if all(1 <= cy < self.H - 1 and 1 <= cx < self.W - 1 for cy, cx in cells) and not (cells & used):
                    used.update(cells)
                    return (y, x)
            return None
        self.pieces0 = [place(sh) for sh in self.shapes]
        self.targets = [place(sh) for sh in self.shapes]
        if None in self.pieces0 or None in self.targets:
            raise ValueError("no room")
        self.opt = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(self.pieces0, self.targets)) + m

    def cells(self, i, anchor):
        return {(anchor[0] + a, anchor[1] + b) for a, b in self.shapes[i]}

    def start(self):
        return dict(pieces=list(self.pieces0), sel=0)

    def move(self, s, d):
        s = dict(s, pieces=list(s["pieces"]))
        i = s["sel"]
        y, x = s["pieces"][i]
        na = (y + DIRS[d][0], x + DIRS[d][1])
        new = self.cells(i, na)
        others = set().union(*[self.cells(j, p) for j, p in enumerate(s["pieces"]) if j != i]) if len(s["pieces"]) > 1 else set()
        if all(self.grid[c] == FLOOR for c in new) and not (new & others):
            s["pieces"][i] = na
        return s

    def done(self, s):
        return all(p == t for p, t in zip(s["pieces"], self.targets))


# ---------------------------------------------------------------- game
class Game4:
    def __init__(self, family, seed, levels=None):
        self.family = family
        rng = np.random.default_rng(seed + 7919 * (SEED_ORDER.index(family) + 1))
        self.rng = rng
        self.nlev = int(levels or rng.integers(3, 6))
        cols = rng.permutation(16).tolist()
        self.bg, self.wall_c, self.floor_c, self.bar_c, self.av_c, self.mark_c = cols[:6]
        self.pal = cols[6:]
        self.click = family in ("cross", "actuator", "rowcol", "marked")
        perm = list(range(4)) if rng.random() < 0.5 else rng.permutation(4).tolist()
        self.keymap = {a + 1: perm[a] for a in range(4)}
        self.cs = int(rng.integers(3, 5))
        self.levels, self.baselines = [], []
        for d in range(self.nlev):
            if self.click:
                lv = Board(family, rng, d)
                n = lv.opt
            elif family == "select":
                lv = SelectLevel(rng, d)
                n = lv.opt
            elif family == "pick":
                lv = None
                while lv is None:
                    try:
                        lv = PickLevel(rng, d)
                    except ValueError:
                        lv = None
                n = lv.opt
            else:
                lv, n = None, None
                while lv is None:
                    if family == "multipush":
                        lv, n = make_multipush(rng, d)
                    elif family == "rotkey":
                        lv, n = make_rotkey(rng, d)
                    else:  # mirror2
                        from synth import make_key_level
                        lv, n = make_key_level(rng, "mirror", d + 1)
            self.levels.append(lv)
            self.baselines.append(int(1.3 * n + 2))
        self.actions = [6] if self.click else ([1, 2, 3, 4, 6] if family in ("select", "pick") else [1, 2, 3, 4])
        self.level = 0
        self.s = self.levels[0].start()
        self.used = 0
        self.state = GameState.NOT_FINISHED

    # -- rendering --
    def render(self):
        f = np.full((64, 64), self.bg, np.uint8)
        lv = self.levels[min(self.level, self.nlev - 1)]
        if self.click:
            self.render_board(f, lv)
        elif self.family == "select":
            self.render_select(f, lv)
        elif self.family == "pick":
            self.render_pick(f, lv)
        else:
            self.render_key(f, lv)
        for i in range(self.level):
            f[1, 1 + 2 * i] = self.mark_c
        budget = 5 * self.baselines[min(self.level, self.nlev - 1)]
        n = int(62 * max(budget - self.used, 0) / budget)
        f[63, 1:1 + n] = self.bar_c
        return f

    def render_board(self, f, lv):
        n = lv.n
        cs = max(3, min(6, 36 // n))
        oy, ox = 20, 24
        self.board_at = (oy, ox, cs)
        for r in range(n):
            for c in range(n):
                f[oy + r * (cs + 1):oy + r * (cs + 1) + cs, ox + c * (cs + 1):ox + c * (cs + 1) + cs] = self.pal[int(self.s["g"][r, c])]
                if (r, c) in lv.marked:
                    f[oy + r * (cs + 1) + cs // 2, ox + c * (cs + 1) + cs // 2] = self.mark_c
        for r in range(n):  # reference, 2-pixel cells, top left
            for c in range(n):
                f[4 + 2 * r:6 + 2 * r, 3 + 2 * c:5 + 2 * c] = self.pal[int(lv.target[r, c])]
        self.button_at = []
        for i in range(len(lv.buttons)):
            y, x = oy + (i % 6) * 6, 6 + (i // 6) * 7
            f[y:y + 4, x:x + 4] = self.mark_c
            f[y + 1:y + 3, x + 1:x + 3] = self.pal[-1]
            self.button_at.append((y, x))

    def render_key(self, f, lv):
        s, g = self.s, self.s["grid"]
        H, W = g.shape
        cs = max(2, min(self.cs, 52 // max(H, W)))
        oy, ox = 6 + (52 - H * cs) // 2, (64 - W * cs) // 2
        f[oy:oy + H * cs, ox:ox + W * cs] = self.floor_c
        colour = {WALL: self.wall_c, EXIT: self.pal[0], BOX: self.pal[1], BOX + 100: self.pal[2], TARGET: self.pal[3]}
        for y in range(H):
            for x in range(W):
                t = int(g[y, x])
                if t != FLOOR:
                    f[oy + y * cs:oy + (y + 1) * cs, ox + x * cs:ox + (x + 1) * cs] = colour.get(t, self.wall_c)
        if isinstance(lv, RotKeyLevel):
            for (y, x) in lv.rot:
                f[oy + y * cs:oy + (y + 1) * cs, ox + x * cs:ox + (x + 1) * cs] = self.pal[4]
            self.draw_key(f, oy + lv.lock[0] * cs, ox + lv.lock[1] * cs, lv.need_orient, self.pal[5], cs)
            self.draw_key(f, 56, 2, s["orient"], self.pal[5], 6)
        if lv.comp_target is not None:
            ty, tx = lv.comp_target
            f[oy + ty * cs:oy + (ty + 1) * cs, ox + tx * cs:ox + (tx + 1) * cs] = self.pal[3]
            f[oy + ty * cs + 1:oy + (ty + 1) * cs - 1, ox + tx * cs + 1:ox + (tx + 1) * cs - 1] = self.floor_c
        if s.get("comp") is not None:
            cy, cx = s["comp"]
            f[oy + cy * cs:oy + (cy + 1) * cs, ox + cx * cs:ox + (cx + 1) * cs] = self.pal[6]
        y, x = s["pos"]
        f[oy + y * cs:oy + (y + 1) * cs, ox + x * cs:ox + (x + 1) * cs] = self.av_c
        f[oy + y * cs + cs // 2, ox + x * cs + cs // 2] = self.mark_c

    @staticmethod
    def draw_key(f, y, x, orient, col, size):
        pic = np.zeros((3, 3), bool)
        pic[0, :] = True
        pic[:, 1] = True  # a T shape, turned by orient
        pic = np.rot90(pic, orient)
        k = max(1, size // 3)
        for i in range(3):
            for j in range(3):
                if pic[i, j]:
                    f[y + i * k:y + (i + 1) * k, x + j * k:x + (j + 1) * k] = col

    def render_pick(self, f, lv):
        cs = 3
        oy, ox = 10, (64 - lv.W * cs) // 2
        self.sel_at = (oy, ox, cs)
        f[oy:oy + lv.H * cs, ox:ox + lv.W * cs] = self.floor_c
        for y, x in np.argwhere(lv.grid == WALL):
            f[oy + y * cs:oy + (y + 1) * cs, ox + x * cs:ox + (x + 1) * cs] = self.wall_c
        for i, t in enumerate(lv.targets):
            for (y, x) in lv.cells(i, t):
                f[oy + y * cs:oy + (y + 1) * cs, ox + x * cs:ox + (x + 1) * cs] = self.pal[7]
        for i, p in enumerate(self.s["pieces"]):
            for (y, x) in lv.cells(i, p):
                f[oy + y * cs:oy + (y + 1) * cs, ox + x * cs:ox + (x + 1) * cs] = self.pal[i]
            if i == self.s["sel"]:
                y, x = p
                f[oy + y * cs + 1, ox + x * cs + 1] = self.mark_c

    def render_select(self, f, lv):
        cs = 4
        oy, ox = 8, (64 - lv.W * cs) // 2
        self.sel_at = (oy, ox, cs)
        f[oy:oy + lv.H * cs, ox:ox + lv.W * cs] = self.floor_c
        for y, x in np.argwhere(lv.grid == WALL):
            f[oy + y * cs:oy + (y + 1) * cs, ox + x * cs:ox + (x + 1) * cs] = self.wall_c
        for i, (ty, tx) in enumerate(lv.targets):
            f[oy + ty * cs:oy + (ty + 1) * cs, ox + tx * cs:ox + (tx + 1) * cs] = self.pal[i]
            f[oy + ty * cs + 1:oy + ty * cs + 3, ox + tx * cs + 1:ox + tx * cs + 3] = self.floor_c
        for i, (py, px) in enumerate(self.s["pieces"]):
            f[oy + py * cs:oy + (py + 1) * cs, ox + px * cs:ox + (px + 1) * cs] = self.pal[i]
            f[oy + py * cs + 1:oy + py * cs + 3, ox + px * cs + 1:ox + px * cs + 3] = self.mark_c if i == self.s["sel"] else self.pal[i]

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
        self.used += 1
        lv = self.levels[self.level]
        done = False
        if self.click and a == 6:
            oy, ox, cs = self.board_at
            r, c = (y - oy) // (cs + 1), (x - ox) // (cs + 1)
            if lv.eff and 0 <= r < lv.n and 0 <= c < lv.n and y >= oy and x >= ox \
                    and (y - oy) % (cs + 1) < cs and (x - ox) % (cs + 1) < cs:
                self.s = dict(g=lv.apply(self.s["g"], (r, c)))
            for i, (by, bx) in enumerate(self.button_at):
                if by <= y < by + 4 and bx <= x < bx + 4:
                    self.s = dict(g=lv.apply(self.s["g"], i))
            done = lv.done(self.s)
        elif self.family in ("select", "pick"):
            if a == 6:
                oy, ox, cs = self.sel_at
                cell = ((y - oy) // cs, (x - ox) // cs)
                if self.family == "select" and cell in self.s["pieces"]:
                    self.s = dict(self.s, sel=self.s["pieces"].index(cell))
                elif self.family == "pick":
                    for i, p in enumerate(self.s["pieces"]):
                        if cell in lv.cells(i, p):
                            self.s = dict(self.s, sel=i)
            elif a in self.keymap:
                self.s = lv.move(self.s, self.keymap[a])
            done = lv.done(self.s)
        elif a in self.keymap:
            self.s, done = lv.step(self.s, self.keymap[a])
            if self.s.get("dead"):
                self.state = GameState.GAME_OVER
                return self.obs()
        if done:
            self.level += 1
            self.used = 0
            if self.level >= self.nlev:
                self.state = GameState.WIN
            else:
                self.s = self.levels[self.level].start()
        return self.obs()
