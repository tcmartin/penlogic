"""Code-only ARC-AGI-3 agent. It sees only frames, legal actions, level counts and game state.

Three parts work together.

1. Perception. Single-colour regions, a learned mask for status displays (step bars and other
   counters that change on every action), and a test for whether any animation frame changed.
2. Avatar navigation. If a key moves one object by a fixed offset, the agent learns each key's
   offset, which colours the object can enter and which block it, then plans shortest routes to
   salient objects and walks into them, one target at a time.
3. Graph exploration. States are hashed frames. Untried actions are taken in the order an
   online action-effect model suggests; otherwise the agent walks the known graph to the nearest
   state with untried actions. Death edges are avoided.

Credit assignment. Each chosen option (a target to touch or a click kind) carries features. When
a level is cleared, a TD(lambda)-style eligibility trace pushes the weights of recently used
features towards 1; when a level's budget runs out the weights of used features decay slightly
towards 0. Only features that were used are updated, so unrelated knowledge is left alone. The
weights live in a memory dict that persists across levels and, if given, across games.
"""

from collections import defaultdict, deque, Counter
import hashlib, heapq, random
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import label, binary_dilation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from horizon import Planner  # experience graph with discounted value propagation
from patterns import MiniMap, SlotFill, indicator_pairs

RESET = (0,)
BAND = 4
EIGHT = np.ones((3, 3), int)


def components(f, mask=None):
    """Single-colour 4-connected regions with colour, area, bbox and an on-region click point."""
    out = []
    for color in np.unique(f):
        m = f == color
        if mask is not None:
            m &= ~mask
        ids, n = label(m)
        if n == 0:
            continue
        for i in range(1, n + 1):
            ys, xs = np.nonzero(ids == i)
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
            if ids[cy, cx] != i:
                j = ((ys - cy) ** 2 + (xs - cx) ** 2).argmin()
                cy, cx = ys[j], xs[j]
            out.append(dict(color=int(color), area=len(ys), y0=int(y0), y1=int(y1),
                            x0=int(x0), x1=int(x1), x=int(cx), y=int(cy)))
    return out


def size_bucket(a):
    return 0 if a <= 2 else 1 if a <= 8 else 2 if a <= 40 else 3 if a <= 200 else 4


class Stats:
    """Beta counts for 'this kind of action changed something'."""

    def __init__(self, prior=(1.0, 1.0)):
        self.prior = prior
        self.n = {}

    def p(self, k):
        a, b = self.n.get(k, self.prior)
        return a / (a + b)

    def add(self, k, changed):
        v = list(self.n.get(k, self.prior))
        v[0 if changed else 1] += 1
        self.n[k] = v


def find_motion(f0, f1, diff):
    """Find one object that moved rigidly between frames. Returns (dy, dx, mask_in_f1) or None.

    Pixels the object left (changed, non-floor in f0) must reappear shifted in f1, and pixels it
    entered (changed, non-floor in f1) must come from shifted f0 pixels. Scoring both sides
    rejects shifts that merely land inside a solid object.
    """
    if not diff.any():
        return None
    vals = Counter(f0[diff].tolist()) + Counter(f1[diff].tolist())
    top = vals.most_common(3)
    floor = top[0][0]
    if len(top) > 1 and top[1][1] >= 0.7 * top[0][1]:
        # Near tie: the floor is the colour that also surrounds the changed area.
        ys, xs = np.nonzero(diff)
        y0, y1, x0, x1 = max(ys.min() - 2, 0), min(ys.max() + 3, 64), max(xs.min() - 2, 0), min(xs.max() + 3, 64)
        ring = f0[y0:y1, x0:x1][~diff[y0:y1, x0:x1]]
        around = Counter(ring.tolist())
        floor = max((c for c, _ in top), key=lambda c: around[c])
    a = diff & (f0 != floor)
    b = diff & (f1 != floor)
    if not a.any() or not b.any() or a.sum() > 600:
        return None
    if (a == b).all():
        return None  # same footprint, only colours changed: a turn or recolour, not a move
    ay, ax = np.nonzero(a)
    by, bx = np.nonzero(b)
    # Candidate shifts: offsets between same-coloured left and entered pixels.
    votes = Counter()
    rng = np.random.default_rng(0)
    for c in set(f0[a].tolist()) & set(f1[b].tolist()):
        ia = np.nonzero(f0[ay, ax] == c)[0]
        ib = np.nonzero(f1[by, bx] == c)[0]
        if len(ia) > 40:
            ia = rng.choice(ia, 40, replace=False)
        if len(ib) > 40:
            ib = rng.choice(ib, 40, replace=False)
        dy = by[ib][None, :] - ay[ia][:, None]
        dx = bx[ib][None, :] - ax[ia][:, None]
        keep = (np.abs(dy) <= 12) & (np.abs(dx) <= 12) & ((dy != 0) | (dx != 0))
        votes.update(zip(dy[keep].tolist(), dx[keep].tolist()))
    if not votes:
        # Objects that rotate their markings while moving: match shapes, not colours.
        ia = np.arange(len(ay))[:40]
        ib = np.arange(len(by))[:40]
        dy = by[ib][None, :] - ay[ia][:, None]
        dx = bx[ib][None, :] - ax[ia][:, None]
        keep = (np.abs(dy) <= 12) & (np.abs(dx) <= 12) & ((dy != 0) | (dx != 0))
        votes.update(zip(dy[keep].tolist(), dx[keep].tolist()))
    best = None
    for (dy, dx), _ in votes.most_common(12):
        ny, nx = ay + dy, ax + dx
        ok = (ny >= 0) & (ny < 64) & (nx >= 0) & (nx < 64)
        if ok.mean() < 0.9:
            continue
        c1 = (f1[ny[ok], nx[ok]] == f0[ay[ok], ax[ok]]).mean()
        h1 = (f1[ny[ok], nx[ok]] != floor).mean()
        py, px = by - dy, bx - dx
        ok2 = (py >= 0) & (py < 64) & (px >= 0) & (px < 64)
        if ok2.mean() < 0.9:
            continue
        c2 = (f0[py[ok2], px[ok2]] == f1[by[ok2], bx[ok2]]).mean()
        h2 = (f0[py[ok2], px[ok2]] != floor).mean()
        # Shape must match; matching colours as well is preferred.
        sc = min(0.6 * min(h1, h2) + 0.4 * min(c1, c2), min(h1, h2)) - 0.001 * (abs(dy) + abs(dx))
        if best is None or sc > best[0]:
            best = (sc, dy, dx)
    if best is None or best[0] < 0.7:
        return None
    _, dy, dx = best
    # The object in f1: changed-in pixels plus unchanged pixels that were object pixels in f0
    # shifted by d (overlap of old and new positions).
    m1 = b.copy()
    ny, nx = ay + dy, ax + dx
    ok = (ny >= 0) & (ny < 64) & (nx >= 0) & (nx < 64)
    m1[ny[ok], nx[ok]] = True
    lab, n = label(m1, structure=EIGHT)
    if n > 1:
        sizes = np.bincount(lab.ravel())[1:]
        m1 = lab == (1 + int(sizes.argmax()))
    # Fill the bounding box with pixels whose colour matches an object colour (solid interiors).
    ys, xs = np.nonzero(m1)
    cols = set(f1[m1].tolist())
    box = np.zeros_like(m1)
    box[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    m1 |= box & np.isin(f1, list(cols)) & (f1 != floor)
    # Grow to the whole connected object (markings included) unless that swallows the scene.
    lab, n = label(f1 != floor, structure=EIGHT)
    ids = set(np.unique(lab[m1]).tolist()) - {0}
    grown = np.isin(lab, list(ids))
    if grown.sum() <= 2.5 * m1.sum():
        m1 = grown
    return dy, dx, m1


class Agent:
    def __init__(self, baselines, seed=0, params=None, memory=None):
        self.rng = random.Random(seed)
        self.baselines = baselines
        self.params = dict(max_clicks=64, nav=True, td_alpha=0.3, td_lambda=0.7,
                           unknown_cost=3.0, target_patience=40, odd_bonus=0.0, stuck_reset=1000, click_prior=(0.5, 0.5), anim_credit=False, memo=True, fresh_tie=0.05, credit_novel=False, dock=True, pattern=True, deadly=True, select=True, indicator=True)
        if params:
            self.params.update(params)
        self.mem = memory if memory is not None else {}
        self.mem.setdefault("w", {})  # feature -> weight in [0, 1], default 0.5
        # Game-level memory (kept across levels).
        self.click_kind = Stats(self.params["click_prior"])
        self.click_color = Stats(self.params["click_prior"])
        self.simple = Stats((0.5, 0.5))
        self.disp = defaultdict(lambda: deque(maxlen=4))  # action -> recent (dy, dx); sizes can change
        self.lost = False
        self.passable = Counter()
        self.blocking = Counter()
        self.level = -1
        self.undo_keys = set()
        self.deadly = Counter()  # colour -> deaths next to it
        self.turn_keys = set()  # keys that change the avatar's shape in place (rotate, flip)
        self.prev_state = None
        self.prev_action = (0,)
        self.legal_simple = set()
        self.guess_ok = {}
        self.trace = []  # features of options used in this level, newest last
        self.mini = MiniMap()
        self.slots = SlotFill()

    def safe(self, name, fn, *args):
        """Run a newer mechanism; if it fails on an unexpected layout, switch it off for the rest
        of the game instead of stopping the run."""
        if not self.params.get(name, True):
            return None
        try:
            return fn(*args)
        except Exception:
            self.params[name] = False
            return None

    # ---------------- memory ----------------
    def w(self, feat):
        return self.mem["w"].get(repr(feat), 0.5)

    def credit(self, reward):
        """TD(lambda)-style update of option-feature weights, one update per feature.

        On a level clear each feature moves towards 1 by alpha times its largest eligibility
        (lambda ** options-ago). On a budget failure each feature used in the last 30 options
        moves slightly towards 0, once. Features that were not used are left alone.
        """
        a, lam = self.params["td_alpha"], self.params["td_lambda"]
        W = self.mem["w"]
        elig = {}
        e = 1.0
        for feats in reversed(self.trace[-30:]):
            for ft in feats:
                elig[ft] = max(elig.get(ft, 0.0), e)
            e *= lam
        for ft, el in elig.items():
            target = 1.0 if reward > 0 else 0.0
            step = a * el if reward > 0 else 0.05 * a
            W[repr(ft)] = self.w(ft) + step * (target - self.w(ft))
        self.trace = []

    def export_memory(self):
        return self.mem

    def finish(self, cleared_last):
        if not cleared_last:
            self.credit(0)

    # ---------------- per-level state ----------------
    def new_level(self, level):
        if self.level >= 0 and level > self.level:
            self.credit(1)
        self.level = level
        self.edges = {}
        self.td = Planner(0, discount=0.9)
        self.adj = defaultdict(list)
        self.tried = defaultdict(set)
        self.cands = {}
        self.patch = {}
        self.memo = {}
        self.vol = np.zeros((64, 64), bool)
        self.thin = Counter()
        self.start = None
        self.since_reset = 0
        self.frames = {}
        self.avatar = None  # (template mask, colours)
        self.av_pos = None
        self.visited = set()
        self.goal = None
        self.goal_steps = 0
        self.dead_moves = set()  # (pos, action)
        self.dead_cells = set()  # avatar positions that ended a life
        self.blocked_moves = Counter()  # (pos, action) -> times it did nothing
        self.goal_pos = set()
        self.last_diff = np.zeros((64, 64), bool)
        self.rest_hist = defaultdict(list)
        self.last_click = None
        self.recent_clicks = deque(maxlen=12)
        self.last_was_move = False
        self.probes = Counter()
        self.seen_pos = set()
        self.interact = 0
        self.stale = 0  # steps since the last never-seen state
        self.cooldown = 0  # explore-only steps after navigation stalls
        self.turns_left = 8
        self.selects = 0
        self.select_tried = set()
        self.mini.new_level()
        self.slots.new_level()

    def key(self, f):
        g = f.copy()
        g[self.vol] = 16
        return hashlib.blake2b(g.tobytes(), digest_size=12).digest()

    # ---------------- graph exploration ----------------
    def click_feats(self, c, f):
        share = (f == c["color"]).mean()
        return (("cc", c["color"]), ("cs", size_bucket(c["area"])), ("crare", bool(share < 0.01)))

    def candidates(self, s, f, legal):
        if s in self.cands:
            return self.cands[s]
        out = []
        for a in legal:
            if a in (0, 6):
                continue
            out.append(((a,), ("simple", a), (("s", a),)))
        if 6 in legal:
            comps = components(f, self.vol)
            dims = lambda c: (c["y1"] - c["y0"], c["x1"] - c["x0"])
            groups = defaultdict(Counter)
            for c in comps:
                groups[dims(c)][c["color"]] += 1
            scored = []
            for c in comps:
                if c["area"] > 64 * 64 * 0.4:
                    continue
                fresh = bool(self.last_diff[c["y0"]:c["y1"] + 1, c["x0"]:c["x1"] + 1].any())
                lc = self.last_click
                if lc and c["x0"] - 2 <= lc[0] <= c["x1"] + 2 and c["y0"] - 2 <= lc[1] <= c["y1"] + 2:
                    fresh = False  # the object just clicked is not news
                g = groups[dims(c)]
                n = sum(g.values())
                # Among many same-shaped cells, the few with a different colour stand out.
                odd = bool(n >= 3 and len(g) >= 2 and g[c["color"]] < 0.5 * n and c["area"] >= 4)
                feats = self.click_feats(c, f) + (("cnew", fresh), ("codd", odd))
                kind = ("click", c["color"], size_bucket(c["area"]), fresh, odd)
                act = (6, c["x"], c["y"])
                self.patch[(s, act)] = self.patch_key(f, c["x"], c["y"])
                scored.append((self.click_value(kind, feats), act, kind, feats))
            scored.sort(key=lambda t: -t[0])
            out += [(a, k, ft) for _, a, k, ft in scored[: self.params["max_clicks"]]]
        self.cands[s] = out
        return out

    def patch_key(self, f, x, y):
        """Local appearance around a click point. The same click on the same-looking spot
        usually has the same effect, whatever else differs in the frame."""
        g = np.full((9, 9), 17, np.uint8)
        y0, y1, x0, x1 = max(y - 4, 0), min(y + 5, 64), max(x - 4, 0), min(x + 5, 64)
        g[y0 - y + 4:y1 - y + 4, x0 - x + 4:x1 - x + 4] = np.where(self.vol[y0:y1, x0:x1], 16, f[y0:y1, x0:x1])
        return (x, y, hashlib.blake2b(g.tobytes(), digest_size=8).digest())

    def memo_value(self, s, a):
        k = self.patch.get((s, a))
        if not self.params["memo"] or k is None or k not in self.memo:
            return 0.0
        tries, hits = self.memo[k]
        return 0.1 if hits else -0.6

    def click_value(self, kind, feats):
        p = 0.5 * self.click_color.p(kind[1]) + 0.5 * self.click_kind.p(kind)
        if kind[3]:
            # Things that just appeared are often the next thing to press.
            p += 0.25 if self.click_kind.n.get(kind) is None else self.params["fresh_tie"]
        if kind[4] and self.click_kind.n.get(kind) is None:
            p += self.params["odd_bonus"]
        return p + 0.3 * (sum(self.w(f) for f in feats) / len(feats) - 0.5)

    def action_value(self, kind, feats):
        if kind[0] == "simple":
            if kind[1] in self.undo_keys:
                return 0.02  # an undo key only returns to where we were
            a, b = self.simple.n.get(kind[1], (0.5, 0.5))
            return a / (a + b) + (0.1 if a + b < 2 else 0.0)
        return self.click_value(kind, feats)

    def recent_penalty(self, a):
        """Clicking the same thing again usually undoes it; spread clicks over distinct objects."""
        if a[0] != 6:
            return 0.0
        for x, y in self.recent_clicks:
            if abs(x - a[1]) <= 2 and abs(y - a[2]) <= 2:
                return 0.35
        return 0.0

    def explore(self, s, cands, f=None):
        # While the avatar is lost, movement keys are ordinary actions to explore.
        mv = self.moves() if self.avatar is not None and not self.lost else {}
        if self.stale >= self.params["stuck_reset"] and self.since_reset > 0 and len(mv) < 2:
            # Many actions without reaching any new state: probably a dead end. Start the
            # level again; the graph keeps everything learned so far.
            self.stale = 0
            return RESET, None
        if len(mv) >= 2:
            # The planner covers movement; explore the other actions, then walk somewhere new.
            other = [(self.action_value(k, ft) - self.recent_penalty(a) + self.memo_value(s, a), a, ft) for a, k, ft in cands
                     if a not in self.tried[s] and not (k[0] == "simple" and a[0] in mv)]
            if other:
                other.sort(key=lambda t: -t[0])
                if other[0][0] > 0.12:
                    top = [(a, ft) for v, a, ft in other if v >= other[0][0] - 0.02]
                    return self.rng.choice(top)
            if f is not None and self.av_pos is not None:
                path = self.plan_to(f, None, unseen=True)
                if path:
                    self.why = "curious"
                    return (path[0],), None
        untried = [(self.action_value(k, ft) - self.recent_penalty(a) + self.memo_value(s, a), a, ft)
                   for a, k, ft in cands if a not in self.tried[s]]
        if untried:
            untried.sort(key=lambda t: -t[0])
            best = untried[0][0]
            if best > 0.12 or not self.path_to_frontier(s, 0.12):
                top = [(a, ft) for v, a, ft in untried if v >= best - 0.02]
                return self.rng.choice(top)
        path = self.path_to_frontier(s, 0.0)
        if path:
            return path[0], None
        if self.since_reset > 0:
            return RESET, None
        if cands:
            a, _, ft = self.rng.choice(cands)
            return a, ft
        return None, None

    def frontier_value(self, t):
        if t not in self.cands:
            return 0.0
        vals = [self.action_value(k, ft) + self.memo_value(t, a) for a, k, ft in self.cands[t]
                if a not in self.tried[t]]
        return max(vals) if vals else 0.0

    def path_to_frontier(self, s, floor):
        prev = {s: None}
        q = deque([s])
        best, best_score = None, -1e9
        depth = {s: 0}
        while q:
            u = q.popleft()
            if u != s:
                v = self.frontier_value(u)
                if v > floor:
                    sc = v - 0.08 * depth[u] + 0.3 * self.td.values.get(u, 0.0)
                    if sc > best_score:
                        best, best_score = u, sc
            if depth[u] > 60:
                continue
            nbrs = list(self.adj.get(u, []))
            if u == s and self.since_reset > 0 and self.start is not None:
                nbrs.append((RESET, self.start))
            for a, t in nbrs:
                if t == "DEAD" or t in prev:
                    continue
                prev[t] = (u, a)
                depth[t] = depth[u] + 1
                q.append(t)
        if best is None:
            return None
        path, u = [], best
        while prev[u] is not None:
            p, a = prev[u]
            path.append(a)
            u = p
        return path[::-1]

    # ---------------- avatar navigation ----------------
    def moves(self):
        out = {}
        for a, c in self.disp.items():
            if not c:
                continue
            (d, n), = Counter(c).most_common(1)
            if n >= 0.6 * len(c) or d == c[-1]:
                out[a] = c[-1] if n < 0.6 * len(c) else d
        # Convention prior (ACTION1-4 = up, down, left, right): guess the opposite of a learned
        # direction until the key is observed itself.
        pairs = {1: 2, 2: 1, 3: 4, 4: 3}
        for a, b in pairs.items():
            if a not in out and b in out and a in self.legal_simple and self.guess_ok.get(a, True):
                dy, dx = out[b]
                if (a in (1, 2) and dx == 0) or (a in (3, 4) and dy == 0):
                    out[a] = (-dy, -dx)
        return out

    def av_offsets(self):
        tmpl, _ = self.avatar
        ys, xs = np.nonzero(tmpl)
        return ys, xs

    def locate(self, f):
        """Find the avatar template in the frame (>= 75% of its pixels), nearest the last position."""
        if self.avatar is None:
            return None
        ry, rx = self.av_offsets()
        vals = self.avatar[1]
        h, w = int(ry.max()) + 1, int(rx.max()) + 1
        if self.av_pos is not None:
            py, px = self.av_pos
            if py + h <= 64 and px + w <= 64 and py >= 0 and px >= 0 and \
                    np.isin(f[py + ry, px + rx], vals).mean() >= 0.99:
                return self.av_pos
        H, W = 64 - h + 1, 64 - w + 1
        S = np.zeros((H, W))
        cols = list(set(vals.tolist()))
        for y, x, v in zip(ry, rx, vals):
            win = f[y:y + H, x:x + W]
            S += 0.5 * (win == v) + 0.5 * np.isin(win, cols)
        S /= len(vals)
        if self.av_pos is not None:
            yy, xx = np.mgrid[0:H, 0:W]
            S = S - 0.002 * (np.abs(yy - self.av_pos[0]) + np.abs(xx - self.av_pos[1]))
        j = int(S.argmax())
        y, x = divmod(j, W)
        return (y, x) if S[y, x] >= 0.75 else None

    def cell_cost(self, f, avnow, ry, rx, y, x):
        """Cost of the avatar standing at (y, x): None if blocked or off-frame."""
        ny, nx = ry + y, rx + x
        if ny.min() < 0 or nx.min() < 0 or ny.max() > 63 or nx.max() > 63:
            return None
        if self.vol[ny, nx].any():
            return None
        under = f[ny, nx][~avnow[ny, nx]]
        cost = 1.0
        if self.deadly:
            ucols = set(under.tolist())
            if any(self.deadly[c] > 0 and self.passable[c] == 0 for c in ucols):
                return None
            # Keep a step away from things that killed us (they may move next turn).
            st = getattr(self, "step", 1)
            y0, y1, x0, x1 = max(ny.min() - st, 0), ny.max() + st + 1, max(nx.min() - st, 0), nx.max() + st + 1
            near = f[y0:y1, x0:x1][~avnow[y0:y1, x0:x1]]
            if any(self.deadly[c] > 0 and self.passable[c] == 0 for c in set(near.tolist())):
                cost += 12.0
        for c in set(under.tolist()):
            p, b = self.passable[c], self.blocking[c]
            if b > p:
                return None
            if p == 0:
                cost += self.params["unknown_cost"]
        return cost

    def plan_to(self, f, goal_box, unseen=False):
        """Shortest route for the avatar. With unseen=True the goal is any position not visited yet."""
        mv = self.moves()
        if not mv or self.av_pos is None:
            return None
        ry, rx = self.av_offsets()
        h, w = ry.max() + 1, rx.max() + 1
        self.step = max(max(abs(dy), abs(dx)) for dy, dx in mv.values())
        avnow = np.zeros((64, 64), bool)
        py, px = self.av_pos
        avnow[py + ry, px + rx] = True
        gy0, gy1, gx0, gx1 = goal_box[:4] if goal_box else (0, 0, 0, 0)
        exact = goal_box is not None and len(goal_box) > 4 and goal_box[4]

        def at_goal(y, x):
            if unseen:
                return (y, x) not in self.seen_pos
            if exact:
                return y == gy0 and x == gx0
            return not (y + h - 1 < gy0 - 1 or y > gy1 + 1 or x + w - 1 < gx0 - 1 or x > gx1 + 1)

        start = (py, px)
        dist = {start: 0.0}
        prev = {start: None}
        pq = [(0.0, start)]
        n = 0
        while pq and n < 5000:
            d, u = heapq.heappop(pq)
            n += 1
            if d > dist[u]:
                continue
            if u != start and at_goal(*u):
                path = []
                while prev[u] is not None:
                    u, a = prev[u]
                    path.append(a)
                return path[::-1]
            for a, (dy, dx) in mv.items():
                if (u, a) in self.dead_moves or self.blocked_moves[(u, a)] >= 1:
                    continue
                v = (u[0] + dy, u[1] + dx)
                if v in self.dead_cells:
                    continue
                c = self.cell_cost(f, avnow, ry, rx, *v)
                if c is None and unseen:
                    continue
                if c is None:
                    # Walking into the goal itself is allowed even if its colour is unknown.
                    if not at_goal(*v) or v[0] < 0 or v[1] < 0 or v[0] + h > 64 or v[1] + w > 64:
                        continue
                    c = 2 + self.params["unknown_cost"]
                nd = d + c
                if nd < dist.get(v, 1e9):
                    dist[v] = nd
                    prev[v] = (u, a)
                    heapq.heappush(pq, (nd, v))
        return None

    def moved_with_avatar(self, c):
        """True if this region changed on the last avatar move (it is driven by us, not a goal)."""
        if not self.last_was_move:
            return False
        return bool(self.last_diff[c["y0"]:c["y1"] + 1, c["x0"]:c["x1"] + 1].sum() >= 0.5 * c["area"])

    def reached(self, box):
        ry, rx = self.av_offsets()
        h, w = int(ry.max()) + 1, int(rx.max()) + 1
        y, x = self.av_pos
        gy0, gy1, gx0, gx1 = box[:4]
        if len(box) > 4 and box[4]:
            return (y, x) == (gy0, gx0)
        return not (y + h - 1 < gy0 - 1 or y > gy1 + 1 or x + w - 1 < gx0 - 1 or x > gx1 + 1)

    def avatar_mask(self, pos):
        m = np.zeros((64, 64), bool)
        if self.avatar is not None and pos is not None:
            ry, rx = self.av_offsets()
            m[np.clip(ry + pos[0], 0, 63), np.clip(rx + pos[1], 0, 63)] = True
        return m

    def dock_positions(self, f, tm, vals):
        """Positions where every pixel of one marker colour on the avatar lands on a pixel of the
        same colour elsewhere (pins meeting pins, a key meeting its lock). Marker colours are
        minority colours of the avatar."""
        ry, rx = np.nonzero(tm)
        h, w = tm.shape
        avm = self.avatar_mask(self.av_pos)
        n = len(vals)
        out = []
        for c, k in Counter(vals.tolist()).items():
            if k < 2 or k > 0.4 * n:
                continue
            oy, ox = np.nonzero((f == c) & ~avm & ~self.vol)
            if len(oy) < k or len(oy) > 300:
                continue
            sel = vals == c
            ay, ax = ry[sel], rx[sel]
            dy = (oy[:, None] - ay[None, :]).ravel()
            dx = (ox[:, None] - ax[None, :]).ravel()
            for (y, x), v in Counter(zip(dy.tolist(), dx.tolist())).most_common(6):
                if v < k:
                    break
                if y < 0 or x < 0 or y + h > 64 or x + w > 64 or (y, x) == tuple(self.av_pos):
                    continue
                out.append((int(c), int(y), int(x)))
        return out

    def turned(self, k):
        """The avatar template rotated by k quarter turns: (mask, colours)."""
        tm, vals = self.avatar
        g = np.full(tm.shape, -1, int)
        g[np.nonzero(tm)] = vals
        g = np.rot90(g, k)
        m = g >= 0
        return m, g[np.nonzero(m)].astype(np.uint8)

    def turn_for_dock(self, f):
        """If no docking position exists as the avatar is now but one exists after turning it,
        press a key known to turn it (or an untried key that might)."""
        if not self.params["dock"] or self.avatar is None or self.av_pos is None:
            return None
        if self.turns_left <= 0:
            return None
        tm, vals = self.avatar
        if any(("dock",) + d not in self.visited for d in self.dock_positions(f, tm, vals)):
            return None
        for k in (1, 2, 3):
            m, v = self.turned(k)
            if self.dock_positions(f, m, v):
                break
        else:
            return None
        if self.turn_keys:
            self.turns_left -= 1
            return min(self.turn_keys)
        return None

    def targets(self, f):
        comps = components(f, self.vol | self.avatar_mask(self.av_pos))
        total = Counter(f.ravel().tolist())
        avcols = set(self.avatar[1].tolist()) if self.avatar is not None else set()
        out = []
        if self.params["dock"] and self.avatar is not None and self.av_pos is not None:
            tm, vals = self.avatar
            for c, y, x in (self.safe("dock", self.dock_positions, f, tm, vals) or []):
                key = ("dock", c, y, x)
                if key in self.visited:
                    continue
                feats = (("dock",), ("dc", c))
                out.append((1.5, key, (y, y + tm.shape[0] - 1, x, x + tm.shape[1] - 1, True), feats))
        if self.avatar is not None and self.av_pos is not None:
            ry, rx = self.av_offsets()
            h, w = int(ry.max()) + 1, int(rx.max()) + 1
            same = Counter((c["color"], c["y1"] - c["y0"], c["x1"] - c["x0"]) for c in comps)
            for c in comps:
                if (c["y1"] - c["y0"] + 1, c["x1"] - c["x0"] + 1) != (h, w):
                    continue
                if same[(c["color"], h - 1, w - 1)] > 2:
                    continue  # repeated tiles are floor, not a slot
                if (c["y0"], c["x0"]) == tuple(self.av_pos) or self.moved_with_avatar(c):
                    continue
                key = ("fit", c["y0"], c["x0"])
                if key in self.visited:
                    continue
                feats = (("fit",), ("fc", c["color"]))
                score = 0.1 + sum(self.w(ft) for ft in feats) / len(feats)
                score -= 0.002 * (abs(c["y0"] - self.av_pos[0]) + abs(c["x0"] - self.av_pos[1]))
                out.append((score, key, (c["y0"], c["y1"], c["x0"], c["x1"], True), feats))
        if self.avatar is not None and self.av_pos is not None:
            ry, rx = self.av_offsets()
            ay0, ax0 = self.av_pos
            ay1, ax1 = ay0 + int(ry.max()), ax0 + int(rx.max())
        else:
            ay0 = ax0 = 99
            ay1 = ax1 = -99
        for c in comps:
            col = c["color"]
            share = total[col] / f.size
            if c["y0"] >= ay0 - 1 and c["y1"] <= ay1 + 1 and c["x0"] >= ax0 - 1 and c["x1"] <= ax1 + 1:
                continue  # part of the avatar (markings move with it)
            if self.moved_with_avatar(c):
                continue
            if share > 0.2 or c["area"] > 300:
                continue
            if self.passable[col] > 0 and self.blocking[col] == 0 and share > 0.005:
                continue  # floor the avatar already walks on
            if self.blocking[col] > self.passable[col] and share > 0.05:
                continue  # walls
            key = (col, c["y0"] // 3, c["x0"] // 3)
            if key in self.visited:
                continue
            feats = (("tc", col), ("ts", size_bucket(c["area"])), ("trare", bool(share < 0.01)),
                     ("tav", col in avcols))
            score = sum(self.w(ft) for ft in feats) / len(feats)
            score += 0.15 * (share < 0.01) + 0.1 * (col in avcols)
            if self.av_pos is not None:
                score -= 0.002 * (abs(c["y"] - self.av_pos[0]) + abs(c["x"] - self.av_pos[1]))
            out.append((score, key, (c["y0"], c["y1"], c["x0"], c["x1"]), feats))
        if self.params["indicator"]:
            pairs = self.safe("indicator", indicator_pairs, f, self.vol, self.floor_colours(f)) or []
            if pairs:
                adj = []
                for score, key, box, feats in out:
                    hit = [m for a, b, m in pairs for (y0, y1, x0, x1) in (a, b)
                           if not (box[1] < y0 - 1 or box[0] > y1 + 1 or box[3] < x0 - 1 or box[2] > x1 + 1)]
                    if hit and not any(hit):
                        continue  # the lock does not match the key yet: change the key first
                    adj.append((score + (1.0 if hit else 0.0), key, box, feats))
                out = adj
        out.sort(key=lambda t: -t[0])
        return out

    def floor_colours(self, f):
        total = Counter(f.ravel().tolist())
        return {c for c, n in total.items() if n > 0.15 * f.size}

    def navigate(self, f):
        if not self.params["nav"] or len(self.moves()) < 2 or self.avatar is None:
            return None
        pos = self.locate(f)
        if pos is None:
            self.lost = True  # the avatar changed shape or vanished: re-learn it by moving
            return None
        self.av_pos = pos
        self.seen_pos.add(pos)
        if self.goal is not None and self.reached(self.goal[1]):
            self.visited.add(self.goal[0])
            self.goal = None
            self.interact = 2
            return None
        if self.goal is None:
            t = self.safe("dock", self.turn_for_dock, f)
            if t is not None:
                self.why = "turn"
                return (t,)
        for _ in range(4):
            if self.goal is None:
                for score, key, box, feats in self.targets(f)[:8]:
                    if self.plan_to(f, box):
                        self.goal = (key, box, feats)
                        self.goal_steps = 0
                        self.goal_pos = set()
                        self.trace.append(feats)
                        break
                    self.visited.add(key)
                if self.goal is None:
                    return self.safe("select", self.select_other, f)
            key, box, feats = self.goal
            self.goal_pos.add(self.av_pos)
            ok = self.goal_steps <= min(self.params["target_patience"], 3 + 2 * len(self.goal_pos))
            path = self.plan_to(f, box) if ok else None
            if not path:
                self.visited.add(key)
                self.goal = None
                continue
            self.goal_steps += 1
            return (path[0],)
        return None

    def select_other(self, f):
        """Control identification. When the controlled object has nothing left to reach, click
        another object that shares its colours (another piece, a copy of the avatar): in many
        games a click chooses which object the keys move. The avatar is then re-learned by
        moving, and targets are recomputed for the new object."""
        if not self.params["select"] or 6 not in self.legal or self.avatar is None or self.selects >= 6:
            return None
        floor = Counter(f.ravel().tolist()).most_common(1)[0][0]
        own = self.avatar_mask(self.av_pos)
        avcols = set(self.avatar[1].tolist()) - {floor}
        n = int(own.sum())
        lab, k = label((f != floor) & ~self.vol, structure=EIGHT)
        best = None
        for i in range(1, k + 1):
            m = lab == i
            if (m & own).any():
                continue
            a = int(m.sum())
            if not 0.3 * n <= a <= 3 * n or not (set(f[m].tolist()) & avcols):
                continue
            ys, xs = np.nonzero(m)
            key = (int(ys.mean()) // 4, int(xs.mean()) // 4)
            if key in self.select_tried:
                continue
            j = ((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2).argmin()
            d = abs(ys.mean() - self.av_pos[0]) + abs(xs.mean() - self.av_pos[1])
            if best is None or d < best[0]:
                best = (d, key, int(xs[j]), int(ys[j]))
        if best is None:
            return None
        self.select_tried.add(best[1])
        self.selects += 1
        self.why = "select"
        self.visited = set()
        return (6, best[2], best[3])

    # ---------------- decision ----------------
    def act(self, obs):
        f = np.array(obs.frame[-1], dtype=np.uint8)
        self.last_f = f
        if obs.levels_completed != self.level:
            self.new_level(obs.levels_completed)
        s = self.key(f)
        self.frames[s] = f
        if self.start is None:
            self.start = s
        legal = list(obs.available_actions)
        self.legal_simple = set(a for a in legal if a in (1, 2, 3, 4))
        self.legal = set(legal)
        cands = self.candidates(s, f, legal)
        # Probe each simple action once so movement can be learned.
        for a, k, ft in cands:
            if k[0] == "simple" and a[0] not in self.disp and a not in self.tried[s] \
                    and self.probes[a[0]] < (2 if self.disp else 1) \
                    and a[0] not in self.undo_keys:
                self.probes[a[0]] += 1
                self.why = "probe"
                return a
        if 6 in legal and self.params["pattern"]:
            c = self.safe("pattern", self.mini.plan, f, self.vol)
            if c is not None:
                self.why = "pattern"
                return (6, int(c[0]), int(c[1]))
            a = self.safe("pattern", self.slots.plan, f, self.vol, legal) if self.params["pattern"] else None
            if a is not None:
                self.why = "slots"
                return tuple(int(v) for v in a)
        if self.interact > 0:
            self.interact -= 1
            mv = self.moves()
            for a, k, ft in cands:
                if k[0] == "simple" and a[0] not in mv and a not in self.tried[s]:
                    self.why = "interact"
                    return a
        if self.lost and self.moves():
            self.lost_steps = getattr(self, "lost_steps", 0) + 1
            # Give up quickly if moving does nothing (e.g. nothing is selected any more).
            if self.lost_steps <= 4 and not (self.lost_steps > 2 and self.stale >= 2):
                mv = sorted(self.moves())
                self.why = "relocate"
                return (mv[self.lost_steps % len(mv)],)
        else:
            self.lost_steps = 0
        a = None
        if self.cooldown > 0:
            self.cooldown -= 1
        elif self.stale > 14 and self.goal is not None:
            self.cooldown = 10
            self.visited.add(self.goal[0])
            self.goal = None
        else:
            a = self.navigate(f)
        if a is not None:
            self.why = f"nav pos={self.av_pos} goal={self.goal[0] if self.goal else None} moves={self.moves()}"
            return a
        self.why = "explore" 
        a, ft = self.explore(s, cands, f)
        if a is None:
            a = (legal[0],)
        if ft is not None and a[0] == 6:
            self.trace.append(ft)
        return a

    # ---------------- learning ----------------
    def observe(self, obs, a, nxt):
        from arcengine import GameState

        if a == RESET:
            self.since_reset = 0
            self.goal = None
            return
        self.since_reset += 1
        if nxt.levels_completed > self.level:
            return
        f0 = getattr(self, "last_f", None)
        if f0 is None:
            f0 = np.array(obs.frame[-1], dtype=np.uint8)
        s = self.key(f0)
        if nxt.state == GameState.GAME_OVER or not nxt.frame:
            self.tried[s].add(a)
            self.set_edge(s, a, "DEAD")
            self.td.observe(s, a, -1.0, None)
            if self.av_pos is not None and a[0] != 6:
                self.dead_moves.add((self.av_pos, a[0]))
                d = self.moves().get(a[0])
                if d is not None:
                    # Entering that cell killed us; avoid it from every direction.
                    self.dead_cells.add((self.av_pos[0] + d[0], self.av_pos[1] + d[1]))
                    self.safe("deadly", self.learn_deadly, nxt.frame)
            self.goal = None
            return
        f1 = np.array(nxt.frame[-1], dtype=np.uint8)
        if a[0] == 6:
            self.safe("pattern", self.mini.observe, f0, f1)
        self.safe("pattern", self.slots.observe, f0, f1, a)
        diff = f0 != f1
        self.update_volatile(diff)
        s = self.key(f0)
        diff &= ~self.vol
        self.last_diff = diff.copy()
        self.last_click = (a[1], a[2]) if a[0] == 6 else None
        self.last_was_move = a[0] in self.moves()
        anim = False
        if len(nxt.frame) > 1:
            # A sizeable animation that ends where it started (e.g. a Run button) still counts
            # as a response; a small shake (a refused click) does not.
            anim = max(int(((np.asarray(fr, np.uint8) != f0) & ~self.vol).sum()) for fr in nxt.frame[:-1]) >= 20
        t = self.key(f1)
        changed = t != s
        if a[0] == 6 and changed:
            self.recent_clicks.append((a[1], a[2]))
        novel = t not in self.frames
        pk = self.patch.get((s, a))
        if pk is not None:
            tr, hi = self.memo.get(pk, (0, 0))
            self.memo[pk] = (tr + 1, hi + int(changed))
        # A key that returns to the previous state right after a click is an undo key. (Arrow
        # keys also return after their opposite, so only clicks count as evidence.)
        if a[0] != 6 and changed and t == self.prev_state and self.prev_action[0] == 6:
            self.undo_keys.add(a[0])
        self.prev_state = s
        self.prev_action = a
        self.stale = 0 if novel else self.stale + 1
        kind = self.kind_of(s, a)
        if kind and a not in self.tried[s]:
            if kind[0] == "simple":
                self.simple.add(kind[1], (changed and novel) if self.params["credit_novel"] else changed)
            else:
                # Credit clicks that reach new states; re-selecting things that only cycle
                # between known states loses value.
                resp = (changed and novel) if self.params["credit_novel"] else changed
                hit = resp or (anim and not changed and self.params["anim_credit"])
                self.click_color.add(kind[1], hit)
                self.click_kind.add(kind, hit)
        before = self.av_pos
        if a[0] != 6:
            self.learn_motion(a[0], f0, f1, diff)
        self.tried[s].add(a)
        self.set_edge(s, a, t)
        self.frames[t] = f1
        self.world_changed = False
        if changed and self.avatar is not None:
            # A change beyond the avatar's own move means the world reacted: revisit targets.
            after = self.locate(f1)
            rest = diff & ~self.avatar_mask(before) & ~self.avatar_mask(after)
            self.why = getattr(self, "why", "") + f" rest={int(rest.sum())} before={before} after={after}"
            r = int(rest.sum())
            hist = self.rest_hist[a[0]]
            usual = sorted(hist)[len(hist) // 2] if len(hist) >= 3 else 0
            hist.append(r)
            if r > 6 and r > 2 * usual + 6:
                self.world_changed = True
                # Unusual reaction: the world changed, so earlier targets are worth revisiting.
                self.visited = {self.goal[0]} if self.goal else set()
                self.goal = None
        # TD backup on the experience graph: unusual world changes count as small rewards.
        self.td.observe(s, a, 0.3 if self.world_changed else 0.0, t)

    def learn_deadly(self, frames):
        """The rarest non-avatar colour that moved during the death animation is the killer.
        Its colour is avoided from then on (and kept a step away from), so hazards that move
        or strike are avoided wherever they are."""
        f0 = getattr(self, "last_f", None)
        if f0 is None or self.avatar is None or not self.params["deadly"] or not frames:
            return
        own = self.avatar_mask(self.av_pos)
        avcols = set(self.avatar[1].tolist())
        total = Counter(f0.ravel().tolist())
        seen = Counter()
        for fr in frames:
            g = np.asarray(fr, np.uint8)
            ch = (g != f0) & ~self.vol & ~binary_dilation(own, iterations=1)
            for c in set(g[ch].tolist()) | set(f0[ch].tolist()):
                seen[c] += 1
        cands = [c for c in seen if c not in avcols and 0 < total[c] < 0.05 * f0.size and self.passable[c] == 0]
        if cands:
            k = min(cands, key=lambda c: total[c])
            # The killer's whole body: colours touching the killer colour.
            body = set(f0[binary_dilation(f0 == k, iterations=1)].tolist())
            for c in body:
                if c not in avcols and 0 < total[c] < 0.05 * f0.size and self.passable[c] == 0:
                    self.deadly[c] += 1

    def update_volatile(self, diff):
        if not diff.any():
            return
        band = np.zeros_like(diff)
        band[:BAND, :] = band[-BAND:, :] = True
        band[:, :BAND] = band[:, -BAND:] = True
        ids, n = label(diff, structure=EIGHT)
        grew = False
        for i in range(1, n + 1):
            m = ids == i
            ys, xs = np.nonzero(m)
            hit = False
            if not (m & ~band).any():
                horiz = ys.min() >= 64 - BAND or ys.max() < BAND
                if horiz and ys.max() - ys.min() <= 2:
                    hit = True
                    m = np.zeros_like(m)
                    m[ys.min():ys.max() + 1, :] = True
                elif not horiz and xs.max() - xs.min() <= 2:
                    hit = True
                    m = np.zeros_like(m)
                    m[:, xs.min():xs.max() + 1] = True
            near_edge = min(ys.min(), xs.min(), 63 - ys.max(), 63 - xs.max()) <= 12
            if not hit and near_edge and len(ys) <= 3 and (ys.max() == ys.min() or xs.max() == xs.min()):
                k = ("r", int(ys.min())) if ys.max() == ys.min() else ("c", int(xs.min()))
                self.thin[k] += 1
                if self.thin[k] >= 2:
                    hit = True
                    m = np.zeros_like(m)
                    if k[0] == "r":
                        m[k[1], :] = True
                    else:
                        m[:, k[1]] = True
            if hit and not self.vol[m].all():
                self.vol |= m
                grew = True
        if grew:
            self.rekey()

    def learn_motion(self, act, f0, f1, diff):
        mot = find_motion(f0, f1, diff)
        if mot is None and diff.any():
            # Several things changed (e.g. a mirror image moving the other way): try each
            # cluster of changes, preferring the one where the avatar was.
            lab, n = label(binary_dilation(diff, iterations=3), structure=EIGHT)
            lab = lab * diff
            own = self.avatar_mask(self.av_pos)
            best = None
            for i in range(1, min(n, 6) + 1):
                part = lab == i
                m = find_motion(f0, f1, part)
                if m is None:
                    continue
                score = (part & own).sum() * 1000 + part.sum()
                if best is None or score > best[0]:
                    best = (score, m)
            mot = best[1] if best else None
        if mot is None and self.avatar is not None and self.av_pos is not None and act not in self.moves():
            old = self.avatar[0]
            if self.retemplate(f1, diff) and (old.shape != self.avatar[0].shape or (old != self.avatar[0]).any()):
                self.turn_keys.add(act)
        if mot is None:
            mv = self.moves()
            if act in mv and self.av_pos is not None:
                self.blocked_moves[(self.av_pos, act)] += 1
                if act not in self.disp:
                    self.guess_ok[act] = False if not diff.any() and self.blocked_moves[(self.av_pos, act)] > 1 else self.guess_ok.get(act, True)
            if act in mv and self.av_pos is not None and self.avatar is not None:
                # A known move did nothing: whatever is ahead blocks.
                dy, dx = mv[act]
                ry, rx = self.av_offsets()
                ny, nx = ry + self.av_pos[0] + dy, rx + self.av_pos[1] + dx
                ok = (ny >= 0) & (ny < 64) & (nx >= 0) & (nx < 64)
                own = self.avatar_mask(self.av_pos)
                ahead = f0[ny[ok], nx[ok]][~own[ny[ok], nx[ok]]]
                for c in set(ahead.tolist()):
                    if self.passable[c] == 0:
                        self.blocking[c] += 1
            return
        dy, dx, m1 = mot
        self.disp[act].append((dy, dx))
        self.lost = False
        if self.avatar is not None and self.av_pos is not None:
            # The known avatar, shifted by the same offset, is still all there: keep its
            # template (motion masks only see the edges that changed).
            ry, rx = self.av_offsets()
            ny, nx = ry + self.av_pos[0] + dy, rx + self.av_pos[1] + dx
            if ny.min() >= 0 and nx.min() >= 0 and ny.max() < 64 and nx.max() < 64:
                moved = np.zeros((64, 64), bool)
                moved[ny, nx] = True
                if (f1[ny, nx] == self.avatar[1]).mean() >= 0.9 and (m1 & moved).sum() >= 0.5 * m1.sum():
                    own0 = self.avatar_mask(self.av_pos)
                    for c in set(f0[moved & ~own0].tolist()):
                        self.passable[c] += 1
                    self.av_pos = (self.av_pos[0] + dy, self.av_pos[1] + dx)
                    return
        ys, xs = np.nonzero(m1)
        tm = m1[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
        ty, tx = np.nonzero(tm)
        self.avatar = (tm, f1[ty + ys.min(), tx + xs.min()])
        oy, ox = ys - dy, xs - dx
        ok = (oy >= 0) & (oy < 64) & (ox >= 0) & (ox < 64)
        oldmask = np.zeros((64, 64), bool)
        oldmask[oy[ok], ox[ok]] = True
        for c in set(f0[m1 & ~oldmask].tolist()):
            self.passable[c] += 1
        self.av_pos = (int(ys.min()), int(xs.min()))

    def retemplate(self, f1, diff):
        """The avatar changed appearance in place (rotated, resized, recoloured): take the new
        object at its old location as the template, so navigation can continue."""
        own = self.avatar_mask(self.av_pos)
        if not (diff & binary_dilation(own, iterations=2)).any():
            return
        cols = set(self.avatar[1].tolist()) | set(f1[diff & binary_dilation(own, iterations=6)].tolist())
        floorish = Counter(f1[binary_dilation(own, iterations=4) & ~own].tolist()).most_common(1)
        if floorish:
            cols.discard(floorish[0][0])
        lab, n = label(np.isin(f1, list(cols)), structure=EIGHT)
        ids = set(np.unique(lab[binary_dilation(own, iterations=1)]).tolist()) - {0}
        if not ids:
            return
        m = np.isin(lab, list(ids))
        if m.sum() > 3 * own.sum() + 20:
            return
        ys, xs = np.nonzero(m)
        tm = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
        ty, tx = np.nonzero(tm)
        self.avatar = (tm, f1[ty + ys.min(), tx + xs.min()])
        self.av_pos = (int(ys.min()), int(xs.min()))
        self.lost = False
        return True

    def kind_of(self, s, a):
        for b, k, _ in self.cands.get(s, []):
            if b == a:
                return k
        return None

    def set_edge(self, s, a, t):
        self.edges[(s, a)] = t
        self.adj[s] = [(b, u) for b, u in self.adj[s] if b != a] + [(a, t)]

    def rekey(self):
        mapping = {old: self.key(f) for old, f in self.frames.items()}
        m = lambda k: k if k == "DEAD" else mapping.get(k, k)
        edges = {}
        for (s, a), t in self.edges.items():
            edges[(m(s), a)] = m(t)
        self.edges = edges
        self.adj = defaultdict(list)
        for (s, a), t in edges.items():
            self.adj[s] = [(b, u) for b, u in self.adj[s] if b != a] + [(a, t)]
        tried = defaultdict(set)
        for s, v in self.tried.items():
            tried[m(s)] |= v
        self.tried = tried
        cands = {}
        for s, v in self.cands.items():
            cands.setdefault(m(s), v)
        self.cands = cands
        self.frames = {m(s): f for s, f in self.frames.items()}
        if self.start is not None:
            self.start = m(self.start)
