"""Code-only ARC-AGI-3 agent. It sees only frames, legal actions, level counts and game state.

Per level it builds a graph of hashed frames, tries untried actions in the order an online
action-effect model suggests, and walks the known graph to the nearest state that still has
untried actions. Statistics about which kinds of actions change the frame carry over between
levels of the same game.
"""

from collections import defaultdict, deque, Counter
import hashlib, math, random
import numpy as np
from scipy.ndimage import label

RESET = (0,)
BAND = 4  # pixels from the edge treated as possible status display


def components(f, conn4=True):
    """Single-colour connected regions: list of dicts with colour, area, bbox and a click point."""
    out = []
    structure = None if conn4 else np.ones((3, 3), int)
    for color in np.unique(f):
        ids, n = label(f == color, structure=structure)
        if n == 0:
            continue
        idx = np.arange(1, n + 1)
        for i in idx:
            ys, xs = np.nonzero(ids == i)
            area = len(ys)
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
            if ids[cy, cx] != i:
                j = ((ys - cy) ** 2 + (xs - cx) ** 2).argmin()
                cy, cx = ys[j], xs[j]
            out.append(dict(color=int(color), area=int(area), y0=int(y0), y1=int(y1),
                            x0=int(x0), x1=int(x1), x=int(cx), y=int(cy)))
    return out


def shape_bucket(c):
    a = c["area"]
    return 0 if a <= 2 else 1 if a <= 8 else 2 if a <= 40 else 3 if a <= 200 else 4


class Stats:
    """Beta counts for 'this kind of action changed the frame'."""

    def __init__(self, prior=(1.0, 1.0)):
        self.n = defaultdict(lambda: list(prior))

    def p(self, k):
        a, b = self.n[k]
        return a / (a + b)

    def add(self, k, changed):
        self.n[k][0 if changed else 1] += 1


class Agent:
    def __init__(self, baselines, seed=0, params=None, memory=None):
        self.rng = random.Random(seed)
        self.baselines = baselines
        self.params = dict(
            max_clicks=64,
            novelty=1.0,
        )
        if params:
            self.params.update(params)
        # Game-level memory (kept across levels).
        self.click_color = Stats()
        self.click_kind = Stats()
        self.simple = Stats()
        self.win_kinds = Counter()
        self.level = -1
        self.log = []

    # ----- per-level state -----
    def new_level(self, level):
        self.level = level
        self.edges = {}  # (s, a) -> s' or "DEAD"
        self.tried = defaultdict(set)
        self.cands = {}
        self.visits = Counter()
        self.parents = defaultdict(set)
        self.vol = np.zeros((64, 64), bool)
        self.start = None
        self.actions_in_level = 0
        self.since_reset = 0
        self.frames = {}
        self.adj = defaultdict(list)

    def key(self, f):
        g = f.copy()
        g[self.vol] = 16
        return hashlib.blake2b(g.tobytes(), digest_size=12).digest()

    def candidates(self, s, f, legal):
        if s in self.cands:
            return self.cands[s]
        out = []
        for a in legal:
            if a in (0, 6):
                continue
            out.append(((a,), ("simple", a)))
        if 6 in legal:
            comps = components(f)
            bg = Counter(f.ravel().tolist()).most_common(1)[0][0]
            scored = []
            for c in comps:
                if c["area"] > 64 * 64 * 0.4:
                    continue
                if self.vol[c["y"], c["x"]]:
                    continue
                kind = ("click", c["color"], shape_bucket(c), c["x1"] - c["x0"] + 1, c["y1"] - c["y0"] + 1)
                prio = self.click_prior(c, bg)
                scored.append((prio, (6, c["x"], c["y"]), kind))
            scored.sort(key=lambda t: -t[0])
            out += [(a, k) for _, a, k in scored[: self.params["max_clicks"]]]
        self.cands[s] = out
        return out

    def click_prior(self, c, bg):
        p = 0.5 * self.click_color.p(c["color"]) + 0.5 * self.click_kind.p(("k", c["color"], shape_bucket(c)))
        if c["color"] == bg:
            p *= 0.5
        if c["area"] <= 1:
            p *= 0.7
        return p

    def action_value(self, s, a, kind):
        if kind[0] == "simple":
            p = self.simple.p(kind[1])
        else:
            p = 0.5 * self.click_color.p(kind[1]) + 0.5 * self.click_kind.p(("k", kind[1], kind[2]))
        return p + 0.15 * self.win_kinds[kind[:2]]

    # ----- decision -----
    def act(self, obs):
        f = np.asarray(obs.frame[-1], dtype=np.uint8)
        if obs.levels_completed != self.level:
            self.new_level(obs.levels_completed)
        s = self.key(f)
        self.frames[s] = f
        if self.start is None:
            self.start = s
        legal = list(obs.available_actions)
        cands = self.candidates(s, f, legal)
        untried = [(self.action_value(s, a, k), a) for a, k in cands if a not in self.tried[s]]
        if untried:
            untried.sort(key=lambda t: -t[0])
            best = untried[0][0]
            # Break near ties randomly so repeated levels do not loop on one order.
            top = [a for v, a in untried if v >= best - 0.02]
            return self.rng.choice(top)
        path = self.path_to_frontier(s)
        if path:
            return path[0]
        if self.since_reset > 0:
            return RESET
        return self.rng.choice([a for a, _ in cands]) if cands else (legal[0],)

    def frontier_value(self, t):
        if t not in self.cands:
            return 0.0
        vals = [self.action_value(t, a, k) for a, k in self.cands[t] if a not in self.tried[t]]
        return max(vals) if vals else 0.0

    def path_to_frontier(self, s):
        # BFS over known non-fatal edges; RESET jumps to the level start.
        prev = {s: None}
        q = deque([s])
        best, best_score = None, -1e9
        depth = {s: 0}
        while q:
            u = q.popleft()
            if u != s:
                v = self.frontier_value(u)
                if v > 0:
                    sc = v - 0.08 * depth[u]
                    if sc > best_score:
                        best, best_score = u, sc
            if depth[u] > 60:
                continue
            nbrs = list(self.adj.get(u, []))
            if u == s and self.since_reset > 0 and self.start is not None:
                nbrs = nbrs + [(RESET, self.start)]
            for a, t in nbrs:
                if t == "DEAD" or t in prev:
                    continue
                prev[t] = (u, a)
                depth[t] = depth[u] + 1
                q.append(t)
        if best is None:
            return None
        path = []
        u = best
        while prev[u] is not None:
            p, a = prev[u]
            path.append(a)
            u = p
        return path[::-1]

    # ----- learning -----
    def observe(self, obs, a, nxt):
        f0 = np.asarray(obs.frame[-1], dtype=np.uint8)
        s = self.key(f0)
        self.actions_in_level += 1
        if a == RESET:
            self.since_reset = 0
            return
        self.since_reset += 1
        from arcengine import GameState

        f1 = np.asarray(nxt.frame[-1], dtype=np.uint8)
        diff = f0 != f1
        if nxt.levels_completed > obs.levels_completed:
            kind = self.kind_of(s, a)
            if kind:
                self.win_kinds[kind[:2]] += 1
            return
        if nxt.state == GameState.GAME_OVER:
            self.tried[s].add(a)
            self.set_edge(s, a, "DEAD")
            return
        # Status displays: changed pixels near the frame edge.
        if diff.any():
            band = np.zeros_like(diff)
            band[:BAND, :] = band[-BAND:, :] = True
            band[:, :BAND] = band[:, -BAND:] = True
            ids, n = label(diff, structure=np.ones((3, 3), int))
            newvol = False
            for i in range(1, n + 1):
                m = ids == i
                if (m & ~band).sum() == 0:
                    if not self.vol[m].all():
                        self.vol |= m
                        newvol = True
            if newvol:
                self.rekey()
                s = self.key(f0)
        t = self.key(f1)
        changed = t != s
        kind = self.kind_of(s, a)
        if kind and a not in self.tried[s]:
            if kind[0] == "simple":
                self.simple.add(kind[1], changed)
            else:
                self.click_color.add(kind[1], changed)
                self.click_kind.add(("k", kind[1], kind[2]), changed)
        self.tried[s].add(a)
        self.set_edge(s, a, t)
        self.frames[t] = f1

    def kind_of(self, s, a):
        for b, k in self.cands.get(s, []):
            if b == a:
                return k
        return None

    def set_edge(self, s, a, t):
        self.edges[(s, a)] = t
        self.adj[s] = [(b, u) for b, u in self.adj[s] if b != a] + [(a, t)]

    def rekey(self):
        """The volatile mask grew: recompute keys for every stored frame and merge the graph."""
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
