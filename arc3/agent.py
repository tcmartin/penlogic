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
from priors import RegionMatch, EffectModel, ClickModel
from theory import Theory, TheoryPlanner

RESET = (0,)
# The floor under a move is the changed colour that also surrounds the changed area (always,
# not only on near ties): stepping onto a goal tile otherwise makes the avatar colour the "floor".
RING_FLOOR = True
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
    if len(top) > 1 and (top[1][1] >= 0.7 * top[0][1] or RING_FLOOR):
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
                           unknown_cost=3.0, target_patience=40, odd_bonus=0.0, stuck_reset=1000, click_prior=(0.5, 0.5), anim_credit=False, memo=True, fresh_tie=0.05, credit_novel=False, dock=True, pattern=True, deadly=True, select=True, indicator=True, minimap=True, slotfill=True,
                           vol_strict=True, reset_cost=6.0, reset_fallback=False, replay=True, replay_bonus=0.5,
                           rmatch=True, objness=0.0, coincide=True, timer=True, coarse=True, refill=True, enter_goal=True, push=True, revisit=True, learned_targets=True, fit_strict=True, effect_model=True, em_weight=0.5, clickmodel=True, multipush=True, mirror_plan=False, select_model=True, vi_nav=True, vi_mode="fallback", vi_gamma=0.93, contact_values=False, cv_weight=1.0, carry=True, theory=False, theory_mode="voi", rule_prior=False,
                           rp_file=str(Path(__file__).resolve().parent / "rule_prior.json"),
                           cv_file=str(Path(__file__).resolve().parent / "contact_values.json"),
                           lt_file=str(Path(__file__).resolve().parent / "learned_targets.json"))
        if params:
            self.params.update(params)
        global RING_FLOOR
        RING_FLOOR = self.params.get("ring_floor", True)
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
        self.place_cols = set()  # colours of places pieces go to (learned in the game)
        self.contacts = []  # (colour features, action index) of contacts in this level
        self.level_steps = 0
        self.bar_dec = Counter()  # colour -> steps on which its count in the status area fell a little
        self.energy = None  # (now, most seen) for the status bar colour
        self.refill_sigs = []  # appearance of things that refilled the bar when touched
        self.pushable = set()  # colours of objects the avatar pushes by walking into them
        self.comp = None  # companion: an object that moves when the avatar moves (mask, colours)
        self.comp_disp = defaultdict(lambda: deque(maxlen=4))
        self.why_counts = {}  # decision source -> actions (diagnostics only)
        self.mini = MiniMap()
        self.slots = SlotFill()
        self.rmatch = RegionMatch()
        self.cmodel = ClickModel()  # kept across levels: stencil and colour cycle
        self.theory = Theory()  # kept across levels: interaction rules per class
        if self.params["rule_prior"]:
            try:
                import json
                raw = json.loads(Path(self.params["rp_file"]).read_text())["prior"]
                self.theory.prior = {tuple(json.loads(k)): Counter(v) for k, v in raw.items()}
            except Exception:
                self.theory.prior = None
        self.tplanner = TheoryPlanner(self.theory)
        self.effects = EffectModel()  # kept across levels: what each colour does when entered
        self.solution = []  # appearance signatures of what the last cleared level's solution touched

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
        self.close_contacts(cleared_last)
        self.mem["rules"] = list(self.theory.first)

    # ---------------- per-level state ----------------
    def close_contacts(self, cleared):
        """Monte-Carlo/TD targets for contact features: discounted return of the level clear
        from the time of each contact (0 if the level was not cleared). Kept in memory so that
        self-play can fit a cross-game prior of what a contact is worth."""
        g = self.params["vi_gamma"]
        T = getattr(self, "level_steps", 0)
        out = self.mem.setdefault("contacts", [])
        for x, t in self.contacts[-200:]:
            out.append((x, (g ** max(T - t, 0)) if cleared else 0.0))
        self.contacts = []
        self.level_steps = 0

    def new_level(self, level):
        if self.level >= 0 and level > self.level:
            self.credit(1)
            self.close_contacts(True)
        self.level = level
        self.edges = {}
        self.td = Planner(0, discount=0.9)
        self.adj = defaultdict(list)
        self.tried = defaultdict(set)
        self.cands = {}
        self.patch = {}
        self.obj_of = {}  # (state, click) -> id of the multi-colour object it hits
        self.memo = {}
        self.memo_prev = dict(getattr(self, "memo_look", {}))  # only what earlier levels showed
        prev_vol = getattr(self, "vol", None)
        self.vol = prev_vol.copy() if (self.params["carry"] and prev_vol is not None) else np.zeros((64, 64), bool)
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
        self.seen_area = set()
        self.area = None
        self.interact = 0
        self.stale = 0  # steps since the last never-seen state
        self.cooldown = 0  # explore-only steps after navigation stalls
        self.turns_left = 8
        self.selects = 0
        self.select_tried = set()
        self.mini.new_level()
        self.slots.new_level()
        self.comp_pos = None
        self.mirror_calls = 0
        self.revisits = 0
        self.since_revisit = 0
        self.picks = 0  # agent state for the theory: pick-ups this level
        self.t_pending = None  # (position, class, state) of a contact awaiting its outcome
        self.t_leave = []  # (position, class, state): judged destroy/pass once the avatar leaves
        self.t_floor = None
        self.hud_boxes = []  # indicator boxes found this level (part of the agent state)
        self.placed = set()
        self.want_select = False
        self.touch_out = {}  # colour -> {"vanished", "stayed", "refused"} seen this level
        self.touch_pending = []  # (colour, box) reached; judged once the avatar steps off
        self.death_times = []  # actions since the last reset at each death
        self.death_marks = []  # (time, state, action, avatar move, cell) recorded at each death
        self.timer_len = None  # lives last this many actions whatever the avatar does
        self.rmatch.new_level()
        self.cmodel.new_level()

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
            floor = Counter(f.ravel().tolist()).most_common(1)[0][0]
            olab, _ = label((f != floor) & ~self.vol, structure=EIGHT)
            dims = lambda c: (c["y1"] - c["y0"], c["x1"] - c["x0"])
            groups = defaultdict(Counter)
            for c in comps:
                groups[dims(c)][c["color"]] += 1
            scored = []
            sigf = self.sig_maker(f) if self.solution and self.params["replay"] else None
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
                self.obj_of[(s, act)] = int(olab[c["y"], c["x"]])
                v = self.click_value(kind, feats)
                if sigf is not None:
                    v += self.params["replay_bonus"] * self.sig_match(sigf(c))
                scored.append((v, act, kind, feats))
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
        if not self.params["memo"] or k is None:
            return 0.0
        if k not in self.memo:
            # Carried from earlier levels: the same-looking spot, anywhere.
            g = getattr(self, "memo_prev", {}).get(k[2]) if self.params["carry"] else None
            if g is None:
                return 0.0
            tries, hits = g
            return 0.05 if hits else -0.3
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

    def recent_penalty(self, a, s=None):
        """Clicking the same thing again usually undoes it; spread clicks over distinct objects."""
        if a[0] != 6:
            return 0.0
        if s is not None and self.params["objness"]:
            # Objectness: the parts of one object usually do the same thing when clicked, so
            # once one part was tried in this state the other parts wait their turn.
            o = self.obj_of.get((s, a), 0)
            if o and any(b[0] == 6 and self.obj_of.get((s, b), 0) == o for b in self.tried[s]):
                return self.params["objness"]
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
            other = [(self.action_value(k, ft) - self.recent_penalty(a, s) + self.memo_value(s, a), a, ft) for a, k, ft in cands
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
        untried = [(self.action_value(k, ft) - self.recent_penalty(a, s) + self.memo_value(s, a), a, ft)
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
        if self.since_reset > 0 and (self.params["reset_fallback"] or not cands):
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
                depth[t] = depth[u] + 1 + (self.params["reset_cost"] if a == RESET else 0.0)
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
                if self.params["coarse"] and self.area:
                    # Curiosity over areas, not pixels: an area counts as seen once the avatar
                    # has stood anywhere in it.
                    return (y // self.area, x // self.area) not in self.seen_area
                return (y, x) not in self.seen_pos
            if exact:
                return y == gy0 and x == gx0
            return not (y + h - 1 < gy0 - pad or y > gy1 + pad or x + w - 1 < gx0 - pad or x > gx1 + pad)

        pad = 0 if self.params["enter_goal"] else 1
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
        # Touching means standing on it (pick-ups, exits, switches); walls are found by bumping:
        # the planner may step into the goal, and a refused step drops the goal.
        pad = 0 if self.params["enter_goal"] else 1
        return not (y + h - 1 < gy0 - pad or y > gy1 + pad or x + w - 1 < gx0 - pad or x > gx1 + pad)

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
        if self.params["coincide"] and self.avatar is not None and self.av_pos is not None:
            out += self.safe("coincide", self.coincide_targets, f, comps) or []
        if self.avatar is not None and self.av_pos is not None:
            ry, rx = self.av_offsets()
            h, w = int(ry.max()) + 1, int(rx.max()) + 1
            same = Counter((c["color"], c["y1"] - c["y0"], c["x1"] - c["x0"]) for c in comps)
            for c in comps:
                if (c["y1"] - c["y0"] + 1, c["x1"] - c["x0"] + 1) != (h, w):
                    continue
                if same[(c["color"], h - 1, w - 1)] > 2:
                    continue  # repeated tiles are floor, not a slot
                if self.params["fit_strict"]:
                    share = total[c["color"]] / f.size
                    if (self.passable[c["color"]] > 0 and share > 0.005) or self.blocking[c["color"]] > self.passable[c["color"]] \
                            or share > 0.05:
                        continue  # a pocket of floor or a piece of wall is not a slot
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
        sigf = self.sig_maker(f, self.avatar_mask(self.av_pos)) if self.solution and self.params["replay"] else None
        lt = self.lt_weights() if self.params["learned_targets"] else None
        if lt is not None:
            cand = sorted({c["color"] for c in comps if total[c["color"]] / f.size <= 0.2}, key=lambda c: total[c])
            rank = {c: i for i, c in enumerate(cand)}
            nobj = Counter(c["color"] for c in comps)
            picked = any("vanished" in v for v in self.touch_out.values())
            step = max((max(abs(dy), abs(dx)) for dy, dx in self.moves().values()), default=1)
        rsig = None
        if self.params["refill"] and self.refill_sigs and self.low_energy():
            rsig = self.sig_maker(f, self.avatar_mask(self.av_pos))
        for c in comps:
            col = c["color"]
            share = total[col] / f.size
            if c["y0"] >= ay0 - 1 and c["y1"] <= ay1 + 1 and c["x0"] >= ax0 - 1 and c["x1"] <= ax1 + 1:
                continue  # part of the avatar (markings move with it)
            if self.moved_with_avatar(c):
                continue
            if share > 0.2 or c["area"] > 300:
                continue
            if col in self.pushable:
                continue  # pushed objects are moved by push planning, not walked to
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
            if sigf is not None:
                score += 2 * self.params["replay_bonus"] * self.sig_match(sigf(c))
            if self.params["effect_model"]:
                if self.effects.count(col) >= 1 and self.effects.prob(col, "die") > 0.5:
                    continue  # the fitted model says this kills
                score += self.params["em_weight"] * self.effects.value(col)
            if lt is not None:
                out_c = self.touch_out.get(col, set())
                r = min(rank.get(col, 3), 3)
                n = min(nobj[col], 3)
                near = self.av_pos is not None and (abs(c["y"] - self.av_pos[0]) + abs(c["x"] - self.av_pos[1])) / step <= 4
                phi = [r == 0, r == 1, r == 2, r == 3, n == 1, n == 2, n == 3, bool(out_c), "vanished" in out_c,
                       "stayed" in out_c, "refused" in out_c, picked, near, 1.0]
                score += sum(wi * float(v) for wi, v in zip(lt, phi))
            if rsig is not None:
                sg = rsig(c)
                if any(sg[0] == r[0] and sg[1] == r[1] for r in self.refill_sigs):
                    score += 3.0  # the bar is low: refill first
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
        if self.touch_pending:
            own = self.avatar_mask(pos)
            keep = []
            for col, (y0, y1, x0, x1) in self.touch_pending:
                if own[y0:y1 + 1, x0:x1 + 1].any():
                    keep.append((col, (y0, y1, x0, x1)))
                    continue
                k = "stayed" if (f[y0:y1 + 1, x0:x1 + 1] == col).any() else "vanished"
                self.touch_out.setdefault(col, set()).add(k)
                if self.params["effect_model"]:
                    self.effects.observe(col, "stay" if k == "stayed" else "vanish")
            self.touch_pending = keep
        mv = self.moves()
        step = max((max(abs(dy), abs(dx)) for dy, dx in mv.values()), default=1)
        area = max(4, 2 * step)
        if area != getattr(self, "area", None):
            self.area = area
            self.seen_area = {(y // area, x // area) for y, x in self.seen_pos}
        self.seen_area.add((pos[0] // area, pos[1] // area))
        if self.goal is not None and self.reached(self.goal[1]):
            if self.params["revisit"]:
                # Touching a target can change the world (a key opens doors): refused steps into
                # rare colours are tried again.
                self.forget_blocks(f)
            if isinstance(self.goal[0][0], int):
                self.touch_pending.append((self.goal[0][0], self.goal[1][:4]))
            if self.params["select_model"] and self.goal[0][:2] == ("coin", "self"):
                # A piece sits on its place: leave it there and take control of another piece.
                self.placed.add(tuple(self.av_pos))
                self.want_select = True
            self.visited.add(self.goal[0])
            self.goal = None
            self.interact = 2
            return None
        self.mirror_calls = getattr(self, "mirror_calls", 0)
        if self.params["theory"]:
            self.safe("theory", self.theory_leave, f)
            a = None
            if self.params["push"] and self.pushable:
                a = self.safe("push", self.push_step, f)  # a pushed object with a place comes first
                if a is not None:
                    self.goal = None
                    self.why = "push"
                    return (a,)
            a = self.safe("theory", self.theory_step, f)
            if a is not None:
                self.goal = None
                self.why = "theory"
                return (a,)
        if self.params["mirror_plan"] and self.comp is not None and self.comp_pos is not None and self.mirror_calls < 40:
            self.mirror_calls += 1
            a = self.safe("mirror_plan", self.comp_step, f)
            if a is not None:
                self.goal = None
                self.why = "mirror"
                return (a,)
        if self.params["push"] and self.pushable:
            # A pushed object with a target comes first; walking to other things would shove it
            # about.
            a = self.safe("push", self.push_step, f)
            if a is not None:
                self.goal = None
                self.why = "push"
                return (a,)
        if getattr(self, "want_select", False) and self.goal is None:
            self.want_select = False
            a = self.safe("select", self.select_other, f)
            if a is not None:
                return a
        if self.params["vi_nav"] and self.params["vi_mode"] == "first" and self.goal is None:
            a = self.safe("vi_nav", self.vi_step, f)
            if a is not None:
                self.why = "vi"
                return (a,)
        if self.goal is None:
            t = self.safe("dock", self.turn_for_dock, f)
            if t is not None:
                self.why = "turn"
                return (t,)
        for _ in range(4):
            if self.goal is None:
                left = self.timer_len - self.since_reset if self.timer_len else None
                for score, key, box, feats in self.targets(f)[:8]:
                    path = self.plan_to(f, box)
                    if path and left is not None and len(path) >= left:
                        continue  # cannot get there before the timer runs out
                    if path:
                        self.goal = (key, box, feats)
                        if key[:2] == ("coin", "self"):
                            # The colour of a place a piece should cover: such things are places,
                            # not pieces to select.
                            reg = f[box[0]:box[1] + 1, box[2]:box[3] + 1][~self.avatar_mask(self.av_pos)[box[0]:box[1] + 1, box[2]:box[3] + 1]]
                            if reg.size:
                                self.place_cols.add(Counter(reg.tolist()).most_common(1)[0][0])
                        self.goal_steps = 0
                        self.goal_pos = set()
                        self.trace.append(feats)
                        break
                    self.visited.add(key)
                if self.goal is None and self.params["revisit"] and self.visited and self.revisits < 3 \
                        and self.since_revisit > 8:
                    # Everything reachable has been touched and the level goes on: touching an
                    # earlier target again may now do something (an exit after the coins).
                    self.visited = set()
                    self.revisits += 1
                    self.since_revisit = 0
                    self.forget_blocks(f)
                    continue
                if self.goal is None and self.params["vi_nav"] and self.params["vi_mode"] == "fallback":
                    # Nothing left to aim at: plan by value iteration over the fitted model
                    # (uncertain colours are worth testing) before wandering.
                    a = self.safe("vi_nav", self.vi_step, f)
                    if a is not None:
                        self.why = "vi"
                        return (a,)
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

    def lt_weights(self):
        """Option weights learned by self-play on batched synthetic games (gpu_learn.py)."""
        if not hasattr(self, "_lt"):
            try:
                import json
                self._lt = json.loads(Path(self.params["lt_file"]).read_text())["w"]
            except Exception:
                self._lt = None
        return self._lt

    def forget_blocks(self, f):
        """The world changed: refused steps into rare colours (doors, gates) may work now."""
        total = Counter(f.ravel().tolist())
        self.blocked_moves.clear()
        for c in list(self.blocking):
            if total[c] < 0.05 * f.size:
                self.blocking[c] = 0

    def has_place(self, f, m, lab):
        """Is there a still object elsewhere with this piece's shape, or the outline of its box?"""
        ys, xs = np.nonzero(m)
        crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = crop.shape
        ring = np.ones_like(crop)
        ring[1:-1, 1:-1] = False
        for c in components(f, self.vol):
            if (c["y1"] - c["y0"] + 1, c["x1"] - c["x0"] + 1) != (h, w):
                continue
            if m[c["y0"]:c["y1"] + 1, c["x0"]:c["x1"] + 1].any():
                continue
            cm = f[c["y0"]:c["y1"] + 1, c["x0"]:c["x1"] + 1] == c["color"]
            if (cm == crop).all() and c["color"] not in set(f[m].tolist()):
                return True
            if crop.all() and min(h, w) >= 3 and (cm == ring).all():
                return True
        return False

    def select_other(self, f):
        """Control identification. When the controlled object has nothing left to reach, click
        another object that shares its colours (another piece, a copy of the avatar): in many
        games a click chooses which object the keys move. The avatar is then re-learned by
        moving, and targets are recomputed for the new object."""
        if not self.params["select"] or 6 not in self.legal or self.avatar is None or self.selects >= (12 if self.params["select_model"] else 6):
            return None
        floor = Counter(f.ravel().tolist()).most_common(1)[0][0]
        own = self.avatar_mask(self.av_pos)
        background = (f == floor)
        widen = self.params["select_model"] and bool(self.place_cols)
        if widen:
            # The floor the pieces stand on, and walls, are not pieces.
            ring = binary_dilation(own, iterations=2) & ~own
            local = Counter(f[ring].tolist()).most_common(1)[0][0] if ring.any() else floor
            background = (f == floor) | (f == local)
            for c in set(f.ravel().tolist()):
                if self.blocking[c] > self.passable[c]:
                    background |= f == c
        avcols = set(self.avatar[1].tolist()) - {floor}
        n = int(own.sum())
        lab, k = label(~background & ~self.vol, structure=EIGHT)
        masks = [lab == i for i in range(1, k + 1)]
        if widen:
            # Pieces that touch each other: also try each single-colour region on its own.
            for c in set(f[~background & ~self.vol].tolist()):
                lc, kc = label((f == c) & ~self.vol)
                masks += [lc == i for i in range(1, kc + 1)]
        best = None
        for m in masks:
            if (m & own).any():
                continue
            a = int(m.sum())
            ys, xs = np.nonzero(m)
            same_box = (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) == self.avatar[0].shape
            if self.params["select_model"] and set(f[m].tolist()) <= self.place_cols:
                continue  # a place, not a piece
            shares = bool(set(f[m].tolist()) & avcols) or same_box
            if not 0.3 * n <= a <= 3 * n:
                continue
            if not shares and not (widen and self.has_place(f, m, lab)):
                continue
            key = (int(ys.mean()) // 4, int(xs.mean()) // 4)
            if key in self.select_tried or (int(ys.min()), int(xs.min())) in getattr(self, "placed", set()):
                continue
            j = ((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2).argmin()
            d = abs(ys.mean() - self.av_pos[0]) + abs(xs.mean() - self.av_pos[1])
            if widen and not self.has_place(f, m, lab):
                d += 100  # pieces with somewhere to go first (a hole or outline of their shape)
            if best is None or d < best[0]:
                best = (d, key, int(xs[j]), int(ys[j]))
        if best is None:
            return None
        self.select_tried.add(best[1])
        self.selects += 1
        self.why = "select"
        self.visited = set()
        if widen:
            # The keys may now move the clicked piece: learn the avatar again from the next move.
            self.avatar, self.av_pos, self.goal = None, None, None
        return (6, best[2], best[3])

    # ---------------- online effect model ----------------
    def contact_colour(self, f, a):
        """The colour the avatar would step into with key a (majority of the newly covered cells)."""
        if self.avatar is None or self.av_pos is None:
            return None
        d = self.moves().get(a)
        if d is None:
            return None
        own = self.avatar_mask(self.av_pos)
        ry, rx = self.av_offsets()
        ny, nx = ry + self.av_pos[0] + d[0], rx + self.av_pos[1] + d[1]
        ok = (ny >= 0) & (ny < 64) & (nx >= 0) & (nx < 64)
        if not ok.any():
            return None
        m = np.zeros((64, 64), bool)
        m[ny[ok], nx[ok]] = True
        m &= ~own & ~self.vol
        if not m.any():
            return None
        return Counter(f[m].tolist()).most_common(1)[0][0]

    # ---------------- theory learner (EMPA-style) ----------------
    def obj_map(self, f):
        """Objects by appearance: 8-connected regions of non-common colours (multi-colour shapes
        included), each with a signature (its colours and its shape). Cached per frame."""
        key = hashlib.blake2b(f.tobytes() + bytes(str(self.av_pos), "ascii"), digest_size=8).digest()
        if getattr(self, "_om_key", None) == key:
            return self._om
        own = self.avatar_mask(self.av_pos)
        total = Counter(f[~own].ravel().tolist())
        # Common colours (floor, walls, background): many avatar-sized cells' worth of pixels.
        aarea = int(self.avatar[0].sum()) if self.avatar is not None else 9
        big = {c for c, n in total.items() if n >= min(0.15 * f.size, 6 * aarea)}
        m = ~np.isin(f, list(big)) & ~own & ~self.vol
        lab, n = label(m, structure=EIGHT)
        from scipy.ndimage import find_objects
        sigs = [None]
        for i, sl in enumerate(find_objects(lab), 1):
            part = lab[sl] == i
            cols = tuple(sorted(set(f[sl][part].tolist())))
            sig = (cols, part.shape, hashlib.blake2b(np.packbits(part).tobytes(), digest_size=6).digest())
            sigs.append(sig)
        cnt = Counter(sigs[1:])
        self._om_key, self._om = key, (lab, sigs, big, cnt, total)
        return self._om

    def class_at(self, om, pos, ry, rx, own):
        lab, sigs, big, cnt, total = om
        ny, nx = ry + pos[0], rx + pos[1]
        if ny.min() < 0 or nx.min() < 0 or ny.max() > 63 or nx.max() > 63:
            return None
        ids = lab[ny, nx]
        ids = ids[ids > 0]
        if len(ids):
            return sigs[int(np.bincount(ids).argmax())]
        return None

    def t_state(self, f):
        """Agent state for the theory: pick-ups, the avatar's appearance (orientation, colour)
        and the pictures in indicator boxes (places that changed far from the avatar when it
        touched something: a key display, a counter)."""
        av = b"" if self.avatar is None else np.packbits(self.avatar[0]).tobytes() + bytes(self.avatar[1].tolist())
        hud = b"".join(f[y0:y1 + 1, x0:x1 + 1].tobytes() for (y0, y1, x0, x1) in self.hud_boxes)
        return (self.picks, hashlib.blake2b(av + hud, digest_size=6).digest())

    def lattice_classes(self, f):
        """Class of every position the avatar could occupy: the object (by appearance) under its
        footprint there, else the majority common colour. Returns (classes, floor, step)."""
        mv = self.moves()
        step = max(max(abs(dy), abs(dx)) for dy, dx in mv.values())
        if any(abs(v) not in (0, step) for d in mv.values() for v in d):
            return None
        ry, rx = self.av_offsets()
        ah, aw = int(ry.max()) + 1, int(rx.max()) + 1
        py, px = self.av_pos
        ys = list(range(py % step, 64 - ah + 1, step))
        xs = list(range(px % step, 64 - aw + 1, step))
        if len(ys) * len(xs) > 2500:
            return None
        own = self.avatar_mask(self.av_pos)
        om = self.obj_map(f)
        lab, sigs, big, cnt, total = om
        self.theory.fixed.update(int(c) for c in big)
        self.theory.present = frozenset(cnt)
        aarea = int(self.avatar[0].sum())
        order = sorted(cnt, key=lambda sg: cnt[sg] * len(sg[0]))
        for r, sg in enumerate(order):
            if sg not in self.theory.feat:
                area = int(sg[1][0] * sg[1][1])
                self.theory.feat[sg] = (min(r, 3), min(cnt[sg], 3), int(area > aarea))
        g = np.where(own | self.vol, 255, f).astype(np.int16)
        classes = {}
        for y in ys:
            for x in xs:
                if self.vol[y:y + ah, x:x + aw].any():
                    continue
                c = self.class_at(om, (y, x), ry, rx, own)
                if c is None:
                    reg = g[y:y + ah, x:x + aw]
                    reg = reg[reg != 255]
                    if reg.size == 0:
                        continue
                    c = int(np.bincount(reg).argmax())
                classes[(y, x)] = c
        walked = [c for c in total if self.passable[c] > 0 and self.blocking[c] <= self.passable[c] and c in big]
        if walked:
            self.t_floor = int(max(walked, key=lambda c: total[c]))
        elif self.t_floor is None:
            ring = binary_dilation(own, iterations=2) & ~own
            self.t_floor = Counter(f[ring].tolist()).most_common(1)[0][0] if ring.any() else None
        classes[tuple(self.av_pos)] = self.t_floor
        return classes, self.t_floor, step

    def cell_class(self, f, pos):
        """Class of one lattice position (same rule as lattice_classes)."""
        ry, rx = self.av_offsets()
        own = self.avatar_mask(self.av_pos)
        om = self.obj_map(f)
        c = self.class_at(om, pos, ry, rx, own)
        if c is not None:
            return c
        ny, nx = ry + pos[0], rx + pos[1]
        if ny.min() < 0 or nx.min() < 0 or ny.max() > 63 or nx.max() > 63:
            return None
        m = np.zeros((64, 64), bool)
        m[ny, nx] = True
        m &= ~own & ~self.vol
        if not m.any():
            return None
        return int(Counter(f[m].tolist()).most_common(1)[0][0])

    def theory_step(self, f):
        """Plan with the best theory. A predicted win is always taken; exploratory contacts and
        pick-ups only when worth the actions left (value of information against the budget);
        otherwise the target-based navigator acts (it still feeds the theory)."""
        if self.avatar is None or self.av_pos is None or len(self.moves()) < 2:
            return None
        lc = self.lattice_classes(f)
        if lc is None:
            return None
        classes, floor, step = lc
        avoid = frozenset(self.dead_cells)
        refused = {k for k, v in self.blocked_moves.items() if v >= 1}
        st = self.t_state(f)
        keys, kind = self.tplanner.plan(classes, tuple(self.av_pos), self.moves(), floor, st, avoid=avoid,
                                        refused=refused)
        if not keys:
            return None
        mode = self.params["theory_mode"]
        if mode == "exploit" and kind[0] != "win":
            self.t_pending = None
            return None
        if mode == "voi" and kind[0] != "win":
            lvl = min(self.level, len(self.baselines) - 1)
            left = 5 * self.baselines[lvl] - getattr(self, "level_steps", 0)
            worth = len(keys) <= 0.5 * left
            if kind[0] == "explore":
                worth = worth and self.theory.prior_value(kind[1]) >= -0.5
            if not worth:
                self.t_pending = None
                return None
        if self.timer_len and len(keys) >= self.timer_len - self.since_reset:
            return None
        a = keys[0]
        d = self.moves()[a]
        tgt = (self.av_pos[0] + d[0], self.av_pos[1] + d[1])
        cls = classes.get(tgt)
        self.t_pending = (tgt, cls, st) if cls is not None and cls != floor else None
        self.t_kind = kind
        return a

    def theory_outcome(self, f0, f1, diff, before):
        """Classify the outcome of the contact just made, and effects elsewhere."""
        tgt, cls, st = self.t_pending
        self.t_pending = None
        if self.av_pos is None or before is None:
            return
        own = binary_dilation(self.avatar_mask(before) | self.avatar_mask(self.av_pos), iterations=2)
        far = diff & ~own & ~self.vol
        if far.any():
            # Something changed away from the avatar: an indicator (kept as part of the agent
            # state) or objects that vanished (a toggle rule).
            lab, n = label(binary_dilation(far, iterations=1))
            for i in range(1, min(n, 4) + 1):
                ys, xs = np.nonzero((lab == i) & far)
                if len(ys) and len(ys) <= 64:
                    box = (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))
                    if box not in self.hud_boxes and len(self.hud_boxes) < 4:
                        self.hud_boxes.append(box)
        if tuple(self.av_pos) == tuple(before):
            self.theory.observe(cls, "block", st)
            return
        cols = set(cls[0]) if isinstance(cls, tuple) else {cls}
        if getattr(self, "pushed", False) and cols & self.pushable:
            self.theory.observe(cls, "push", st)
            return
        self.t_leave.append((tgt, cls, st))
        c0 = Counter(f0[far].tolist())
        t0 = Counter(f0[~own].tolist())
        c1 = Counter(f1[~own].tolist())
        gone = {c for c, k in c0.items() if k >= 3 and c1[c] <= 0.5 * t0[c] and c not in cols}
        self.theory.observe_toggle(cls, gone)

    def click_rule(self, f0, f1, a):
        """Record the click's outcome as a rule for the clicked class."""
        x, y = a[1], a[2]
        lab, sigs, big, cnt, total = self.obj_map(f0)
        cls = sigs[int(lab[y, x])] if lab[y, x] else int(f0[y, x])
        d = (f0 != f1) & ~self.vol
        if not d.any():
            out = "none"
        elif self.cmodel.stencil_set() or self.cmodel.kind_eff:
            out = "stencil"
        elif getattr(self, "why", "").startswith("select"):
            out = "select"
        else:
            out = "change"
        self.theory.observe_click(cls, out)

    def theory_leave(self, f):
        keep = []
        own = self.avatar_mask(self.av_pos)
        for tgt, cls, st in self.t_leave:
            ry, rx = self.av_offsets()
            ny, nx = ry + tgt[0], rx + tgt[1]
            ok = (ny >= 0) & (ny < 64) & (nx >= 0) & (nx < 64)
            m = np.zeros((64, 64), bool)
            m[ny[ok], nx[ok]] = True
            if (m & own).any():
                keep.append((tgt, cls, st))
                continue
            now = self.cell_class(f, tgt)
            if now == cls:
                self.theory.observe(cls, "pass", st)
            else:
                self.theory.observe(cls, "destroy", st)
                self.picks += 1
        self.t_leave = keep

    # ---------------- pushing ----------------
    def learn_push(self, f0, f1, before):
        """The avatar walked into something that then appeared one step further on: that
        colour is pushed, not walked over."""
        d = (self.av_pos[0] - before[0], self.av_pos[1] - before[1])
        old, new = self.avatar_mask(before), self.avatar_mask(self.av_pos)
        ahead = self.avatar_mask((self.av_pos[0] + d[0], self.av_pos[1] + d[1])) & ~new
        entered = new & ~old
        if not ahead.any() or not entered.any():
            return
        c0 = Counter(f0[entered].tolist()).most_common(1)[0][0]
        c1 = Counter(f1[ahead].tolist()).most_common(1)[0][0]
        if c0 == c1 and c0 not in set(self.avatar[1].tolist()) and (f1[ahead] == c1).mean() >= 0.5 \
                and (f0[ahead] != c1).mean() >= 0.5:
            self.pushable.add(int(c0))
            self.pushed = True

    def push_step(self, f):
        """Sokoban-style planning: breadth-first search over (avatar, object) positions to put a
        pushed object on a still object of the same size and area (its target). Every
        object-target pair is tried, nearest first; the other pushed objects are obstacles.
        Returns the first key, 0 (reset) when a pushed object is stuck, or None."""
        mv = self.moves()
        own = self.avatar_mask(self.av_pos)
        ry, rx = self.av_offsets()
        ah, aw = int(ry.max()) + 1, int(rx.max()) + 1
        comps = components(f, self.vol | own)
        boxes = [c for c in comps if c["color"] in self.pushable and c["area"] < 200]
        if not boxes:
            return None
        avcols = set(self.avatar[1].tolist())
        total = Counter(f.ravel().tolist())
        pairs = []
        for b in boxes:
            bh, bw = b["y1"] - b["y0"] + 1, b["x1"] - b["x0"] + 1
            for t in comps:
                if t["color"] in self.pushable or t["color"] in avcols or (t["y1"] - t["y0"] + 1, t["x1"] - t["x0"] + 1) != (bh, bw):
                    continue
                if t["area"] != b["area"] or total[t["color"]] > 0.05 * f.size or ("push", t["y0"], t["x0"]) in self.visited:
                    continue
                if self.blocking[t["color"]] > self.passable[t["color"]]:
                    continue
                pairs.append((abs(t["y0"] - b["y0"]) + abs(t["x0"] - b["x0"]), b, t))
        if not pairs:
            return None
        pairs.sort(key=lambda p: p[0])
        tcols = {t["color"] for _, _, t in pairs}
        okc = {c for c in total if self.passable[c] > 0 and self.blocking[c] <= self.passable[c]
               and (c not in self.pushable or not self.params["multipush"])} | tcols
        for _, b, t in pairs[:6]:
            a = self.push_search(f, mv, own, ah, aw, b, t, okc)
            if a is not None:
                return a
        if getattr(self, "pushed", False) and self.since_reset > 0:
            # The objects were pushed somewhere they cannot come back from: start again.
            self.pushed = False
            return 0
        for _, b, t in pairs:
            self.visited.add(("push", t["y0"], t["x0"]))
        return None

    def push_search(self, f, mv, own, ah, aw, b, t, okc):
        bh, bw = b["y1"] - b["y0"] + 1, b["x1"] - b["x0"] + 1
        bmask = np.zeros((64, 64), bool)
        bmask[b["y0"]:b["y1"] + 1, b["x0"]:b["x1"] + 1] = True
        ignore = own | bmask
        okl = list(okc)

        def free(y, x, h, w):
            if y < 0 or x < 0 or y + h > 64 or x + w > 64:
                return False
            reg = f[y:y + h, x:x + w][~ignore[y:y + h, x:x + w]]
            return bool(np.isin(reg, okl).all())
        start = (tuple(self.av_pos), (b["y0"], b["x0"]))
        goal = (t["y0"], t["x0"])
        prev = {start: None}
        q = deque([start])
        n = 0
        while q and n < 6000:
            u = q.popleft()
            n += 1
            (ay, ax), (by, bx) = u
            if (by, bx) == goal:
                path = []
                while prev[u] is not None:
                    u, a = prev[u]
                    path.append(a)
                return path[-1] if path else None
            for a, (dy, dx) in mv.items():
                if self.blocked_moves[((ay, ax), a)] >= 1:
                    continue  # refused before from here (pushing into something fixed)
                ny, nx = ay + dy, ax + dx
                nb = (by, bx)
                hit = not (ny + ah <= by or ny >= by + bh or nx + aw <= bx or nx >= bx + bw)
                if hit:
                    nb = (by + dy, bx + dx)
                    if not free(nb[0], nb[1], bh, bw):
                        continue
                elif not free(ny, nx, ah, aw):
                    continue
                v = ((ny, nx), nb)
                if v not in prev:
                    prev[v] = (u, a)
                    q.append(v)
        return None

    # ---------------- resources ----------------
    def read_bar(self, f0, f1, a):
        """Status bar reading. The bar colour is the colour whose count inside the status area
        falls by a little on most steps. A jump up after a move means the avatar touched a refill:
        what it touched is remembered by appearance, and when the bar runs low those things become
        the first walk targets."""
        if not self.vol.any():
            return
        c0 = np.bincount(f0[self.vol], minlength=16)
        c1 = np.bincount(f1[self.vol], minlength=16)
        d = c1.astype(int) - c0.astype(int)
        for c in np.nonzero((d < 0) & (d >= -8))[0].tolist():
            self.bar_dec[c] += 1
        if not self.bar_dec:
            return
        bar, n = self.bar_dec.most_common(1)[0]
        if n < 3:
            return
        e = int(c1[bar])
        top = max(e, self.energy[1] if self.energy else 0)
        self.energy = (e, top)
        if d[bar] >= 3 and self.avatar is not None and self.av_pos is not None and a[0] in self.moves():
            own = self.avatar_mask(self.av_pos)
            near = binary_dilation(own, iterations=2)
            sigf = self.sig_maker(f0, own)
            for c in components(f0, self.vol | own):
                box = (slice(c["y0"], c["y1"] + 1), slice(c["x0"], c["x1"] + 1))
                if c["area"] < 0.05 * f0.size and (near[box] & (f0[box] == c["color"])).any():
                    sg = sigf(c)
                    if sg not in self.refill_sigs:
                        self.refill_sigs.append(sg)

    def low_energy(self):
        return self.energy is not None and self.energy[1] > 0 and self.energy[0] < 0.5 * self.energy[1]

    # ---------------- shape coincidence ----------------
    def learn_companion(self, act, f0, f1, diff, before):
        """Another object that moved on the same key press (a mirror image, a linked piece):
        remember its shape and how its step relates to the avatar's."""
        own = binary_dilation(self.avatar_mask(before) | self.avatar_mask(self.av_pos), iterations=1)
        rest = diff & ~own
        if rest.sum() < 3:
            return
        lab, n = label(binary_dilation(rest, iterations=2), structure=EIGHT)
        lab = lab * rest
        sizes = np.bincount(lab.ravel())[1:]
        part = lab == (1 + int(sizes.argmax()))
        m = find_motion(f0, f1, part)
        if m is None:
            return
        ey, ex, m1 = m
        if (m1 & self.avatar_mask(self.av_pos)).any():
            return
        ys, xs = np.nonzero(m1)
        tm = m1[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
        self.comp = (tm, f1[np.nonzero(m1)])
        self.comp_pos = (int(ys.min()), int(xs.min()))
        self.comp_disp[act].append((ey, ex))

    def comp_ratio(self):
        """(ry, rx): companion step = (ry * avatar dy, rx * avatar dx), if consistent."""
        mv = self.moves()
        ry, rx = set(), set()
        for a, lst in self.comp_disp.items():
            if not lst or a not in mv:
                continue
            (ey, ex), (dy, dx) = lst[-1], mv[a]
            if dy:
                ry.add(ey / dy)
            if dx:
                rx.add(ex / dx)
        if len(ry) == 1 and len(rx) == 1:
            a, b = ry.pop(), rx.pop()
            if a in (1.0, -1.0) and b in (1.0, -1.0):
                return a, b
        return None

    def coincide_targets(self, f, comps):
        """Shape coincidence: a moving object should come to rest on a still object of exactly the
        same shape (any colour). For the avatar the target is that object's position; for a
        companion it is the avatar position that puts the companion there."""
        out = []
        ry, rx = self.av_offsets()
        amask = self.avatar[0]
        own = self.avatar_mask(self.av_pos)
        shapes = []
        if not amask.all() or (self.params["select_model"] and min(amask.shape) >= 3):
            shapes.append(("self", amask, None))
        r = self.comp_ratio() if self.comp is not None and self.comp_pos is not None else None
        if r is not None:
            shapes.append(("comp", self.comp[0], r))
        ncol = Counter((c["color"], c["y1"] - c["y0"], c["x1"] - c["x0"]) for c in comps)
        for kind, mask, ratio in shapes:
            h, w = mask.shape
            for c in comps:
                if (c["y1"] - c["y0"] + 1, c["x1"] - c["x0"] + 1) != (h, w):
                    continue
                if ncol[(c["color"], h - 1, w - 1)] > 2 or self.blocking[c["color"]] > self.passable[c["color"]]:
                    continue  # repeated tiles and walls are not destinations
                crop = f[c["y0"]:c["y1"] + 1, c["x0"]:c["x1"] + 1] == c["color"]
                ring = np.ones_like(mask)
                ring[1:-1, 1:-1] = False
                # Same shape, or the outline of a solid block (a frame it should fill).
                solid_self = kind == "self" and mask.all()
                same = ((crop == mask).all() and not solid_self) or \
                    ((kind == "comp" or (solid_self and self.params["select_model"])) and mask.all() and min(h, w) >= 3 and (crop == ring).all())
                if not same or own[c["y0"]:c["y1"] + 1, c["x0"]:c["x1"] + 1].any():
                    continue
                if kind == "self":
                    y, x = c["y0"], c["x0"]
                else:
                    if (c["y0"], c["x0"]) == self.comp_pos:
                        continue
                    y = self.av_pos[0] + int((c["y0"] - self.comp_pos[0]) * ratio[0])
                    x = self.av_pos[1] + int((c["x0"] - self.comp_pos[1]) * ratio[1])
                if (y, x) == tuple(self.av_pos):
                    continue
                key = ("coin", kind, y, x)
                if key in self.visited or y < 0 or x < 0:
                    continue
                out.append((2.0, key, (y, y + amask.shape[0] - 1, x, x + amask.shape[1] - 1, True), (("coin", kind),)))
        return out

    def comp_step(self, f):
        """Plan for a companion (mirror image) whose moves can be blocked separately: breadth-
        first search over (avatar, companion) positions until the companion sits on a still
        object of its shape or on the outline of its block. Returns the first key or None."""
        r = self.comp_ratio()
        if r is None:
            return None
        mv = self.moves()
        own = self.avatar_mask(self.av_pos)
        cm = self.comp[0]
        ch, cw = cm.shape
        ry, rx = self.av_offsets()
        ah, aw = int(ry.max()) + 1, int(rx.max()) + 1
        cy0, cx0 = self.comp_pos
        cmask = np.zeros((64, 64), bool)
        cmask[cy0:cy0 + ch, cx0:cx0 + cw] = True
        comps = components(f, self.vol | own | cmask)
        ring = np.ones_like(cm)
        ring[1:-1, 1:-1] = False
        goals = []
        for c in comps:
            if (c["y1"] - c["y0"] + 1, c["x1"] - c["x0"] + 1) != (ch, cw) or ("mir", c["y0"], c["x0"]) in self.visited:
                continue
            crop = f[c["y0"]:c["y1"] + 1, c["x0"]:c["x1"] + 1] == c["color"]
            if (crop == cm).all() or (cm.all() and min(ch, cw) >= 3 and (crop == ring).all()):
                if self.blocking[c["color"]] <= self.passable[c["color"]]:
                    goals.append((c["y0"], c["x0"], c["color"]))
        if not goals:
            return None
        total = Counter(f.ravel().tolist())
        okc = {c for c in total if self.passable[c] > 0 and self.blocking[c] <= self.passable[c]} | {g[2] for g in goals}
        okl = list(okc)
        ignore = own | cmask

        def free(y, x, h, w):
            if y < 0 or x < 0 or y + h > 64 or x + w > 64:
                return False
            reg = f[y:y + h, x:x + w][~ignore[y:y + h, x:x + w]]
            return bool(np.isin(reg, okl).all())
        targets = {(g[0], g[1]) for g in goals}
        start = (tuple(self.av_pos), (cy0, cx0))
        prev = {start: None}
        q = deque([start])
        n = 0
        while q and n < 8000:
            u = q.popleft()
            n += 1
            (ay, ax), (cy, cx) = u
            if (cy, cx) in targets:
                path = []
                while prev[u] is not None:
                    u, a = prev[u]
                    path.append(a)
                return path[-1] if path else None
            for a, (dy, dx) in mv.items():
                na = (ay + dy, ax + dx)
                if not free(na[0], na[1], ah, aw) or self.blocked_moves[((ay, ax), a)] >= 1:
                    continue  # the avatar cannot move, so nothing moves
                nc = (cy + int(r[0] * dy), cx + int(r[1] * dx))
                collide = not (nc[0] + ch <= na[0] or nc[0] >= na[0] + ah or nc[1] + cw <= na[1] or nc[1] >= na[1] + aw)
                if not free(nc[0], nc[1], ch, cw) or collide:
                    nc = (cy, cx)
                v = (na, nc)
                if v != u and v not in prev:
                    prev[v] = (u, a)
                    q.append(v)
        for g in goals:
            self.visited.add(("mir", g[0], g[1]))
        return None

    def colour_features(self, f, col):
        """Colour-free description of a colour in this frame (for the cross-game prior)."""
        total = Counter(f.ravel().tolist())
        floorish = {c for c, n in total.items() if n > 0.05 * f.size}
        if col in floorish:
            return None
        rare = sorted((c for c in total if c not in floorish), key=lambda c: total[c])
        r = min(rare.index(col), 3) if col in rare else 3
        from scipy.ndimage import label as _label
        _, nobj = _label(f == col)
        aarea = int(self.avatar[0].sum()) if self.avatar is not None else 9
        per = total[col] / max(nobj, 1)
        avc = self.avatar is not None and col in set(self.avatar[1].tolist())
        return (float(r == 0), float(r == 1), float(r == 2), float(r == 3), float(nobj == 1), float(nobj == 2),
                float(nobj >= 3), float(per <= 2 * aarea), float(avc), float(self.effects.count(col) == 0), 1.0)

    def cv_weights(self):
        if not hasattr(self, "_cv"):
            try:
                import json
                self._cv = json.loads(Path(self.params["cv_file"]).read_text())["w"]
            except Exception:
                self._cv = None
        return self._cv

    def vi_step(self, f):
        """Dynamic programming on the fitted model: value iteration over avatar positions.
        Stepping onto a position earns the effect model's value of the rare colours under it
        (expected outcome plus an uncertainty bonus, with the self-play prior), refused and
        deadly positions are walls or traps, and the discount favours near rewards. Returns the
        key towards the best neighbour, or None when nothing is worth going for."""
        mv = self.moves()
        if len(mv) < 2 or self.avatar is None:
            return None
        step = max(max(abs(dy), abs(dx)) for dy, dx in mv.values())
        if any(abs(v) not in (0, step) for d in mv.values() for v in d):
            return None
        ry, rx = self.av_offsets()
        ah, aw = int(ry.max()) + 1, int(rx.max()) + 1
        py, px = self.av_pos
        ys = list(range(py % step, 64 - ah + 1, step))
        xs = list(range(px % step, 64 - aw + 1, step))
        if not ys or not xs or len(ys) * len(xs) > 2500:
            return None
        total = Counter(f.ravel().tolist())
        floorish = {c for c, n in total.items() if n > 0.05 * f.size}
        avcols = set(self.avatar[1].tolist())
        g0 = f.copy()
        g0[self.avatar_mask(self.av_pos)] = 255  # the avatar's own pixels count as nothing
        Y = np.array(ys)[:, None]
        X = np.array(xs)[None, :]
        H, W = len(ys), len(xs)

        def count(mask):
            ii = np.zeros((65, 65))
            ii[1:, 1:] = mask.cumsum(0).cumsum(1)
            return ii[Y + ah, X + aw] - ii[Y, X + aw] - ii[Y + ah, X] + ii[Y, X]
        ok = np.ones((H, W), bool)
        R = np.zeros((H, W))
        vm = count(self.vol.astype(float))
        ok &= vm == 0
        for col in set(np.unique(f).tolist()):
            if col in avcols and col not in floorish:
                continue
            n = count((g0 == col).astype(float))
            present = n > 0
            if not present.any():
                continue
            wall = self.blocking[col] > self.passable[col]
            deadly = (self.deadly[col] > 0 and self.passable[col] == 0) or \
                (self.effects.count(col) > 0 and self.effects.prob(col, "die") > 0.5)
            if wall or deadly:
                ok &= ~present
                continue
            if col not in floorish:
                v = self.effects.value(col)
                cw = self.cv_weights() if self.params["contact_values"] else None
                if cw is not None:
                    x = self.colour_features(f, col)
                    if x is not None:
                        v += self.params["cv_weight"] * sum(a * b for a, b in zip(cw, x))
                R = np.maximum(R, np.where(present, v, 0.0))
        for (y, x) in self.dead_cells:
            if y in ys and x in xs:
                ok[ys.index(y), xs.index(x)] = False
        ok[ys.index(py), xs.index(px)] = True
        if not ok.any() or R.max() <= 0.05:
            return None
        V = np.zeros((H, W))
        g = self.params["vi_gamma"]
        for _ in range(H + W + 10):
            best = np.full((H, W), -1e9)
            for dy, dx in mv.values():
                sy, sx = dy // step, dx // step
                Q = np.full((H, W), -1e9)
                src = (slice(max(0, -sy), H - max(0, sy)), slice(max(0, -sx), W - max(0, sx)))
                dst = (slice(max(0, sy), H - max(0, -sy)), slice(max(0, sx), W - max(0, -sx)))
                Q[src] = np.where(ok[dst], R[dst] + g * V[dst], -1e9)
                best = np.maximum(best, Q)
            newV = np.where(ok, np.maximum(best, 0.0), 0.0)
            if np.abs(newV - V).max() < 1e-4:
                V = newV
                break
            V = newV
        i0, j0 = ys.index(py), xs.index(px)
        choice, cv = None, 0.05
        for a, (dy, dx) in mv.items():
            i, j = i0 + dy // step, j0 + dx // step
            if 0 <= i < H and 0 <= j < W and ok[i, j] and self.blocked_moves[((py, px), a)] < 1:
                q = R[i, j] + g * V[i, j]
                if q > cv:
                    choice, cv = a, q
        return choice

    # ---------------- what solved the last level ----------------
    def sig_maker(self, f, hide=None):
        """Appearance signatures of single-colour regions: (colour, shape) and the whole
        multi-colour object around them. Positions are left out, so the same-looking thing in
        the next level matches."""
        floor = Counter(f.ravel().tolist()).most_common(1)[0][0]
        m = (f != floor) & ~self.vol
        if hide is not None:
            m &= ~hide
        lab, _ = label(m, structure=EIGHT)
        from scipy.ndimage import find_objects
        boxes = find_objects(lab)
        cache = {}

        def sig(c):
            col = c["color"]
            crop = f[c["y0"]:c["y1"] + 1, c["x0"]:c["x1"] + 1] == col
            shape = hashlib.blake2b(bytes(crop.shape) + np.packbits(crop).tobytes(), digest_size=8).digest()
            i = int(lab[c["y"], c["x"]])
            obj = None
            if i:
                if i not in cache:
                    sl = boxes[i - 1]
                    g = np.where(lab[sl] == i, f[sl], 255).astype(np.uint8)
                    cache[i] = hashlib.blake2b(bytes(g.shape) + g.tobytes(), digest_size=8).digest() if g.size <= 900 else None
                obj = cache[i]
            return (col, shape, obj)
        return sig

    def sig_match(self, sg):
        best = 0.0
        for col, shape, obj in self.solution:
            if obj is not None and sg[2] == obj:
                return 1.0
            if sg[0] == col and sg[1] == shape:
                best = max(best, 0.7)
            elif sg[1] == shape:
                best = max(best, 0.3)
        return best

    def record_solution(self, f0, a):
        """Goal inference from the level-clearing transition. The shortest known route from the
        level start to the clearing action is the evidence: every click on it, and the things the
        avatar touched with the last move, are remembered by appearance. In the next level,
        same-looking things are tried first."""
        s = self.key(f0)
        prev = {self.start: None}
        q = deque([self.start])
        while q:
            u = q.popleft()
            if u == s:
                break
            for b, t in self.adj.get(u, []):
                if t != "DEAD" and t not in prev:
                    prev[t] = (u, b)
                    q.append(t)
        steps = [(s, a)]
        u = s if s in prev else None
        while u is not None and prev[u] is not None:
            p, b = prev[u]
            steps.append((p, b))
            u = p
        sigs = []
        for u, b in steps:
            f = self.frames.get(u) if u != s else f0
            if f is None or b[0] != 6:
                continue
            sigf = self.sig_maker(f)
            for c in components(f, self.vol):
                if c["x0"] <= b[1] <= c["x1"] and c["y0"] <= b[2] <= c["y1"] and f[b[2], b[1]] == c["color"]:
                    sigs.append(sigf(c))
                    break
        if a[0] != 6 and self.avatar is not None and self.av_pos is not None:
            d = self.moves().get(a[0], (0, 0))
            pos = (self.av_pos[0] + d[0], self.av_pos[1] + d[1])
            own = self.avatar_mask(self.av_pos)
            near = binary_dilation(self.avatar_mask(pos), iterations=1) & ~own
            sigf = self.sig_maker(f0, own)
            for c in components(f0, self.vol | own):
                box = (slice(c["y0"], c["y1"] + 1), slice(c["x0"], c["x1"] + 1))
                if c["area"] < 0.2 * f0.size and (near[box] & (f0[box] == c["color"])).any():
                    sigs.append(sigf(c))
        if sigs:
            self.solution = sigs[:12]

    # ---------------- decision ----------------
    def act(self, obs):
        self.why = ""
        a = self._act(obs)
        k = (self.why.split() or ["?"])[0]
        self.why_counts[k] = self.why_counts.get(k, 0) + 1
        return a

    def _act(self, obs):
        f = np.array(obs.frame[-1], dtype=np.uint8)
        self.since_revisit = getattr(self, "since_revisit", 0) + 1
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
            c = self.safe("minimap", self.mini.plan, f, self.vol)
            if c is not None:
                self.why = "pattern"
                return (6, int(c[0]), int(c[1]))
            a = self.safe("slotfill", self.slots.plan, f, self.vol, legal)
            if a is not None:
                self.why = "slots"
                return tuple(int(v) for v in a)
            # Click planning is for boards: not in games where keys move an avatar.
            a = self.safe("clickmodel", self.cmodel.plan, f, self.vol, legal) if len(self.moves()) < 2 else None
            if a is not None:
                self.why = "clickmodel"
                return tuple(int(v) for v in a)
            a = self.safe("rmatch", self.rmatch.plan, f, self.vol, legal)
            if a is not None:
                self.why = "rmatch"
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
            if not self.why.startswith("theory"):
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
            self.pushed = False
            return
        self.since_reset += 1
        f0 = getattr(self, "last_f", None)
        if f0 is None:
            f0 = np.array(obs.frame[-1], dtype=np.uint8)
        contact = self.contact_colour(f0, a[0]) if self.params["effect_model"] and a[0] != 6 else None
        if self.params["theory"] and self.t_pending is None and a[0] != 6 and self.avatar is not None \
                and self.av_pos is not None and a[0] in self.moves():
            # Every contact is evidence for the theory, whoever chose the move.
            d = self.moves()[a[0]]
            tgt = (self.av_pos[0] + d[0], self.av_pos[1] + d[1])
            cls = self.safe("theory", self.cell_class, f0, tgt)
            if cls is not None and cls != self.t_floor:
                self.t_pending = (tgt, cls, self.t_state(f0))
        self.level_steps = getattr(self, "level_steps", 0) + 1
        if contact is not None:
            x = self.safe("contact_rec", self.colour_features, f0, contact)
            if x is not None:
                self.contacts.append((x, self.level_steps))
        if nxt.levels_completed > self.level:
            self.effects.observe(contact, "clear")
            if self.t_pending is not None and a[0] != 6:
                self.theory.observe(self.t_pending[1], "win", self.t_pending[2])
            self.t_pending = None
            if self.params["replay"]:
                self.safe("replay", self.record_solution, f0, a)
            return
        s = self.key(f0)
        if nxt.state == GameState.GAME_OVER or not nxt.frame:
            t = self.since_reset
            if not (self.params["timer"] and any(abs(t - u) <= 1 for u in self.death_times)):
                self.effects.observe(contact, "die")
                if self.t_pending is not None and a[0] != 6:
                    self.theory.observe(self.t_pending[1], "kill", self.t_pending[2])
            self.t_pending = None
            if self.params["timer"] and any(abs(t - u) <= 1 for u in self.death_times):
                # Two lives ended after the same number of actions: a timer (energy, moves left),
                # not a place. Take back what the earlier deaths at this time taught.
                self.death_times.append(t)
                self.timer_len = min(self.timer_len or t, t)
                for u, s0, a0, mv0, cell, dd in self.death_marks:
                    if abs(u - t) <= 1:
                        self.deadly.subtract(dd)
                        self.dead_moves.discard(mv0)
                        self.dead_cells.discard(cell)
                        if self.edges.get((s0, a0)) == "DEAD":
                            del self.edges[(s0, a0)]
                            self.adj[s0] = [(b, u2) for b, u2 in self.adj[s0] if b != a0]
                            self.tried[s0].discard(a0)
                self.death_marks = [m for m in self.death_marks if abs(m[0] - t) > 1]
                self.goal = None
                return
            self.death_times.append(t)
            self.tried[s].add(a)
            self.set_edge(s, a, "DEAD")
            self.td.observe(s, a, -1.0, None)
            cell = mv0 = None
            before_deadly = Counter(self.deadly)
            if self.av_pos is not None and a[0] != 6:
                mv0 = (self.av_pos, a[0])
                self.dead_moves.add(mv0)
                d = self.moves().get(a[0])
                if d is not None:
                    # Entering that cell killed us; avoid it from every direction.
                    cell = (self.av_pos[0] + d[0], self.av_pos[1] + d[1])
                    self.dead_cells.add(cell)
                    self.safe("deadly", self.learn_deadly, nxt.frame)
            self.death_marks.append((t, s, a, mv0, cell, self.deadly - before_deadly))
            self.goal = None
            return
        f1 = np.array(nxt.frame[-1], dtype=np.uint8)
        if a[0] == 6 and self.params["theory"]:
            self.safe("theory", self.click_rule, f0, f1, a)
        if a[0] == 6:
            self.safe("minimap", self.mini.observe, f0, f1)
            self.safe("rmatch", self.rmatch.observe_click, f0, f1, a[1], a[2], self.vol)
            self.safe("clickmodel", self.cmodel.observe, f0, f1, a[1], a[2], self.vol)
        self.safe("slotfill", self.slots.observe, f0, f1, a)
        diff = f0 != f1
        self.update_volatile(diff)
        s = self.key(f0)
        diff &= ~self.vol
        self.last_diff = diff.copy()
        if self.params["refill"] and a[0] != 6:
            self.safe("refill", self.read_bar, f0, f1, a)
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
            if not hasattr(self, "memo_look"):
                self.memo_look = {}
            tr, hi = self.memo_look.get(pk[2], (0, 0))
            self.memo_look[pk[2]] = (tr + 1, hi + int(changed))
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
            if self.params["theory"] and self.t_pending is not None:
                self.safe("theory", self.theory_outcome, f0, f1, diff, before)
            if contact is not None and a[0] in self.moves():
                pushed_now = getattr(self, "pushed", False) and contact in self.pushable
                self.effects.observe(contact, "blocked" if self.av_pos == before else ("push" if pushed_now else "pass"))
            if self.params["coincide"] and before is not None and self.av_pos != before:
                self.safe("coincide", self.learn_companion, a[0], f0, f1, diff, before)
            if self.params["push"] and before is not None and self.av_pos is not None and self.av_pos != before:
                self.safe("push", self.learn_push, f0, f1, before)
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
        if self.params["theory"] and changed and self.avatar is not None:
            # Something besides the avatar changed: a failed win may work now.
            own = binary_dilation(self.avatar_mask(before) | self.avatar_mask(self.av_pos), iterations=1)
            if (diff & ~own).sum() > 2:
                self.theory.stale_win = set()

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
            if self.params["vol_strict"]:
                # A thin line of changes masks its whole row (or column) only when that row is
                # near the top or bottom (column near the left or right): status bars sit at the
                # frame's edge, the play area does not.
                if ys.max() == ys.min():
                    near_edge = ys.min() <= 12 or ys.min() >= 51
                else:
                    near_edge = xs.min() <= 12 or xs.min() >= 51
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
                    self.touch_out.setdefault(int(c), set()).add("refused")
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
