"""A small theory learner for keyboard games, after EMPA (Tsividis et al. 2021).

The world model is a program over object classes. A class is a colour seen by the avatar when
it steps into a cell. Each class has interaction rules from a small DSL, fitted from every
observed contact:

    pass      the avatar moves onto it, nothing else happens
    block     the avatar stays where it is
    destroy   the avatar moves onto it and it disappears (a pick-up; the agent state counts it)
    push      it moves one step ahead of the avatar
    kill      the life ends
    win       the level ends
    toggle X  (extra effect) every object of class X disappears or appears elsewhere

Rules may depend on the agent state (how many things were picked up this level): a door blocks
until a key is held. Like EMPA, the model keeps the maximum-a-posteriori rule for each
(class, state) pair, and a contradiction makes the rule conditional instead of discarding it.

Exploration: every class never contacted, or contacted only in another agent state, is an
exploratory goal (the outcome is what competing theories disagree on). Planning: breadth-first
search over predicted states (avatar position, removed and moved objects, picked count,
toggled classes), with novelty pruning, towards (1) a predicted win, (2) an exploratory
contact, (3) a pick-up that reduces a class count (subgoal). The plan is followed while its
predictions hold; a failed prediction refits the theory and replans.
"""
from collections import Counter, deque

import numpy as np

OUTCOMES = ("pass", "block", "destroy", "push", "kill", "win")


class Theory:
    def __init__(self):
        self.obs = {}  # class -> {state: Counter(outcome)}
        self.toggles = {}  # class -> set of classes that vanish when it is contacted
        self.click_rules = {}  # class -> Counter(none, stencil, select, change, win)
        self.contacted_states = {}  # class -> set of agent states seen
        self.fixed = set()  # classes too common to be doors or exits (walls, floors)
        self.feat = {}  # class -> colour-free features (for the cross-game prior)
        self.first = []  # (features, first outcome) of each class contacted: self-play data
        self.prior = None  # features -> Counter(outcome), learned across games
        self.present = frozenset()  # small classes visible now (set by the agent)
        self.win_ctx = {}  # class -> list of the small classes present at each win through it
        self.win_requires = {}  # class -> classes that must be gone before it wins
        self.stale_win = set()  # classes whose win failed since the world last changed

    VALUE = {"win": 3.0, "destroy": 1.0, "push": 0.2, "pass": 0.0, "block": -0.2, "kill": -3.0}

    def prior_prob(self, cls, outcome):
        if self.prior is None or cls not in self.feat:
            return 0.0
        c = self.prior.get(self.feat[cls])
        return c[outcome] / sum(c.values()) if c else 0.0

    def prior_value(self, cls):
        """Expected value of contacting a class never contacted, from the cross-game prior."""
        if self.prior is None or cls not in self.feat:
            return 0.0
        c = self.prior.get(self.feat[cls])
        if not c:
            return 0.0
        n = sum(c.values())
        return sum(self.VALUE.get(o, 0.0) * k for o, k in c.items()) / n

    # ---- fitting ----
    def observe(self, cls, outcome, state):
        if cls is None:
            return
        if cls not in self.obs and cls in self.feat:
            self.first.append((self.feat[cls], outcome))
        if cls in self.win_ctx and outcome != "win":
            self.stale_win.add(cls)  # it did not win this time: something must change first
        if outcome == "win":
            self.win_ctx.setdefault(cls, []).append(self.present - {cls})
            outcome_state = "any"
        elif outcome == "pass" and cls in self.win_ctx:
            # Termination learning (EMPA's count(class) == 0): this class ended a level before
            # but not now; classes present now but never at a win must be cleared first.
            seen = set().union(*self.win_ctx[cls])
            need = (self.present - {cls}) - seen
            if need:
                self.win_requires.setdefault(cls, set()).update(need)
                return
        self.obs.setdefault(cls, {}).setdefault(state, Counter())[outcome] += 1

    def observe_click(self, cls, outcome):
        """Click rules live in the same theory: clicking a class does nothing, changes cells by a
        stencil (the click model fits which), selects the thing the keys move, or ends the
        level."""
        if cls is not None:
            self.click_rules.setdefault(cls, Counter())[outcome] += 1

    def observe_toggle(self, cls, gone):
        if cls is not None and gone:
            self.toggles.setdefault(cls, set()).update(gone)

    def predict(self, cls, state):
        """The MAP outcome of contacting this class in this agent state, or None if unknown
        (never seen in this state, and seen in other states with different outcomes)."""
        o = self.obs.get(cls)
        if not o:
            return None
        if cls in self.win_ctx:
            req = self.win_requires.get(cls, set())
            if cls in self.stale_win:
                seen = Counter()
                for c in o.values():
                    seen.update({k: v for k, v in c.items() if k != "win"})
                return seen.most_common(1)[0][0] if seen else "pass"
            return "pass" if (req & self.present) else "win"
        if state in o:
            return o[state].most_common(1)[0][0]
        outs = Counter()
        for c in o.values():
            outs.update(c)
        # Seen only in other agent states. If every state gave the same outcome, assume it holds
        # (the simplest theory); a blocking class is retested when the agent state changes
        # (doors).
        if len(outs) == 1:
            out = next(iter(outs))
            # Blocking and passable classes are retested when the agent state changes (a door
            # after a key, an exit after the coins); other effects are assumed to hold.
            if out in ("block", "pass") and cls not in self.fixed:
                return None
            return out
        return None

    def known(self, cls):
        return cls in self.obs


class TheoryPlanner:
    """Search over predicted abstract states on the avatar's lattice."""

    def __init__(self, theory, max_nodes=4000):
        self.T = theory
        self.max_nodes = max_nodes

    def plan(self, classes, start, moves, floor, state0, explore=True, avoid=frozenset(), refused=frozenset()):
        """classes: dict position -> class (positions on the lattice the avatar can occupy).
        start: avatar position. moves: {key: (dy, dx)}. floor: the class of open floor.
        Returns (keys, kind) or (None, None)."""
        T = self.T
        start_state = (start, frozenset(), frozenset(), state0, frozenset())
        q = deque([(start_state, [])])
        seen_novel = {(start, state0)}
        n = 0
        best_sub = None
        cand = []
        while q and n < self.max_nodes and len(cand) < 6:
            (pos, removed, moved, picks, gone), path = q.popleft()
            n += 1
            for a, (dy, dx) in moves.items():
                nxt = (pos[0] + dy, pos[1] + dx)
                if nxt not in classes or nxt in avoid or (pos, a) in refused:
                    continue
                cls = self.cls_at(nxt, classes, removed, moved, gone, floor)
                out = floor_outcome = None
                if cls == floor:
                    out = "pass"
                else:
                    out = T.predict(cls, picks)
                if out is None:
                    if explore:
                        if T.prior is None:
                            return path + [a], ("explore", cls)
                        if T.prior_prob(cls, "kill") > 0.5:
                            continue  # the prior says this kind of thing usually kills
                        cand.append((T.prior_value(cls) - 0.05 * (len(path) + 1), path + [a], cls))
                        if len(cand) >= 6:
                            break
                    continue
                if out == "win":
                    return path + [a], ("win", cls)
                if out in ("block", "kill"):
                    continue
                nremoved, nmoved, npicks, ngone = removed, moved, picks, gone
                if out == "destroy":
                    nremoved = removed | {nxt}
                    npicks = (picks[0] + 1,) + tuple(picks[1:]) if isinstance(picks, tuple) else picks + 1
                elif out == "push":
                    beyond = (nxt[0] + dy, nxt[1] + dx)
                    if beyond not in classes or self.cls_at(beyond, classes, removed, moved, gone, floor) != floor:
                        continue
                    nmoved = frozenset((m for m in moved if m[1] != nxt)) | {(cls, beyond)}
                    nremoved = removed | {nxt}
                if cls in T.toggles:
                    ngone = gone | frozenset(T.toggles[cls])
                key = (nxt, npicks, len(nremoved), len(ngone), nmoved)
                if key in seen_novel:
                    continue
                seen_novel.add(key)
                npath = path + [a]
                if out == "destroy" and best_sub is None:
                    best_sub = (npath, ("pickup", cls))
                q.append(((nxt, nremoved, nmoved, npicks, ngone), npath))
        if cand:
            v, p, c = max(cand, key=lambda t: t[0])
            return p, ("explore", c)
        if best_sub is not None:
            return best_sub
        return None, None

    @staticmethod
    def cls_at(p, classes, removed, moved, gone, floor):
        for c, q in moved:
            if q == p:
                return c
        if p in removed:
            return floor
        c = classes[p]
        if c in gone:
            return floor
        return c
