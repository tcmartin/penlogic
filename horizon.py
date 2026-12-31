"""Finite experience graph. Revalue earlier actions after later outcomes become known."""

from collections import Counter, defaultdict, deque
import random, math


class Planner:
    def __init__(self, seed, discount=0.94):
        self.rng = random.Random(seed)
        self.gamma = discount
        self.counts = Counter()
        self.visits = Counter()
        self.outcomes = defaultdict(Counter)
        self.parents = defaultdict(set)
        self.values = defaultdict(float)
        self.scores = defaultdict(dict)
        self.last = None
        self.history = deque(maxlen=12)
        self.bias = Counter()
        self.uses = Counter()

    def observe(self, s, a, reward, nxt):
        self.visits[s] += 1
        key = s, a
        self.counts[key] += 1
        self.outcomes[key][(reward, nxt)] += 1
        if nxt is not None:
            self.parents[nxt].add(key)
        self.history.append(a)
        if reward:
            # Also share decayed credit between similar actions in new states.
            for i, b in enumerate(reversed(self.history)):
                self.bias[b] += reward * (0.75 * self.gamma) ** i
        self.uses[a] += 1
        self.last = a
        if nxt is None:
            self.last = None
            self.history.clear()
        pending = deque([key])
        for _ in range(128):
            if not pending:
                break
            src, act = pending.popleft()
            dist = self.outcomes[src, act]
            expected = (
                sum(
                    n * (r + (0 if t is None else self.gamma * self.values[t]))
                    for (r, t), n in dist.items()
                )
                / self.counts[src, act]
            )
            self.scores[src][act] = expected
            old = self.values[src]
            self.values[src] = max(self.scores[src].values())
            if abs(old - self.values[src]) > 1e-5:
                pending.extend(sorted(self.parents[src], key=lambda p: p[1]))

    def choose(self, s, actions, explore=True):
        def score(a):
            v = self.scores[s].get(a, 0.0)
            if not explore:
                return v
            c = self.counts[s, a]
            dest = self.outcomes.get((s, a))
            bonus = 0
            if dest:
                _, t = dest.most_common(1)[0][0]
                if t == s:
                    bonus = -1
                elif t is not None:
                    bonus = 0.35 / math.sqrt(1 + self.visits[t])
            return (
                v
                + bonus
                + 1.2 / math.sqrt(c + 1)
                + 0.18 / math.sqrt(1 + self.uses[a])
                + 0.3 * self.bias[a] / math.sqrt(1 + self.uses[a])
                + 0.13 * (self.last == a)
                + self.rng.random() * 0.28
            )

        return max(actions, key=score)
