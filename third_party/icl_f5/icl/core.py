"""The core of the code-only in-context learner.

An ICL problem is a list of (input, output) examples and a query input. The library answers it the way the
literature says transformers do, with the two routes kept separate (Pan et al. 2023):

  task recognition   pick a known operation that explains the examples (no parameters fitted)
  task learning      fit a small predictor to the examples over a feature map (ridge, a few GD steps,
                     decision lists, nearest neighbour, rule induction)

and a third route for sequences, induction copying (Olsson et al. 2022). Every candidate is scored by
leave-one-out on the examples themselves: refit (or re-pick) on n-1 examples and check the held-out one.
That score is also the confidence; the solver refuses when no candidate explains held-out examples well
enough.

A Learner has .name, .kind ('recognize' | 'learn' | 'induce'), .cost (a small prior penalty) and
.fit(examples) -> a predictor function x -> y (or None when it does not apply). A predictor may return
None to abstain on a query.
"""
from dataclasses import dataclass, field
import math


@dataclass
class Result:
    answer: object = None
    confidence: float = 0.0
    method: str = ""
    kind: str = ""
    refused: bool = True
    loo: tuple = (0, 0)
    ranking: list = field(default_factory=list)

    def __repr__(self):
        s = "REFUSED" if self.refused else repr(self.answer)
        return f"Result({s}, conf={self.confidence:.2f}, via={self.method}, loo={self.loo[0]}/{self.loo[1]})"


def default_match(a, b):
    if a is None:
        return False
    if isinstance(b, (list, tuple, set)) and not isinstance(a, (list, tuple)):
        return a in b
    return a == b


class Learner:
    name = "learner"
    kind = "learn"
    cost = 0.0

    def fit(self, examples):
        raise NotImplementedError


class FnLearner(Learner):
    """Wrap a function fit(examples) -> predictor."""

    def __init__(self, name, fitfn, kind="learn", cost=0.0):
        self.name, self._fit, self.kind, self.cost = name, fitfn, kind, cost

    def fit(self, examples):
        return self._fit(examples)


def loo_score(learner, examples, match=default_match, min_train=1):
    """Leave-one-out: (hits, trials). A fixed operation is refit on n-1 examples too, which for it just means
    checking that it is consistent with the rest; for fitted learners it is a real held-out test."""
    n = len(examples)
    hits = trials = 0
    for i in range(n):
        train = examples[:i] + examples[i + 1:]
        if len(train) < min_train:
            continue
        try:
            f = learner.fit(train)
        except Exception:
            f = None
        trials += 1
        if f is None:
            continue
        try:
            y = f(examples[i][0])
        except Exception:
            y = None
        hits += bool(match(y, examples[i][1]))
    return hits, trials


def train_score(f, examples, match=default_match):
    h = 0
    for x, y in examples:
        try:
            h += bool(match(f(x), y))
        except Exception:
            pass
    return h


class Solver:
    """Pick among learners by leave-one-out on the examples; refuse below a confidence threshold.

    confidence = (loo_hits + a) / (loo_trials + a + b), a Beta-smoothed held-out accuracy. With a=1, b=1 a
    learner that explains 3 of 3 held-out examples gets 0.8, 1 of 1 gets 0.67.
    """

    def __init__(self, learners, match=default_match, threshold=0.6, a=1.0, b=1.0, use_loo=True,
                 require_fit=True, prefer=("recognize", "induce", "learn")):
        self.learners = learners
        self.match = match
        self.threshold = threshold
        self.a, self.b = a, b
        self.use_loo = use_loo
        self.require_fit = require_fit
        self.prefer = prefer

    def rank(self, examples, query=None):
        out = []
        for L in self.learners:
            try:
                f = L.fit(examples)
            except Exception:
                f = None
            if f is None:
                continue
            tr = train_score(f, examples, self.match)
            if self.require_fit and tr < len(examples) and L.kind == "recognize":
                # a known operation must explain every example (noise-free tasks)
                continue
            if self.use_loo:
                h, t = loo_score(L, examples, self.match)
            else:
                h, t = tr, len(examples)
            conf = (h + self.a) / (t + self.a + self.b)
            ans = None
            if query is not None:
                try:
                    ans = f(query)
                except Exception:
                    ans = None
            pri = self.prefer.index(L.kind) if L.kind in self.prefer else len(self.prefer)
            out.append((conf - L.cost, -pri, L.name, L.kind, conf, (h, t), ans))
        out.sort(key=lambda r: (r[0], r[1]), reverse=True)
        return out

    def solve(self, examples, query):
        ranking = [r for r in self.rank(examples, query) if r[6] is not None]
        if not ranking:
            return Result(refused=True)
        best = ranking[0]
        res = Result(answer=best[6], confidence=best[4], method=best[2], kind=best[3], loo=best[5],
                     ranking=[(r[2], round(r[4], 3), r[5]) for r in ranking[:8]])
        res.refused = best[4] < self.threshold
        return res
