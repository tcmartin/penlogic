"""Induction copying with fuzzy matching over representations (part a of the library).

What the weights say the circuit is: a previous-token head writes "the token before me" into each position
(Glimmer layer 0 has 12 such heads; Qwen3.5-0.8B does it with DeltaNet convolutions), and an induction head
in a later layer queries with the current token and attends to positions whose previous token matches, then
copies the token there. In code:

    match(i) = sum_l decay^l * sim(t[n-1-l], t[i-l])         (l = 0 .. span-1)
    predict t[i+1] for the best i (or a softmax over i)

sim is 1 for the same token and, for different tokens, a similarity of their representations: case-folded
equality, shared stem, or the cosine of weight-derived vectors. Exact induction (the byte LM's match model)
is the special case sim = [a == b].
"""
import numpy as np


class FuzzyInduction:
    def __init__(self, vec=None, span=2, decay=0.5, min_cos=0.55, case=True, stem=True, temp=0.1, min_score=0.5):
        """vec: function token -> unit vector (or None). min_cos: below this cosine, two tokens do not match.
        min_score: refuse when the best match score (in units of one exact token match) is below this."""
        self.vec, self.span, self.decay, self.min_cos = vec, span, decay, min_cos
        self.case, self.stem, self.temp, self.min_score = case, stem, temp, min_score
        self._cache = {}

    def sim(self, a, b):
        if a == b:
            return 1.0
        key = (a, b) if a < b else (b, a)
        if key in self._cache:
            return self._cache[key]
        s = 0.0
        if self.case and a.lower() == b.lower():
            s = 0.95
        elif self.stem and len(a) > 3 and len(b) > 3 and a[:4].lower() == b[:4].lower() and abs(len(a) - len(b)) <= 3:
            s = 0.8
        elif self.vec is not None:
            va, vb = self.vec(a), self.vec(b)
            if va is not None and vb is not None:
                c = float(va @ vb)
                if c >= self.min_cos:
                    s = 0.5 + 0.4 * (c - self.min_cos) / (1 - self.min_cos)
        self._cache[key] = s
        return s

    def scores(self, toks):
        n = len(toks)
        out = []
        for i in range(n - 2, -1, -1):
            m = 0.0
            for l in range(self.span):
                if i - l < 0:
                    break
                s = self.sim(toks[n - 1 - l], toks[i - l])
                if l == 0 and s == 0:
                    m = 0.0
                    break
                m += (self.decay ** l) * s
            if m > 0:
                out.append((m, i))
        return out

    def predict(self, toks):
        """Returns (token, score, attention mass on it) or None."""
        sc = self.scores(toks)
        if not sc:
            return None
        best = max(m for m, _ in sc)
        if best < self.min_score:
            return None
        # softmax attention over candidate positions, votes for the token that followed each
        w = np.array([m for m, _ in sc])
        a = np.exp((w - best) / self.temp)
        a /= a.sum()
        votes = {}
        for (m, i), ai in zip(sc, a):
            votes[toks[i + 1]] = votes.get(toks[i + 1], 0) + ai
        tok, mass = max(votes.items(), key=lambda t: t[1])
        return tok, best, mass


def exact_induction():
    return FuzzyInduction(vec=None, case=False, stem=False, span=2, min_score=1.0)
