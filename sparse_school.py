"""Grow only the distinction needed to explain a failed prediction in that state."""

from trace_school import School


class AdaptiveSchool(School):
    def __init__(self, actions, observe, limit=50000):
        super().__init__(actions, observe, limit)
        self.split = {}
        self.prefix_cache = {}
        self.calls = 0

    def ask(self, seq):
        if seq not in self.traces and seq:
            previous = self.prefix_cache.get(seq)
            if previous is not None:
                self.traces[seq] = previous
            else:
                result = super().ask(seq)
                self.calls += 1
                # Store only prefixes near the end. Bound memory on long experiments.
                if len(self.prefix_cache) < 50000:
                    for k in range(max(1, len(seq) - 6), len(seq)):
                        self.prefix_cache[seq[:k]] = result[:k]
        return super().ask(seq)

    def identify(self, prefix):
        path = tuple(self.ask(prefix + (a,))[-1] for a in self.actions)
        while path in self.split:
            tail = self.split[path]
            path = path + (self.ask(prefix + tail)[-1],)
        return path

    def build(self):
        reps = []
        ids = {}

        def state(prefix):
            code = self.identify(prefix)
            if code not in ids:
                if len(reps) >= 512:
                    raise RuntimeError("too many states")
                ids[code] = len(reps)
                reps.append(prefix)
            return ids[code]

        state(())
        graph = []
        for p in reps:
            graph.append(
                {a: [state(p + (a,)), self.ask(p + (a,))[-1]] for a in self.actions}
            )
        return graph, reps

    def refine(self, graph, reps, seq):
        expected = self.ask(seq)
        state = 0
        for i, a in enumerate(seq):
            state, obs = graph[state][a]
            if obs == expected[i]:
                continue
            state = 0
            for j, b in enumerate(seq[:i]):
                incoming = reps[state] + (b,)
                state = graph[state][b][0]
                tail = seq[j + 1 : i + 1]
                if self.ask(reps[state] + tail)[-1] != expected[i]:
                    if self.ask(incoming + tail)[-1] != expected[i]:
                        raise ValueError("inconsistent reset")
                    code = self.identify(incoming)
                    self.split[code] = tail
                    return True
            raise ValueError("inconsistent observations")
        return False
