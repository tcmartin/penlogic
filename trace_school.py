"""Learn discrete predictive states from a resettable black box. Only the simulator executes actions."""

from collections import deque
import json, random, re, os
from pathlib import Path


class School:
    def __init__(self, actions, observe, limit=50000):
        self.actions = tuple(actions)
        if not 1 <= len(set(actions)) == len(self.actions) <= 16:
            raise ValueError
        self.observe = observe
        self.limit = limit
        self.traces = {}
        self.suffixes = [(a,) for a in self.actions]
        self.steps = 0

    def ask(self, seq):
        if not seq:
            return ()
        if seq not in self.traces:
            if len(self.traces) >= self.limit or len(seq) > 256:
                raise RuntimeError("experiment budget exhausted")
            out = tuple(self.observe(seq))
            if len(out) != len(seq) or not all(isinstance(v, str) for v in out):
                raise ValueError("need one observation per action")
            self.steps += len(seq)
            self.traces[seq] = out
        return self.traces[seq]

    def build(self):
        reps = []
        ids = {}

        def state(prefix):
            signature = tuple(self.ask(prefix + s)[-len(s) :] for s in self.suffixes)
            if signature not in ids:
                if len(reps) >= 512:
                    raise RuntimeError("too many states")
                ids[signature] = len(reps)
                reps.append(prefix)
            return ids[signature]

        state(())
        graph = []
        for p in reps:
            row = {}
            for a in self.actions:
                nxt = p + (a,)
                row[a] = [state(nxt), self.ask(nxt)[-1]]
            graph.append(row)
        return graph, reps

    def refine(self, graph, reps, seq):
        expected = self.ask(seq)
        state = 0
        for i, a in enumerate(seq):
            state, output = graph[state][a]
            if output != expected[i]:
                # Locate a merge that loses a future observation. Split on that suffix.
                state = 0
                for j, b in enumerate(seq[:i]):
                    state = graph[state][b][0]
                    tail = seq[j + 1 : i + 1]
                    if self.ask(reps[state] + tail)[-1] != expected[i]:
                        if tail in self.suffixes:
                            raise ValueError("non-deterministic observations")
                        self.suffixes.append(tail)
                        return True
                raise ValueError("inconsistent reset")
        return False

    def challenges(self, graph, reps):
        # Try each known outcome through every incoming edge, not just a state representative.
        goals = sorted({o for row in graph for _, o in row.values()})
        tests = [
            [tuple(path) for goal in goals if (path := plan(graph, goal, p))]
            for p in reps
        ]
        for p, row in zip(reps, graph):
            for a, (nxt, _) in row.items():
                for tail in tests[nxt]:
                    yield p + (a,) + tail

    def learn(self, seed=304, walks=240, length=24, directed=True):
        rng = random.Random(seed)
        for _ in range(128):
            graph, reps = self.build()
            # A new hypothesis must retain every observation, including failed explorations.
            if any(self.refine(graph, reps, x) for x in list(self.traces)):
                continue
            if any(
                self.refine(
                    graph,
                    reps,
                    rng.choice(reps) + tuple(rng.choices(self.actions, k=length)),
                )
                for _ in range(walks)
            ):
                continue
            if directed and any(
                self.refine(graph, reps, x) for x in self.challenges(graph, reps)
            ):
                continue
            return graph
        raise RuntimeError("refinement budget exhausted")


def follow(graph, actions):
    state = 0
    outputs = []
    for a in actions:
        state, o = graph[state][a]
        outputs.append(o)
    return state, outputs


def plan(graph, goal, history=()):
    start, _ = follow(graph, history)
    q = deque([(start, [])])
    seen = {start}
    while q:
        state, path = q.popleft()
        for a, (nxt, obs) in graph[state].items():
            if obs == goal:
                return path + [a]
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, path + [a]))


def save(graph, path):
    data = json.dumps(graph, separators=(",", ":"))
    with path.open("x") as f:
        f.write(data)


def handle(text):
    m = re.fullmatch(
        r"/plan ([a-z0-9_-]{1,40}) ([\w-]+)(?: after ([\w -]{1,300}))?", text
    )
    if not m:
        return
    folder = Path(
        os.environ.get(
            "PENLOGIC_MACHINES",
            Path(
                os.getenv(
                    "PENLOGIC_SKILLS",
                    Path(__file__).resolve().parent.parent / "learner-v1",
                )
            )
            / "machines",
        )
    )
    try:
        graph = json.loads((folder / (m[1] + ".json")).read_text())
        path = plan(graph, m[2], (m[3] or "").split())
        if path:
            return "Predicted actions — " + " ".join(path)
        return "No path to that observation in the learned model."
    except (KeyError, ValueError, IndexError, OSError, TypeError):
        return "Unknown machine or action."
