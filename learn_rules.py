"""TD(lambda) over list-rule shapes, learned from the train split only.

When several one-piece rules fit a message's examples but give different answers for the asked
list, pipeline.Ctx.list_rule must choose. Each choice is an action described by the rule's shape
(numbers replaced by N). An episode is one training case: its choices, then a reward when the whole
reply is scored (+1 right, -1 wrong, 0 refused). Values are linear in the shape (one weight per
shape), updated by TD(lambda) with accumulating eligibility traces, gamma = 1, epsilon-greedy
exploration, and a replay buffer of every episode seen so far, replayed each epoch so later cases do
not wipe out what earlier ones taught. Output: learned_rules.json.
"""
import json, random, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import pipeline, learn_eval, mixed_train

random.seed(0)
W, ALPHA, LAM, EPS = {}, 0.3, 0.9, 0.3
pipeline.RULES = W


def choose(fits):
    if random.random() < EPS:
        return random.choice(fits)
    return max(fits, key=lambda f: W.get(pipeline.shape(f), 0))


def td(shapes, reward):
    """TD(lambda) along the episode: intermediate rewards are 0, the last step sees the reward."""
    e = {}
    for t, s in enumerate(shapes):
        e = {k: LAM * v for k, v in e.items()}
        e[s] = e.get(s, 0) + 1
        nxt = W.get(shapes[t + 1], 0) if t + 1 < len(shapes) else reward
        delta = nxt - W.get(s, 0)
        for k, v in e.items():
            W[k] = W.get(k, 0) + ALPHA * delta * v


cases = [c for c in mixed_train.CASES if learn_eval.split_of(c) == "train" and "lists" in c[0]]
replay = []
pipeline.CHOOSE = choose
for epoch in range(4):
    for c in cases:
        pipeline.TRACE.clear()
        res = learn_eval.run_case(c)[0]
        if pipeline.TRACE:
            replay.append((list(pipeline.TRACE), {"pass": 1, "wrong": -1}.get(res, 0)))
    for shapes, r in random.sample(replay, len(replay)):
        td(shapes, r)
    EPS *= 0.5
pipeline.CHOOSE = None
keep = {k: round(v, 2) for k, v in W.items() if abs(v) >= 0.05}
(HERE / "learned_rules.json").write_text(json.dumps(keep, separators=(",", ":")))
print(len(replay), "episodes;", len(keep), "rule shapes:", keep)
