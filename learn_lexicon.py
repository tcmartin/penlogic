"""Learn synonym and antonym pairs from the training split (never the check split).

For every train case that asks for a synonym choice, run PenLogic with neighbour evidence alone.
If the case fails, replay it once per option, forcing that option, and keep the option that makes
the whole answer correct (credit assignment by counterfactual replay; this also works when the
answer is a number computed from the chosen word). The forced option is stored as a synonym of the
target and the original pick as an antonym. Output: learned_lexicon.json, read by flow.pick_synonym.
The antonym table from the model weights (relations.txt) stays on while learning, so only pairs it
cannot settle are stored.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import flow, learn_eval, mixed_train

log, force = [], {}
orig = flow.Flow.pick_synonym


def wrap(self, target, opts):
    t = str(target).lower()
    if t in force:
        return next((o for o in opts if o.lower() == force[t]), None) or orig(self, target, opts)
    try:
        c = orig(self, target, opts)
    except flow.Fail:
        log.append((t, list(opts), None))
        raise
    log.append((t, list(opts), c))
    return c


flow.Flow.pick_synonym = wrap
flow.LEX = {"syn": [], "ant": []}        # learn from the neighbour evidence alone
syn, ant = set(), set()
for c in mixed_train.CASES:
    if learn_eval.split_of(c) != "train" or "synonym" not in c[0]:
        continue
    log.clear()
    if learn_eval.run_case(c)[0] == "pass":
        continue
    for t, opts, got in list(log):
        good = []
        for o in opts:
            force[t] = o.lower()
            if learn_eval.run_case(c)[0] == "pass":
                good.append(o.lower())
            del force[t]
        if len(good) == 1:
            syn.add(tuple(sorted((t, good[0]))))
            if got and got.lower() != good[0]:
                ant.add(tuple(sorted((t, got.lower()))))
(HERE / "learned_lexicon.json").write_text(json.dumps({"syn": sorted(syn), "ant": sorted(ant)}, separators=(",", ":")))
print(len(syn), "synonym pairs,", len(ant), "antonym pairs")
