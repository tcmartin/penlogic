"""Learn synonym and antonym pairs from the training split (never the check split).

For every synonym-choice question in the train split, run PenLogic, see which option the
neighbour evidence picked and which option the answer key wants. Where they differ, store the
wanted pair as a synonym and the picked one as an antonym; where neighbours had no evidence, store
the synonym. Output: learned_lexicon.json, read by flow.pick_synonym.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import flow, learn_eval, mixed_train

log = []
orig = flow.Flow.pick_synonym


def wrap(self, target, opts):
    try:
        c = orig(self, target, opts)
    except flow.Fail:
        log.append((str(target).lower(), list(opts), None))
        raise
    log.append((str(target).lower(), list(opts), c))
    return c


flow.Flow.pick_synonym = wrap
(HERE / "learned_lexicon.json").write_text('{"syn": [], "ant": []}')
syn, ant = set(), set()
for c in mixed_train.CASES:
    if learn_eval.split_of(c) != "train":
        continue
    log.clear()
    learn_eval.run_case(c)
    want = {x.lower() for a in c[2] for x in (a if isinstance(a, list) else [a])}
    for t, opts, got in log:
        right = [o.lower() for o in opts if o.lower() in want]
        if len(right) == 1 and (got or "").lower() != right[0]:
            syn.add(tuple(sorted((t, right[0]))))
            if got:
                ant.add(tuple(sorted((t, got.lower()))))
(HERE / "learned_lexicon.json").write_text(json.dumps({"syn": sorted(syn), "ant": sorted(ant)}, separators=(",", ":")))
print(len(syn), "synonym pairs,", len(ant), "antonym pairs")
