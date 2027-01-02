# Stream contract (fixed Jan 1, 2027; for the blind-stream scorer)

The continual system is driven as a stream. The scorer puts the repository root
(`/home/trevor/Projects/Research/nonneural-continual`) at the front of `sys.path` and does:

```python
from continual.api import ContinualSystem
S = ContinualSystem(workdir=FRESH_EMPTY_DIR, mode=MODE)   # MODE: "baseline", "library", "weights", "full"
for stage in stages:
    for ep in stage.train:   # answer NOT given to the system
        a = S.observe(ep.examples, ep.query, domain=ep.domain)          # answer now, store the episode
    for dv in stage.dev:     # a few labelled tasks per stage, used only to gate consolidation
        S.add_dev(dv.examples, dv.query, dv.answer, domain=dv.domain)
    S.sleep()                # consolidation (may take minutes)
    for every stage j (earlier, current and later):
        for t in tests[j]:
            a = S.solve(t.examples, t.query, domain=t.domain)           # nothing is stored
```

- `examples`: list of `(input, output)` pairs; values are plain ints, strings, lists of ints, or grids
  (lists of lists of ints 0-9), exactly as in the nonneural-icl blind rounds.
- `domain`: one of `"lists"`, `"strings"` (character-level string rules, no word knowledge),
  `"numbers"` (int -> int), `"grids"`, `"words"` (needs word knowledge: relations, categories).
- Every call returns an object with `.answer`, `.refused` (bool), `.confidence`, `.program`.
  Outcome: correct (not refused and answer equal after turning tuples into lists and integral floats
  into ints), wrong (not refused, different), refused (refused, None, timeout or exception).
- Each `observe`/`solve` call should get a 90-second alarm; `sleep()` gets no limit.
- Metrics (Lopez-Paz & Ranzato 2017): R[i][j] = accuracy on stage j's tests after sleeping through
  stage i. ACC = mean_j R[T][j]; BWT = mean_{j<T} (R[T][j] - R[j][j]); FWT = mean_{j>1} (R[j-1][j] - b[j])
  with b = the baseline mode's accuracy. Report wrong rates alongside.
