# How other modules plug into the continual store

The pattern is the same for every module that has learned tables: log every episode (fast system), consolidate
between sessions (slow system), and commit a new version of the tables only if a replay of stored episodes from
every earlier domain, plus the module's dev tasks, does not get worse. Nothing here edits another module; each
owner decides whether to call it. Routing is Trevor's.

## The pieces you can reuse

| Piece | Where | What it gives |
|---|---|---|
| `continual.store.EpisodeStore(path)` | store.py | append-only, hash-chained JSONL; `add(examples, query, answer, domain=, source=, stage=, kind=)` accepts any object with `.answer/.refused/.confidence/.program/.loo`; `verify()` checks the chain |
| `continual.store.AppendOnlyLog(path)` | store.py | the same for any dict rows (use it for your own episode shape) |
| `ContinualSystem.gate_compare(old, new)` | api.py | per-domain "no right answer lost, no wrong answer gained" test on two lists of `{domain, ok, wrong, program}` |
| `continual.consolidate.held_back(row)` | consolidate.py | a fixed quarter of episodes kept out of learning, for the gate |
| `continual.weights.SuffRidge`, `Scatter` | weights.py | linear learners updated from sufficient statistics: learning in sequence equals learning on everything at once |
| `continual.weights.Checker` | weights.py | a small tree model of "is this answer right", retrained on all replay rows each sleep, with thresholds chosen by cross-validation (wrong answers cost 3x) |
| `ContinualSystem(workdir, mode)` | api.py | the whole loop for anything that is "examples -> answer" (icl tasks) |

## Per module

**Shared workspace (branch `workspace`)** — round 2: a drop-in worker, `continual/worker.py`, speaks the same
JSON-lines protocol as ws/worker_icl.py and adds `episode` (tool results / confirmed answers), `guard` (golden and
calibration items, each its own gate domain) and a two-phase `sleep`/`commit` so golden.py can run against a
candidate before it goes live. Full instructions in WORKSPACE-PATCH.md. The router and templates: `learned_templates` ("none has two supporting questions, so none is used") is
exactly the case an episode store fixes: log each development question the chart refuses as an episode
(`kind="chart"`, `examples` = the question's parse, `program` = the template that would answer it); templates
then accumulate support across sessions instead of being induced from one batch. Commit a template set through
`gate_compare` on a replay of earlier questions, as here.

**Parser phrase -> canonical-phrase mappings (branch `learn`, learned_cues.json)** — learn_cues.py already does
counterfactual search plus a replay check ("must add at least two passes and no wrong answers"). To make it
continual: keep every refused or wrong request as an episode in an `AppendOnlyLog` (`kind="parse"`, with the
request, the canonical rewrite tried, the pass/fail), keep learned_cues.json as a versioned, append-only set
(new mappings added; removal only when the gate passes), and run the replay over *all* stored requests from
every earlier round, per domain/family, not only the current round's evidence. The gate's per-domain rule is the
piece to copy.

**ARC solver library (branch `arc`, arcsolve/macros.json, prior.json, order.json, value.json)** — solved ARC
tasks are verified episodes (the program reproduces every training pair). Log them with `EpisodeStore`
(`domain="arc"`, `program` = the DSL program string). `continual.consolidate.mine()` works on any
" . "-separated program chains, so macros.json can be grown by the same mining + description-length gain +
gate, and prior.json / order.json are count-based priors (sufficient statistics: counts only grow). Gate on a
replay of held-back solved tasks plus the ARC dev split.

**icl library (nonneural-icl)** — already wired: `ContinualSystem` loads each library version through
`ComposeSolver.add_ops`-style op tables, `fitters`, and the two hooks added in b541d14 (`cost_overrides`,
`compose.BITS_OVERRIDES`). If the icl owner wants one global library instead of per-version solvers, use
`icl.api.register_ops(version.ops_and_fitters()[0])` and `icl.api.set_cost_overrides(version.costs,
version.bits)` with the committed version only.

**astra's Glimmer-space weights (penlogic/glimmer-v1)** — `continual.weights.CategoryLearner` keeps the kernel
mixture and a low-rank metric adapter as sufficient statistics; astra's chat "Learn labels" turns are episodes.
Adding each lesson's labelled examples (`update(word_rows, labels)`) makes the mixture and adapter improve across
chats without forgetting earlier ones; results in RESULTS.md (weights section). The bank (512x512) is a running
sum already; the 39-weight scorer becomes exact-continual by keeping its Gram matrix and Xᵀz (bench/weights_stream.py B).

## Notes on the icl dependency
- Pinned to nonneural-icl b541d14 (= icl-freeze-4 3f92f7a + the two hooks; no behaviour change unless the
  hooks are used). icl-cand-5b (9054cf6) later put every op call under a 0.25 s CPU limit (SIGPROF) because
  freeze-4's broad `except Exception` can swallow a caller's timeout. The stream scorer raises its 90 s timeout as
  a BaseException, so it was not swallowed here; 1-2 of 900 calls per run hit it. Lifted library ops are
  compositions of icl ops plus a view/back conversion, so they are as fast as the ops they wrap. Moving to a
  v1.x release with the CPU limit only needs `ICL_PATH` pointed at a new export.
- `continual.engine.LibFirstSolver` subclasses icl's ComposeSolver and overrides `states()` (one extra pass that
  applies library ops to every state outside the 4,000-state cap). If icl's DP changes, this override must follow.
- GPU: nonneural-gpu's `gpud.adapters.continual.install()` (gpu-freeze-2, 4aff9b3) replaces `weights.Scatter`
  with a batched GPU version (identical results to ~1e-13; part A 5,120 s -> 1,159 s per its owner). Enable it in
  the weight streams with `CONTINUAL_GPUD=1 python -m bench.weights_stream A2 OUT`. I did not re-run the streams
  with it. `gpud.adapters.icl.GpuStates` targets icl's `states()`; `LibFirstSolver` overrides `states()`, so the
  two don't combine yet: the GPU version would need the extra library pass (MAP section 5).

## icl round 7: exported ridge fits -> permanent weights
`continual/icl_export.py` reads one JSON line per fitted request: `{"route", "feature_ids", "lam", "XtX", "XtY",
"n", "loo", "domain", "id"}`. Fits with the same route and feature ids whose maps agree (the pooled map within 15%
of each member's) are pooled by adding XtX and XtY: exactly the ridge fit on all their rows together. Groups with
two or more members become clusters in continual.repweights' format and load as icl fitters like the clusters the
continual system builds from its own episodes. If the icl agent's export uses other field names, change `pool()`.
