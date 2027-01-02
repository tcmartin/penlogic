# Code-only ARC solver: results

The solver in `arcsolve/` is plain Python (standard library only). No neural network runs at any
point. It sees the demonstration pairs and the test inputs, never the test outputs. How the parts fit
together, and the failure taxonomy that guided the work, are in [ARC-MAP.md](ARC-MAP.md).

## Round 5 (no freeze: no candidate beat freeze-4 on both the proxy and blind set 3)

Blind set 3: 31 generators in 11 families (20 combine 2-3 concepts), written by a separate agent, 372 tasks.
All at 6 CPU-s (holdout) and 2 CPU-s (blind), pass@2.

| Candidate | What changed | Blind set 3 | ARC-AGI-1 holdout raw / proxy | ARC-AGI-2-only holdout raw / proxy |
|---|---|---:|---:|---:|
| freeze-4 | baseline | 107 (28.8%) | 48 / 36.8% | 3 / 2.1% |
| F5 | switch (contextual rule selection), marker moves, mirrored copies, lean indicators, conditional priors (1,339 verified traces) | 107 | 47 / 36.6% | 3 / 2.1% |
| F5 without conditional priors | ablation | 104 | 48 / 36.1% | 4 / 2.1% |
| F5 + ICL programs (icl-freeze-4) | library program search with our transforms | 107 | 48 / 36.6% | 4 / 2.1% |
| F5 + ICL programs (icl-freeze-5) | same on API v1.5 | 108 | 48 / 36.6% | 3 / 2.1% |
| F5 with switch off | ablation | 109 | 48 / 36.6% | 3 / 2.1% |
| F6 | switch off, priors from 3,105 verified traces (+ RE-ARC, BARC, 10,698 GPU-searched tasks) | 108 | 48 / 36.1% | 3 / 2.1% |

Reading: the round-5 mechanisms solve the development tasks they target (e.g. 760b3cac through the switch)
but do not move the held-out measures; the extra ARC-AGI-2 holdout solves from the ICL route and the
ablation fail leave-one-demo-out. More training data for the search-order priors (RE-ARC, BARC, GPU traces)
did not help either. Freeze-4 remains the best version.

## Sealed scores so far (each scored once by the main session, totals only)

| Tag | ARC-AGI-1 evaluation, pass@2 (first) | ARC-AGI-2 evaluation | ARC-AGI-1 proxy at freeze |
|---|---:|---:|---:|
| arc-freeze-1 | 102.5/400 = 25.6% | 1/120 = 0.83% | 32.9% |
| arc-freeze-2 | 117/400 = 29.25% (27.88%) | 2/120 = 1.67% | 34.2% |
| arc-freeze-3 | 119/400 = 29.75% (28.12%) | 2/120 = 1.67% (same predictions as freeze-2) | 34.9% |
| arc-freeze-4 | 121/400 = 30.25% (28.62%) | 2/120 = 1.67% (same predictions as freezes 2 and 3) | 36.8% |

The proxy over-predicts ARC-AGI-1 by 5-6.5 points (4.95, 5.15, 6.55). It ranks the freezes correctly, but
the sealed gains are smaller than the proxy gains (proxy +0.7 -> sealed +0.5; proxy +1.9 -> sealed +0.5):
about a third to two thirds of each proxy gain is real. No change since freeze-2 has altered a single
ARC-AGI-2 evaluation answer.

## Scores at freeze-4 (tag `arc-freeze-4`, commit b4a6300)

Sealed result of freeze-2 (scored once by the main session): ARC-AGI-1 evaluation 117/400 = 29.25% pass@2
(first attempt 27.88%), against 25.6% for freeze-1; the proxy (34.2%) over-predicted by 5 points.

Round 4 added: objects moved into matching holes, reflection across the nearest mirror segment, a template
scaled into a corner-marked frame, sequence extrapolation into a bigger output (motif vector, nested
corners). A fresh blind set (29 generators, 11 families, written by another agent that never read the
solver, 348 tasks) was scored once per candidate.

| 6 CPU-s per task unless noted | freeze-3 | freeze-4 |
|---|---:|---:|
| ARC-AGI-1 development (309), pass@2 | 226.0 | 228.5 (gate +3 −0) |
| ARC-AGI-2-only development (186) | 15.5 | 15.5 |
| ARC-AGI-1 holdout (90), pass@2 / first | 47 / 43.5 | 48 / 44.5 |
| ARC-AGI-2-only holdout (47) | 3 / 2 | 3 / 2 |
| ARC-AGI-1 proxy | 34.9% | 36.8% |
| ARC-AGI-2-only proxy | 2.1% | 2.1% |
| Blind set 2 (348 tasks, 2 CPU-s) | 35.9% | 37.1% |

Blind set 2 family rates, freeze-3 -> freeze-4: reflect 50 -> 68%; unchanged: odd panel 97%, count layout 80%,
gap completion 46%, multi-step 38%, interleaved 24%, distance 19%, frame fit 14%, key parameter 13%,
sequence extension 0%, align/orient 0%. The fitter's learned split preference (statistics from 1,230
generated same-shape tasks) raised holdout first attempts (49.4 -> 51.7%) but lowered the proxy
(36.8 -> 36.1%) and left the blind set unchanged, so it stays off.

## Scores at freeze-3 (tag `arc-freeze-3`)

Round 3 added general operation families found by reading development tasks where nothing right was
generated (shoot to contact, pointer lines and sweeps, cut through bands, partial-template completion,
staircase from a bar, largest objects as columns) and object relation colours for rules read from the grid
(nearest object, same-shape twin, enclosing object, legend key). New held-out material: 28 generators in
12 families written blind by a separate agent that never read the solver (`gen/blind/`, 336 tasks),
scored once per candidate, totals and family rates only.

| 6 CPU-s per task unless noted | freeze-2 | freeze-3 |
|---|---:|---:|
| ARC-AGI-1 development (309), pass@2 | about 220 | 226.0 |
| ARC-AGI-2-only development (186) | 14.5 | 15.5 |
| ARC-AGI-1 holdout (90), pass@2 / first | 45 / 41.5 | 47 / 43.5 |
| ARC-AGI-2-only holdout (47) | 3 / 2 | 3 / 2 |
| ARC-AGI-1 proxy | 34.2% | 34.9% |
| ARC-AGI-2-only proxy | 2.1% | 2.1% |
| Blind generators (336 tasks, 2 CPU-s) | 54.2% | 58.9% |

Blind family rates, freeze-2 -> freeze-3: bridge lines 35 -> 49%, correspondence 34 -> 60%, census 67 -> 71%,
conjunction 92 -> 96%, the rest unchanged (progression 8%, key rules 25%, overlay 41%, path 52%).
The ICL library candidate (nonneural-icl, icl-freeze-1) gained one blind task and nothing on the holdout,
so it stays off. ARC-AGI-2 has still not moved on the holdout proxy.

## Scores at freeze-2 (tag `arc-freeze-2`)

Same scoring rules as below. The holdout was scored at milestones only, totals only. "Proxy" is the
holdout score with ARC-AGI-1 tasks reweighted to the larger ARC-AGI-2 grid sizes and only
leave-one-demo-out-consistent tasks counted (`proxy/score.py`, see ARC-MAP.md); for freeze-1 it said
32.9% / 2.1% where the public evaluation gave 25.6% / 0.83%.

| Split (6 CPU-s per task) | freeze-1 | d2 (round 1) | freeze-2 |
|---|---:|---:|---:|
| ARC-AGI-1 development (309), pass@2 | 214.5 | 217.5 | 220.0 (estimated: 218.0 measured for d5, plus the two d5 losses recovered on the 89-task re-run) |
| ARC-AGI-2-only development (186) | 13.0 | 14.0 | 14.5 |
| ARC-AGI-1 holdout (90), pass@2 / first | 40 / 39 (44.4%) | 42 / 41 | 45 / 41.5 (50.0%) |
| ARC-AGI-2-only holdout (47) | 2 / 2 | 2 / 2 | 3 / 2 (6.4%) |
| ARC-AGI-1 proxy, pass@2 | 32.9% | 33.4% | 34.2% |
| ARC-AGI-2-only proxy | 2.1% | 2.1% | 2.1% |
| Held-out generated concepts (300 tasks, 2 CPU-s) | — | 54.0% (st1 snapshot) | 59.7% |

Honest reading: the holdout rose by 5 ARC-AGI-1 tasks and 1 ARC-AGI-2 task over freeze-1, but the proxy
rose by only 1.3 points, because most new holdout solves are not leave-one-demo-out consistent. If the
freeze-1 ratio holds (eval / proxy = 0.78 on ARC-AGI-1), expect roughly 26-27% on the ARC-AGI-1 public
evaluation and about 1% on ARC-AGI-2. That is a guess from one calibration point.

## Scores at the freeze (tag `arc-freeze-1`)

Pass@2 is the ARC Prize score (two attempts per test input). "First attempt" uses only the first.
Development numbers are what the work was tuned on; the holdout was never used to choose changes.

| Split | Budget per task | ARC-AGI-1 pass@2 | first attempt | ARC-AGI-2-only pass@2 | first attempt |
|---|---|---:|---:|---:|---:|
| Development (309 / 186 tasks) | 6 CPU-s | 214.5 (69.4%) | 201.7 (65.3%) | 13 (7.0%) | 12 (6.5%) |
| Development | 20 CPU-s | 216.5 (70.1%) | 202.7 (65.6%) | 14 (7.5%) | 13 (7.0%) |
| Holdout (90 / 47 tasks) | 6 CPU-s | 40 (44.4%) | 39 (43.3%) | 2 (4.3%) | 2 (4.3%) |
| Holdout | 20 CPU-s | 42 (46.7%) | 40 (44.4%) | 3 (6.4%) | 3 (6.4%) |
| Holdout, starting solver (base1) | 6 CPU-s | 29.5 (32.8%) | — | 0 (0%) | — |

The old frozen solver (fd2c5bf) solved 87/400 ARC-AGI-1 training tasks and scored 34/400 (8.5%) and
0/120 on the public evaluation sets.

**What the holdout says.** Development rose from 35% to 69% while the ARC-AGI-1 holdout rose from 33%
to 44–47%. About a third of the development gain transfers; the rest is mechanisms that fit particular
development tasks. The public evaluation sets are harder than the training sets, so expect lower
scores there than on this holdout. A plausible range for ARC-AGI-1 public evaluation is the high teens
to the mid twenties; for ARC-AGI-2 public evaluation, 0–4%. These are guesses, not measurements.


## Round 2 (after freeze-2 candidate d2): self-training, fitting, verification, search as DP

Measured so far (development at 6 CPU-s, held-out generator families at 2 CPU-s, pass@2):

| Code | What it adds | Held-out concepts (300 generated tasks) | ARC-AGI-1 dev | ARC-AGI-2-only dev |
|---|---|---:|---:|---:|
| st1 snapshot | generators exist, nothing learned yet | 54.0% (sh1) | — | — |
| L1b | + recolour-to-majority, count-dependent size, repair, frames (no learning) | 58.0% (sh2b) | — | — |
| L1 | + learned search order, 12 macros, family prior | 58.3% (sh2) | 218.0 (d3; d2 was 217.5) | 14.0 (same) |
| L3 | + test-time fitting (cell, object, nearest-neighbour), post-transforms, object slides, specification checks | 58.7% (sh3) | — | — |
| L4 | + DP search (observational equivalence on train inputs), TD-learned value ordering, fitting over program outputs | 59.7% (sh4) | 218.0 (d5, +3 −2) | 14.5 |
| F2 = freeze-2 | + fits that fail leave-one-demo-out rank below legacy programs | same as L4 | 220.0 est. | 14.5 |

What this says so far: the gains on held-out concepts come from new general mechanisms (mostly
count-dependent tiling, which transfers from a related training concept). Learning the order, macros and
family prior from self-training adds almost nothing there (+0.3 points) and one development task.
Leave-one-demo-out works as a confidence check for fitted predictors: on development tasks, fitted
trees that pass it were right on the test 31 of 37 times (cell), 7 of 9 (object), 15 of 15
(shape-changing), and nearest neighbour 13 of 14; trees that fail it were right about half the time.

## Scoring rules

- Two attempts per test input, as in ARC Prize. A task with several test inputs scores the fraction
  answered exactly. "First attempt" counts only the first prediction.
- Development data: ARC-AGI-1 training (399 tasks) and ARC-AGI-2 training without the 376 tasks that
  are really ARC-AGI-1 evaluation tasks (624 tasks). 391 of those 624 share IDs with ARC-AGI-1
  training, so ARC-AGI-2 scores below use only the 233 ARC-AGI-2-only tasks unless stated.
- Internal holdout: tasks whose `sha256(id) % 5 == 0` (a fixed 20%), the same rule for both sets.
  The holdout was scored only at milestones and never used to choose changes.
- The search order was learned from solved development tasks only (`learn_order.py`).

## Reproduce

```sh
cd penlogic/public            # branch arc, commit/tag below
python3 -S arc_eval.py run NAME --sets arc1,arc2new --split dev --workers 3 --budget 6
python3 -S arc_eval.py run NAME --sets arc1,arc2new --split holdout --workers 3 --budget 6
```

Blind scoring of a sealed folder writes predictions before reading any answer, refuses to overwrite
an existing prediction file and prints its sha256:

```sh
python3 -S arc_eval.py score FOLDER N_TASKS OUT.jsonl --workers 3 --budget 20
```

## Published results to compare against (checked 31 December 2026)

Non-neural program search:

| System | ARC-AGI-1 | ARC-AGI-2 | Source |
|---|---|---|---|
| icecuber (2020 Kaggle winner, C++ DSL search) | 39.0% public eval pass@2 (secondary source; a 2024 rerun gives 34.4% first attempt + 4.8% second); 20.6% top-3 on the 2020 hidden test; 17.0% semi-private | 1.6% semi-private | arXiv 2611.13831 Fig. 3; ironbar.github.io/arc24 iteration 06; arXiv 2412.04604; arcprize.org/leaderboard; arXiv 2505.11831 Table 1 |
| FairlySymbolic (C++ evolutionary search, 2026) | 27.5% public eval (110/400, pass@2, 3,840 s/task) | 2.5% public eval, 2.5% semi-private | arXiv 2611.13831 |
| AlexNot (symbolic, about 30 CPU-s/task, 2026) | 17.6% public eval | 13.3% public eval (self-reported; authors estimate about 6.9% semi-private and say they had played all public tasks) | ncase.me/alexnot-paper/AlexNot2026.pdf |
| Best single DSL search at ARC Prize 2024 (Agnis Liukis) | 40% on the 2024 private set | — | arXiv 2412.04604 |

Best overall (any method): ARC-AGI-1 semi-private 98.5% (several frontier models, late 2026); ARC-AGI-2
semi-private 95.8% (GPT-6.3 Astra Max), Kaggle 2026 private winner 91.25% (arcprize.org/leaderboard,
arcprize.org/competitions/2026). Those systems use large neural models.

## What helped

Counts are solved tasks, by the family of the first-ranked program (development at 6 CPU-s, holdout at 20).

- **Composition search over whole-grid transforms** (about 240 transforms, depth up to 3, outputs
  deduplicated, a final colour map, staged by a frequency order learned from solved development tasks).
  It is the largest contributor: 107 development tasks and 21 of the 45 solved holdout tasks.
- **Cell action tables.** Each cell gets 59 features. The solver finds the smallest feature subset
  whose key decides either a constant colour or "copy this colour feature" (identity, a neighbour, the
  first colour hit by a ray, the row's edge colour). This replaced most hand-written local rules and
  transfers well: 16 development tasks and 7 holdout tasks.
- **Object selection, object action tables, templates, rays with learned stop rules, moves toward a
  colour, panel tables and panel lift, view blocks, pattern completion on skewed lattices.** Each adds a
  few tasks, and together they make up most of the rest.
- **Organising work by a failure taxonomy** (ARC-MAP.md). Reading all 202 failing ARC-AGI-1 development
  tasks and grouping them by missing capability produced mechanisms that cover groups. Single-task
  patches mostly did not transfer.
- **Memoising transform results within a task**, and giving more of the budget to the staged search.

## What did not help, or hurt

- **Concept order from model weights.** Ordering search children by the similarity of Qwen4 or Glimmer
  input embeddings for concept words did not reduce search effort (ARC-MAP.md, `weights/`).
- **Count lookup** (answer = the demonstration output with the same count) fired on unrelated tasks and
  cost 6 development tasks in r4. It is now limited to small answer sets and ranked low.
- **Lenient cell rules and the old cell decision tree.** Their guesses are rarely right (2 of 118
  wrong-but-answered development tasks were from lenient rules). The tree was also slow and was removed
  from the legacy path.
- **Table back-off** for unseen keys produced no new correct answers in spot checks; it ranks low.
- **Budget sensitivity.** At 6 CPU-seconds some depth-3 programs are found or missed depending on how the
  budget is split. The 20-second scoring budget adds 2 ARC-AGI-1 and 1 ARC-AGI-2 holdout tasks.
- **Overfitting.** Roughly two thirds of the development gain did not reach the holdout.
- **ARC-AGI-2.** Crop and selection tasks in ARC-AGI-2 (0 of 35 development tasks) and most same-size
  tasks need three or more interacting rules. The current families rarely compose that deeply.

No neural network was run. The GPU was not used: the search is pure Python and would not benefit.
