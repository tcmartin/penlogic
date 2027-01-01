# Code-only ARC solver: results

The solver in `arcsolve/` is plain Python (standard library only). No neural network runs at any
point. It sees the demonstration pairs and the test inputs, never the test outputs. How the parts fit
together, and the failure taxonomy that guided the work, are in [ARC-MAP.md](ARC-MAP.md).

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
| L3 | + test-time fitting (cell, object, nearest-neighbour), post-transforms, object slides, specification checks | 58.7% (sh3) | pending | pending |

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
