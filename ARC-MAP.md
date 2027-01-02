# ARC solver map

This is the working map of the code-only ARC solver in `arcsolve/`. It describes how the parts fit
together and which capabilities are missing, grouped by the kind of task they would unlock.
Update it whenever a mechanism is added or a failure group is understood better.

No neural network runs at any point. The solver sees only the demonstration pairs and the test inputs.

## Pipeline

```
task ──► families.run_all ──► candidate programs, each verified on every demonstration pair;
                              each family is cut off by a CPU timer after 30% of the family budget
     ──► search.search    ──► compositions of whole-grid transforms (depth ≤ 3) + final colour map;
                              depth-2 states with the target shape are kept as "pieces"
     ──► pieces.compose   ──► (no exact search result yet) greedy layering of up to 3 pieces over a base
     ──► legacy            ──► older exact programs from grids.py / compose_grid.py
     ──► (no good candidate) palette-normalised second pass: per-pair colours renamed by frequency,
                             the same families and search run again, predictions renamed back
     ──► (still none)      transposed third pass: the whole task flipped about the main diagonal
     ──► fallback          the simplest search program that fits all demonstrations but one
     ──► rank: priority + leave-one-demo-out penalties + plausibility penalty − agreement bonus;
         keep the first two distinct predictions per test input
```

Every candidate must reproduce all demonstration outputs exactly. The only candidates that go beyond
what the demonstrations verify are "lenient" cell rules (unseen cases keep the input colour), cell
tables that back off to a smaller key for unseen cases, and count lookups; they rank last.
When several different families produce the same prediction, it moves up (agreement bonus).

## A more honest proxy (added for freeze-2)

The freeze-1 holdout said 46.7% (ARC-AGI-1) and 6.4% (ARC-AGI-2-only); the public evaluation sets gave
25.6% and 0.83%. To find out what makes evaluation tasks harder, every training task got simple features
(`proxy/features.py`: grid areas, number of demonstrations, colours, objects, share of changed cells,
number of distinct colour changes) and the freeze-1 results were split by them.

- Grid size predicts failure clearly. ARC-AGI-1 tasks with test grids under 50 cells: 88% solved;
  200–400 cells: 47%; 400+: 52%. ARC-AGI-2-only tasks are larger (mean test area 280 vs 173 cells).
- Number of objects, number of colours, number of demonstrations and number of distinct colour changes
  ("rules per task") do not predict failure within ARC-AGI-1 training.
- Size alone explains little of the gap: reweighting the ARC-AGI-1 holdout to the ARC-AGI-2-only size mix
  moves 46.7% only to 42.4%. Most of the gap is new concepts, which a training split cannot show.
- A second signal is whether the rule is pinned down by the demonstrations. A run with `--loo` also
  solves each task once per demonstration, with that demonstration held out, and keeps the task's score
  only if every held-out demonstration output is predicted (pass@2). Tasks solved by a lucky fit fail this.

The proxy (`proxy/score.py RUN`) is the holdout score with both corrections: ARC-AGI-1 tasks reweighted to
the ARC-AGI-2-only size mix, and only leave-one-demo-out-consistent tasks counted. ARC-AGI-2-only tasks
use the leave-one-demo-out part only. For freeze-1 at 6 CPU-s (run `hloo0`): ARC-AGI-1 proxy 32.9%
(raw holdout 44.4%), ARC-AGI-2-only proxy 2.1% (raw 4.3%). The public evaluation scores at 20 CPU-s were
25.6% and 0.83%, so the proxy closes about two thirds of the gap. It is calibrated on one data point
per benchmark and should be read as a ranking tool, not a forecast.

The holdout itself is unchanged (sha256(id) % 5 == 0). It was scored with `--loo` only at milestones,
totals only.

## Self-training on generated tasks (round 2, after freeze-2 candidate d2)

```
gen/concepts.py ──► 37 generators in 14 concept families (geometry, tiling, objects, gravity, recolour,
                    counting, symmetry, completion, inside/outside, copying, lines, panels, chains of 2-4
                    rules), 4 levels (grid size, object count, distractors, noise)
gen/make.py     ──► deterministic tasks (generator, level, seed); sealed-input hash filter; concept split:
                    7 generators (whole "inside" family, period fill, connect pairs, holes, count tile,
                    object gravity) and every chain that uses one of them are held out
gen/selftrain.py──► the real solver on generated tasks (2 CPU-s each), every candidate and its correctness
gpu/gsearch.py  ──► brute-force batched search on the GPU over 39 ops that are exact mirrors of CPU
                    transforms (gpu/verify.py: 0 mismatches on 400 random grids per op), depth 3 = 59k
                    programs per task, run through gpu_run.sh beside Glimmer
gen/learn.py    ──► learned search order, macros (frequent sequences become single transforms:
                    library learning), family precision prior; only train-split and development rows
```

The leak filter works on real data: 12 inputs of 6 development tasks (27a28665, 6e02f1e3, 834ec97d,
8403a5d5, 99fa7670, feca6190) have the same hash as a sealed evaluation input (small grids shared by
both sets), and one generated task in 500 was dropped.

First probe (st0, 2 CPU-s, 550 tasks): 74% solved. Single-concept generators are mostly within reach
(100% on dihedral, crop, scale, tile, outline, rays, symmetrise); the failures were concept gaps
(template copy, majority colour, count-dependent tiling) and chains (chain3/chain4 about 23%).
Mechanisms added from reading them: recolour to the majority/minority colour, count-dependent size
(tile or scale by the number of colours, objects, or cells of the rarest colour).

Second probe (st1, 1500 harder tasks: levels 1-3, chains weighted 4x, noise): 70.7%. Chains: 45% (2 rules),
25% (3), 13% (4). Reading the failures gave four more general mechanisms:

- `repair` family: noisy or masked periodic and mirror-symmetric pictures are repaired by majority vote
  (lattice with skew; mirror axes anywhere, both diagonals); the output is the whole picture or the
  content under the mask. Unlike `fill`, it tolerates noise and needs no exact consistency.
- `post_transformed`: a same-size family first, then a transform (the output seen through one of the
  7 symmetries, or the output is a transform of a block of the input's size). `pre_transformed` only
  did the other order. Example: recolour by marker, then rotate.
- frames: bounding rectangle drawn around each object (one cell outside or on the box).
- A generator bug found the same way: masked mirror pictures whose mask covered both halves were
  unsolvable; the mask now stays on one side.

## Test-time fitting ("in-context learning" by fitting, `arcsolve/fit.py`)

Trevor's direction (31 December): much of what an LLM does in context behaves like fitting on internal
representations at inference time. The ARC version: build feature maps of each demonstration, fit a small
predictor on the task's own pairs, and trust it only if it also predicts each demonstration from the others.

```
per-cell features (59 cell-table features + distance to each colour, mirror colours, row/column counts,
                   colour partners: the colour most often below / right of / around this colour)
      │
      ├─► decision tree over "feature == value" tests, leaves = one action (constant colour or copy a colour
      │   feature); ID3-style, every action's cell set is a Python integer bitmask; pure leaves, depth ≤ 5
      ├─► back-off nearest neighbour: features ranked by purity, match on the top k, lower k until found
per-object features (the 17 object-table keys) ─► tree over object actions (keep, delete, recolour,
      recolour from surroundings, move, slide with stacking, view)
output-cell features for shape-changing tasks (tile, mirrored/rotated tile, scaled cell, fractal
      tile-index cell and whether it is the major/minor/background colour) ─► tree
      │
      └─► leave-one-demo-out: refit without demonstration j, predict j. Pass: priority about 21 (after the
          exact search and tables); fail: about 50 (a guess).
```

Calibration on the development split (each learner alone): cell tree that passes leave-one-demo-out
right on the test 31 of 37 times, failing it 19 of 41; object tree 7 of 9 versus 3 of 13. The check
separates good fits from lucky ones well, which is the point. Most right answers duplicate what other
families already find (they add agreement); new development solves are few (db3e9e38), as expected for
a split that was mined already. Held-out generator families and the holdout measure the rest.

## Search as dynamic programming, with a TD-learned value (round 2, Trevor's direction)

- Observational equivalence: a partial program is expanded only if its outputs on the train inputs are
  new (`TRAIN_EQUIV`); transform results are memoised per grid (`MEMO`), so the search is dynamic
  programming over grid states. A duplicate on the train inputs is still checked as a solution, because
  its test outputs may differ (that keeps second attempts).
- Value of a partial program (`gen/td_value.py`, `arcsolve/value.json`): coarse features of its train
  outputs against the targets (shapes match; share of cells already right, in 5 bands; needed colours
  present; last transform), with a back-off key without the transform. Search trees are recorded on
  train-split generated tasks and development tasks; TD(0) with reward 1 for "reproduces every train
  pair", gamma 0.9, only expanded nodes as targets. The frontier at each depth is sorted by value.

## Specification checks on the test answer (`arcsolve/spec.py`)

26 exactly checkable properties of an (input, output) pair (same shape, colours subset/equal/superset,
only adds / only removes, same histogram, symmetric output, same object count, output is a crop of the
input, ...). The properties every demonstration satisfies are the task's specification; each candidate
test answer is checked, and a violation costs priority in proportion to the property's reliability. On
the true test outputs of 895 development and generated tasks the false-alarm rate per property is 0-6%
(`gen/spec_check.py`), which sets the weights. This is verification used as a ranking signal; it cannot
make a wrong program right, only push it below a consistent one.

## Fitting combined with the program library (`fit_cells_prog`)

The outputs of the first transforms in the learned order (macros included) become per-cell colour
features, and the fitted tree chooses cell by cell between the input and those programs' outputs.

## ARC-AGI-2: what the failures share (round 5 study)

Read as a whole, a random sample of 14 of the 170 failing ARC-AGI-2-only development tasks (d8) needs
these abilities (several per task):

| Ability | Examples | Share of the sample |
|---|---|---:|
| Contextual rule selection: an indicator (a marker's colour, position or orientation, a key object) decides which rule applies, per task or per object | fc10701f, 470c91de, c9680e90, 760b3cac (AGI-1 analogue) | about half |
| Correspondence and fitting: pieces matched to slots, keys matched to targets, patterns carried across panels | 18447a8d, 963c33f8, 9841fdad | about a third |
| Counting-driven layout: counts of objects per colour/shape rendered as the output layout or ordering | afe3afe9, 33067df9, b1986d4b, f18ec8cc | about a third |
| Layering / occlusion order and other symbol semantics | 22425bda, f3e14006 | a few |

Built for the top two (general mechanisms, not per-task transforms):

- `switch.py`: contextual rule selection. Generic indicators computed from the input alone (each colour
  present, rarest colour, colour of the single-cell object, orientation, axis of the longest line, corner
  colour, object-count parity, and the lean of the smallest / largest object or of the rarest colour). For
  each indicator the demonstrations are split by its value, a program is searched per group, and each test
  input uses its group's program. Example: 760b3cac is solved by "lean of the rarest colour" choosing
  between two adjacent mirrored copies.
- Marker-keyed moves (`mmove_*`): objects move where their marker cell points, by one step, by their own
  extent or to the wall. Earlier: pointer lines and sweeps; relation colours (nearest, twin, enclosing,
  legend key) for the correspondence group.

## Building blocks

| Layer | File | What it provides |
|---|---|---|
| Grid primitives | `g.py` | tuples-of-tuples grids, views (8 symmetries), crops, background guess, connected components (4/8, single/multi colour), objects with crop/mask/solid views, separator lines and panels. Results are memoised per grid. |
| Whole-grid transforms | `transforms.py` | 247 unary grid functions: geometry, crops (content, colour bbox, objects by size/colour count, monochrome rectangle), scaling/tiling/mirroring, gravity, enclosed/rectangular fill, outlines, symmetrisation (grid axes and about a marker), rays, panel boolean ops and picks, colour keeps/removals, shears, rooms filled by markers. Placeholder colour 10 is resolved by the final colour map. |
| Search | `search.py` | breadth-first composition over transforms on all grids at once, deduplicated by the tuple of outputs; the last level only expands transforms whose first output already has the target shape and a consistent colour map. Order can be learned (`order.json`, from development solutions only). |
| Families | `families.py` | parametrised program families with their own fitting: object selection (segmentation × representation × view × selector rule), pattern completion (mirror axes anywhere, skewed translation lattices), view blocks, per-object in-place views, sliding/moving objects toward a colour, learned translations (constant, by own size or cell count), periodic/lattice/bounce extension and in-place extension, block reduction, counting layouts and count lookup, stamps around pixels, rays from objects (per colour and direction, learned stop rule and paint colour), templates copied onto markers or recolouring matching shapes, panel action tables, per-object action tables (keep/delete/recolour/flip by object features), fixed cell remapping, cell action tables, lenient cell rules. |
| Object action tables | `families.object_tables` | like cell tables, but the unit is an object (three segmentations) and actions are keep, delete, recolour, or an in-place view; keys come from colour, size, bbox, colour count, border contact, holes, symmetry, size rank, shape and uniqueness. |
| Panel action tables | `families.panel_tables` | separator-delimited panels; actions keep, fill, fill with own colour, or copy the unique / fullest / emptiest panel; keys from panel position, emptiness, fill rank, colour set. |
| Cell action tables | `families.cell_tables` | each cell gets 59 features (colour, neighbours, first colour hit by 8 rays, row/column sets and edge colours, object size/rank/border/holes/shape/position, enclosure, region size rank, parities, absolute and mirrored coordinates). The solver looks for the smallest feature subset (0–2 features, or colour + 2) whose key decides an action: a constant colour, or "copy colour feature j". Every test key must have been seen. |
| Scoring | `arc_eval.py` | ARC scoring (2 attempts, per-test-output credit), first-attempt score, fixed 20% hash holdout, golden gate against `arc-runs/baseline.json`, blind `score` command for sealed folders. Runs use code snapshots (`arc_unit.sh`). |

## Priorities (lower is tried first)

objsel 5–6, blocks 6, per-object views 7, pattern fill 8, slides/moves 9, search 10 + depth + colour-map cost,
templates and translations 9, reduce 11, extend 12, rays 12, stamps 13, counting 14, panel tables 15,
object tables 16, cell tables 17–20, local strict rules 20–35, fixed remap 30, count lookup 40,
legacy 60, lenient rules 70+, constant output 90. Palette-normalised and transposed candidates get +3.
Added for freeze-2: per-object whole-grid transforms 11, pieces 24 + 2 per piece + depth, object then
cell table 25+, all-but-one fallback 85+.

Penalties (freeze-2): search programs whose colour map fails leave-one-demo-out +1.5; cell tables that
fail it +3; object tables that fail it are kept as `objtable-weak` at 19 while the search for a
consistent key continues; pieces that fail it +8; a prediction that breaks a regularity all
demonstrations share (output shape rule, output equal to input, single-colour output, a colour seen
nowhere) +20. Agreement between different families still lowers the priority by 3 per extra family.

## Failure taxonomy (ARC-AGI-1 development split, from run base1)

All 202 failing ARC-AGI-1 development tasks were read and tagged by the capability a program would need
(several tags per task). Counts, largest first:

| Capability group | Tasks | Status / mechanism |
|---|---:|---|
| Line drawing: rays with stop rules, connecting same-colour pairs, L-paths, bounces, alternating colours | ~45 | rays family (per-colour direction from leading cells, stop at contact / border / only-if-hit), connect transform (rows/cols). Planned: diagonal connect, constant line colour, L connectors between two colours. |
| Object motion: fixed vector, by own size, until contact, toward a target | ~24 | slide until blocked, move-toward (whole colour and per object). Planned: learned translation per colour. |
| Templates: stamp at markers, copy a key shape onto markers, recolour shapes matching a key | ~40 | stamps per colour. Planned: template-to-marker placement and key-shape matching (with rotations). |
| Pattern extension and completion (periodic, skewed lattices, sequences) | ~33 | pattern fill (mirror axes, skewed lattices), tile and lattice extension. Gaps: sequence rules (max(r,c) mod n), mirror-period growth. |
| Object or frame selection and crop | ~16 | objsel (segmentations × representations × selectors), mono-rectangle crop. Gaps: frames from corner markers, scale-into-frame. |
| Region fill: enclosed, rectangular or square holes, rooms by marker, bbox of pairs, largest empty rectangle | ~19 | enclosed / rect / square fill, rooms. Gap: fill between pairs, rooms ranked by size (now in tables via region rank). |
| Output built from a count | ~16 | counting layouts (row, column, square, diagonal, fill order). Gaps: snake order, per-colour histograms. |
| Separator-grid panels: select, combine, map, copy, colour by position | ~15 | panel ops and picks, panel reductions, blocks. Planned: panel-level action tables. |
| Symmetry making about a detected centre | ~14 | grid-axis symmetrisation, symmetrisation about the least common colour. |
| Recolour by property or by position | ~25 | cell action tables now cover many (row/column parity counted from either side, edge colours, object rank, region rank). |
| Scale / tile / kron by count | ~18 | many transforms; up-by-colour-count, kron on most common colour, sampling. |

About a third of the failures were judged easy (one generic primitive), half medium (two or three
primitives composed), the rest hard (task-specific logic). Several easy ones were fixed by the
transforms added after base1 (flip handled by search once object selection stopped claiming the whole
grid, scale by colour count, block denoise, stamps). Raw per-task lines are kept outside the repo.

## Failure taxonomy (ARC-AGI-2-only training tasks, random sample of 60 failures from run r2)

ARC-AGI-2 failures are more compositional: 16 of 60 need three or more interacting rules, and only 6 of
60 were judged easy. The largest groups:

| Capability group | Tasks of 60 | Notes |
|---|---:|---|
| Per-object transforms driven by the object's own properties (move by own size, rotate, recolour by marker) | ~11 | generalise `translate` and per-object views to property-driven amounts |
| Panel or block reduction then combine (overlay, stack, sort, select) on noisy backgrounds | ~11 | needs robust block detection on textured backgrounds |
| Template find, match and stamp (with flips, partial fragments, mirror lines) | ~9 | `templates` covers only the simplest forms |
| Measurement rendered as a drawing (count, difference, extreme) | ~7 | counting covers only fixed layouts |
| Whole-grid index remaps (fixed permutations, shears, cyclic rolls, reading-order recolour) | ~7 | shears added; fixed permutations and rolls planned |
| Rays with per-colour stop/overwrite rules, simple routing | ~6 | rays family is a start |

Expectation: code-only search will stay in the low single digits on ARC-AGI-2 evaluation; the
published non-neural results (icecuber 1.6% semi-private, AlexNot 13.3% self-reported public) agree.

## Compositions (added after the taxonomy)

- `pre_transformed`: a whole-grid transform followed by a same-size family fitted on the transformed
  input (for example tile, then a cell table).
- `panel_lift`: separator-delimited panels become one cell each (main colour); search and cell tables
  run on that small grid, and changed cells are painted back into their panels.
- Staged search: the 45 most used transforms at depth 2, the top 20 at depth 3, all at depth 2, then
  the top 70 at depth 3, as budget allows. The order comes from development-split solutions only.

Added for freeze-2 (the aim was fewer, more general mechanisms; each one applies to any task):

- Pieces (`pieces.py`), after icecuber's greedy stacker (Wind 2020, "DSL solution to the ARC challenge",
  github.com/top-quarks/ARC-solution, section 3). Depth-2 search states that already have the target
  shape, alone or restricted to one colour, are layered over a base (all background, the input, or the
  nearest state). A piece may claim only cells it gets right on every demonstration; at most three
  pieces. Rare but clean: one development task, no wrong answers seen.
- Transposed pass: the whole task flipped about the main diagonal, solved, flipped back. Icecuber
  reports this augmentation as "significantly better score" (same source, section 6).
- All-but-one fallback: when nothing fits every demonstration, the simplest search program that fits
  all but one is offered last. Icecuber ranks by "solved the most training samples" first.
- Object table then cell table (`object_then_cells`): an object action table changes the objects, then a
  cell table fitted on the result changes the rest. This is the first composition of two rule tables
  with per-object conditions. No development task needed it yet.
- Per-object whole-grid transforms: any transform in the list, applied to each object's own crop and
  placed back (before: only the 8 views).
- Not a mechanism but general: family CPU caps (`SIGVTALRM`; a slow family on a large grid starved the
  search, e.g. 6b9890af spent almost its whole budget in lattice fill and the search ran 82 nodes), a
  lattice-fill rewrite that rejects candidate periods with two cheap generator checks (5x faster, same
  results on 300 random tests), and a last-level skip of transforms whose shape behaviour cannot reach
  the target shape (3x more depth-2 nodes on shape-changing tasks).

Other published program-search systems point the same way. FairlySymbolic (arXiv 2611.13831) grades
candidates on partially correct, object-aware outputs instead of exact match only; the all-but-one
fallback and the leave-one-demo-out checks are small steps in that direction.

## Progress log (development split, budget 6 CPU-seconds per task, pass@2)

| Run | ARC-AGI-1 dev (309) | ARC-AGI-2-only dev (186) | Main change |
|---|---:|---:|---|
| base1 | 108.0 (35.0%) | 3.0 | transform search, object selection, local rules, legacy programs |
| r2 | 126.0 (40.8%) | 5.0 | stamps, rays, moves, counting, reductions, palette-normalised pass |
| r3 | 157.5 (51.0%) | — | cell action tables, templates, panels, translations, symmetry about a centre |
| r4 | 172.0 (55.7%) | 12.0 | object tables, remap, compositions; count lookup over-fired (6 losses) |
| r5 | 201.0 (65.0%) | 13.0 | taxonomy-driven mechanisms, learned order, staged search, count lookup restricted |
| r6 | 213.0 (68.9%) | 13.0 | object stamps by reference, key masks, stencil kron, physical moves, agreement bonus |
| r7 (freeze-1) | 214.5 (69.4%) | 13.0 | more budget to the staged search, order relearned from r2–r6 |
| d1 | 213.5 (69.1%) | 14.0 | family CPU caps, pieces, leave-one-demo-out ranking (search maps, cell and object tables) |
| d2 | 217.5 (70.4%) | 14.0 | transposed pass, all-but-one fallback, object-then-cell tables, per-object transforms, faster lattice fill, plausibility penalty, shape-aware last-level skip |

Accepted trade-offs: r7 lost two tasks that r5 solved (239be575, 80af3007). Both are depth-3 search
results that depend on how the 6-second development budget is split between search stages. 80af3007
is found again at the 20-second scoring budget. 239be575 has several depth-3 programs that fit its
demonstrations and disagree on the test, so which one wins is luck of the order. r4 lost six tasks to the
count-lookup family, which was then restricted and ranked below the legacy programs; they came back in r5.
d2 lost one ARC-AGI-2 task (396d80d7) that r7 got only with a lenient-rule guess in the palette-normalised
pass; that pass now shares its time with the transposed pass. Accepted.

Round 2 (self-training, fitting, verification, DP/TD search):

| Run | ARC-AGI-1 dev (309) | ARC-AGI-2-only dev (186) | Main change |
|---|---:|---:|---|
| d3 | 218.0 | 14.0 | learned order, macros, family prior; repair, count-dependent size, frames, recolour to majority |
| d5 | 218.0 (+3 −2) | 14.5 | fitting (cell / object / nearest neighbour / shape-changing / with program outputs), post-transforms, slides, specification checks, DP search, TD value |
| d8 (freeze-4) | 228.5 | 15.5 | round 4: into holes, reflection across mirror segments, scale into frame, sequence extrapolation |
| d7 (freeze-3) | 226.0 | 15.5 | round 3: shoot to contact, pointer lines/sweeps, cut through, template completion, staircase, largest objects as columns, object relation colours |
| F2 (freeze-2) | 220.0 estimated (no losses against d2 on the 89 tasks with fitted candidates; the rest as d5) | 14.5 | fits failing leave-one-demo-out ranked below legacy programs |

Ranking headroom (d2 diagnostics, every distinct candidate recorded): on ARC-AGI-1 development the
correct answer is first in 206 tasks, second in 11, third or later in only 1, and absent in 38 tasks
that have candidates. Ranking can therefore move first-attempt scores but hardly pass@2; the failures
are "nothing right was generated" or "fits the demonstrations, wrong on the test". The new
leave-one-demo-out checks target the second kind.

## Using the local models' weights (Qwen4-35B-A3B, Muse Glimmer 1.5)

`weights/concepts.py` reads the input-embedding rows of about 55 concept words (rotate, mirror, fill,
largest, count, union, ...) straight from the GGUF files, memory-mapped on the CPU, with no inference.
Qwen4's neighbours are sensible (rotate → flip, move, scale, transpose; mirror → copy, flip, symmetry;
union → intersection); Glimmer's are noisier and dominated by a few hub words. We tried them as a search
order: after transform A, try the transforms whose concept word is closest to A's first. On the 23
development tasks solved at depth 2, this did not help: the median number of transform applications
before the first verified program went from 6,045 to 6,063 (Qwen4) and 6,091 (Glimmer), slower on 15–16
tasks and faster on 5–6 (`weights/order-*.log`). Which parent is expanded first dominates, and the
frequency order learned from solved development tasks already covers that. The solver does not use the
embeddings.

## Internal holdout (fixed 20%, scored at milestones only)

| Code | ARC-AGI-1 holdout (90) | ARC-AGI-2-only holdout (47) |
|---|---:|---:|
| base1 (start) | 29.5 (32.8%) | 0 |
| r5 milestone | 39.0 (43.3%) | 2.0 (4.3%) |

Development rose by 30 points over the same span and the holdout by 10.5, so roughly a third of the
development gain transferred. Many of the added mechanisms are narrow; the generic ones (cell and
object tables, staged search, templates, rays, moves) carry most of the transfer. Expect the public
evaluation sets, which are harder than training, to score lower than this holdout.
