# Continual learning for the no-neural system: the whole design on one page

A living map (started Jan 1, 2027). Read it before changing a part; update it when a measurement
changes the picture. Trevor's goal: in-context learning that becomes continual and turns into
lasting weight improvements, without catastrophic forgetting and with transfer across domains.

## 1. The frame: two learning systems (complementary learning systems)

McClelland, McNaughton & O'Reilly (1995): a fast system (hippocampus) stores each episode at once,
without disturbing anything else; a slow system (neocortex) learns structure gradually, by replaying
stored episodes interleaved with old ones, because learning new things in one block overwrites old
knowledge in a shared network. Here both systems are code, and the slow system's "weights" are of two
kinds: a program library (symbolic weights) and numeric weights on top of the frozen Glimmer space.

```
  task (examples, query, domain)
          |
  WAKE    v                                          answered fast, nothing changes
  [ icl.solve + library version vN + weights vN ] -------------------------------> answer / refusal
          |
          |  every episode, solved or not (examples, query, program, confidence, LOO,
          v  verification, provenance: stream, stage, domain, library version)
  FAST    [ episode store: append-only, hash-chained JSONL ]     [ dev store: labelled tasks ]
          |
  SLEEP   v  (slow system, run between stages)
   1. re-wake: re-solve refused episodes with the current library (DreamCoder's wake, offline)
   2. mine:     op chains that recur in verified programs (verified = answered and every
                example reproduced under leave-one-out)
   3. abstract: anti-unify chains that differ in one slot (a hole over the ops seen there), lift
                constants in op names to parameters (rotate_1, rotate_2 -> rotate_k)
   4. lift:     typed generic forms: an entry learned on lists also becomes a string op (characters),
                a number op (digits), a grid op (each row, each column, the sequence of rows)
   5. priors:   op and fitter costs from use counts; transfer prior P(lift useful | from, to) from counts
   6. weights:  exact sufficient-statistic updates (kernel mixture, metric adapter, correlation bank,
                ridge scorer); periodic retrain of the nonlinear answer checker on the replay store
   7. select:   candidate entries ranked by description-length gain; library size capped
   8. GATE:     replay a held-back sample of stored episodes from every earlier domain (leave-one-out
                tasks with known answers) + each domain's dev tasks. No domain may lose a right answer
                or gain a wrong one. Fail -> roll back, retry with smaller subsets. Pass -> commit vN+1.
   9. prune:    entries that earned nothing on replay are deactivated (also gated); history is kept
          |
          v
  [ consolidated store: entries.jsonl (append-only), versions/vNNN.json = active entries + priors +
    weights; loaded into icl through ComposeSolver.add_ops, the fitter table and the cost hooks ]
```

## 2. What "weights" means here, and how each kind avoids forgetting

| Kind | What it is | How it is updated | Why it cannot forget |
|---|---|---|---|
| Library entries | named programs (op chains, anti-unified templates, lifted variants) | mined from verified episodes at sleep | append-only log; a version only adds or deactivates; every commit passes the replay gate |
| Cost priors | cost per op / fitter / library entry, transfer prior per domain pair | counts from verified programs (sufficient statistics) | counts only grow; gated like entries |
| Linear weights (kernel mixture 5, ridge scorer 39, correlation bank 512x512) | astra's learned weights on Glimmer features (penlogic/glimmer-v1) | recursive least squares on accumulated XᵀX, Xᵀy; bank = running sum of outer products | sequential update == joint training on everything so far (checked numerically): no forgetting by construction |
| Metric adapter | low-rank linear map on the frozen Glimmer space, shared by all domains | closed form from accumulated within-class and between-class scatter | sufficient statistics again; sequential == joint |
| Nonlinear answer checker | small tree ensemble: P(answer right | candidate features) | retrained from scratch on the whole replay store every sleep | replay of everything (CLS interleaving) + the same gate |

## 3. DreamCoder, mapped

Ellis et al. 2021 (DreamCoder): wake = search for programs with the current library; abstraction
sleep = refactor the found programs and add the abstractions that most compress them (library
description length + refactored programs' description length); dream sleep = train a recognition
model on replays and fantasies. Here: wake = icl.solve (DP over value tuples, depth 3) with library
ops; abstraction sleep = steps 2-4 and 7 (compression gain in bits, using the same bit counts icl's MDL
confidence uses); the "recognition model" is the cost prior plus the answer checker, trained on replays.
Simplification: icl programs are chains, so refactoring is over contiguous sub-chains and one-slot
anti-unification, not full lambda-calculus version spaces.

## 4. Measuring it (Lopez-Paz & Ranzato 2017)

R[i][j] = accuracy on stage j's test tasks after sleeping through stage i. ACC = mean_j R[T][j];
BWT = mean_{j<T} (R[T][j] - R[j][j]) (negative = forgetting); FWT = mean_{j>=2} (R[j-1][j] - b_j)
with b = no-consolidation baseline. Plus wrong-answer rates for each, online accuracy at first
encounter, time per solve, library size. Cross-domain transfer: an entry learned in domain A used in a
verified program of domain B; and ablation (library from A only, evaluated on B). Modes: baseline (no
consolidation), library, weights, full.

Streams: (1) dev stream from the nonneural-icl round-2/3 blind families (now dev data) plus my own
generated families, stages lists -> strings -> numbers -> grids -> words -> interleaved;
(2) WordNet category stream for the numeric weights (domains = top-level noun categories);
(3) blind stream written by a separate agent (nonneural-continual-blind/stream1), scored once at the freeze.

## 5. Status and open questions (kept current)

Built (Jan 1, morning): store, library versions, mining + anti-unification + constant lifting + carriers,
count priors, replay gate with rollback and culprit removal, re-wake of refused episodes, sufficient-statistic
category learner (mixture + adapter) with astra's frozen learner as the starting point, the answer checker,
the weight streams A (WordNet domains) and B (SciQ topics), the dev stream, the analysis script.

Things the first runs taught (fixed):
- The icl search is anytime on wall-clock time and the machine runs at load 35-45 on 4 cores, so the same task
  can come out differently twice. The first gate failed on such noise. Regressed items are now re-run twice for
  both versions and judged by majority.
- A list op lifted to grid rows produced negative cells; icl's grid beam assumes colours 0-9 and crashed, so
  every grid task was refused in under a second. Lifted grid ops now return only valid ARC grids.
- Pruning by age deleted cross-domain lifts before their domain ever arrived (a list op lifted to grids was
  "unused for two sleeps" during the strings and numbers stages). An entry is now judged only after 24 stored
  episodes of its target kind.

- The answer checker, trained on lists/strings/numbers, refused right grid answers (a domain it had never
  seen). It now acts only in domains with >= 20 training rows, and its threshold weighs wrong answers x2.
- Wrong answers count double in the gate (coordinator's note: icl's round 4 showed a bigger op pool raises
  coincidental fits), and any item that becomes wrong has its entries removed and the gate re-run.

continual-freeze-1 (blind stream 1): ACC 51.7% vs 37.5% baseline, BWT +5.0, FWT +12.0, wrong 0.8% in both.
16 of 17 gains were cross-domain lifts. Two structural failures, fixed in continual-freeze-2:
- Pruning unused entries is forgetting by another name: a lifted "odd positions on digits" was pruned during the
  numbers stage and the later mixed-stage task that needed it fell from 20% to 0. Freeze-2 removes entries only
  when they caused a new wrong answer or the size cap forces it (lowest gain first).
- Library ops were appended after icl's 918 ops; icl's DP expands in insertion order and stops at 4,000 states
  or half its time budget, so compositions of library steps were rarely reached under load (mixed stage 0%).
  Freeze-2 puts library ops first (the library is the high-prior part of the grammar).
The weights-level gate on small dev sets (A2 run 2) froze too early: strict per-domain no-drop needs a noise
margin when the dev set is small. The icl gate avoids this by rechecking regressed items, not by a margin.

continual-freeze-2 (blind stream 2): identical to baseline, 25.0% / 1.7% wrong, BWT 0, FWT 0. The wake search
verified only 24 of 180 episodes; the recurring steps were never solved the first time, so there was nothing to
consolidate. This is the main limit of the design: the slow system compresses and spreads solved programs; it
does not discover new ones. The next lever is discovery during sleep (below).

Tags: continual-freeze-1 (blind 1), continual-freeze-2 (blind 2), continual-freeze-2b (lift-cache fix),
continual-freeze-3 (deeper sleep search), continual-freeze-3b (library pass outside icl's state cap; current).
Post-hoc (not blind): freeze-2b on stream 1 reaches 54.2% (freeze-1 51.7%, baseline 37.5%); freeze-3b on stream 2
is still identical to baseline: the deeper sleep search verified 0 of 108 refused episodes. Recommended mode
today: "library" (the checker has not earned its place).

Round 2, continual-freeze-4 (icl-freeze-5 base, sleep-time synthesis, kind-changing carriers, library pass,
pooled ridge fits, workspace worker): blind stream 3, written to need new primitives, 12.5% -> 44.2% right,
wrong 4.2% unchanged, BWT 0, FWT +34, 38 tasks gained and none lost. One synthesised primitive (outside-in order)
plus two consolidated ones, all found on lists and lifted to letters, digits and grid rows/columns, account for
nearly all of it. Steps of kinds outside the grammar (stable sort by a computed key, rotating a selected
subsequence, counting pairs) were not found; pooled ridge fits validated 0 clusters.

Round 3, continual-freeze-5 (icl-freeze-6, self-extending grammar, safe lifting): safe lifting removed stream 2's
new wrong answers (post-hoc: 61.7%, wrong back to icl's 1.7%, 0 lost). Blind stream 4 (grammar frozen before it
existed): 14.2% -> 21.7%, wrong unchanged, 9 gained / 0 lost, all lifts of one step icl solved; the grown grammar
found none of the stream's new step kinds. Work stopped here (Jan 2) for the merge into one system.

Open (in order of expected value):
- Grammar growth by the same loop: the refused-episode store now tells exactly which steps are missing (stream 3:
  group by frequency, rotate a selected subsequence, count inversions). Sort-by-computed-key, subsequence
  rotation and pair counting are natural next grammar families; better, let sleep compose grammar pieces two deep
  with observational equivalence (the GPU batch path would pay off there).
- New primitives, not more search: stream 2's recurring steps (move the largest to the front, swap halves,
  insert between) aren't short programs over icl's ops. Sleep-time synthesis over a general sequence grammar
  (index arithmetic, split/concat, interleave), verified on the stored episodes, is the missing discovery step.
- Discovery during sleep from near misses (programs that fit most examples); freeze-3's deeper re-search alone
  found almost nothing (dev: 7 episodes over 6 sleeps; stream 2: 0 of 108).
- Carriers whose output kind differs from the input kind (a list op on a number's digits returning a list), so
  lifted steps compose with the target domain's own ops.
- The checker is a weak learner here (the gate rejected its update 4 of 6 times on stream 2); it needs far more
  rows than a stream gives, or features that transfer across domains.
- The icl search caps (4,000 states, anytime wall-clock budget at a tenth of a core) decide more than the library
  does; putting library ops first trades base compositions for library ones (dev3 stage 1). A batched/GPU
  evaluation of ops over states (icl owner's area) would remove the trade-off.
- Cross-domain lifting works mechanically (dev: a lists program, lifted to digits and to grid rows, answered
  number and grid tasks the baseline refused), but on dev I wrote both the families and the carriers: the blind
  stream is the real test.
- Lifted single ops mostly duplicate what the target domain has; they are filtered by behaviour signature.
