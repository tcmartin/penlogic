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

Open:
- Cross-domain lifting works mechanically (dev: a lists program, lifted to digits and to grid rows, answered
  number and grid tasks the baseline refused), but on dev I wrote both the families and the carriers: the blind
  stream is the real test.
- Lifted single ops mostly duplicate what the target domain has; they are filtered by behaviour signature.
