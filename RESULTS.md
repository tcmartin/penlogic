# Measured results

Dev numbers use data I could look at; the blind stream (section 4) was written by a separate agent and scored once
at the freeze. Machine: 4 cores at load 35-45 from other agents the whole time, so every icl call got roughly a
tenth of a core and its 40-second anytime budget; timing-dependent results vary between runs (section 1 notes).

## 1. The icl stream (dev)

`data/dev_stream.jsonl`: 34 families in 6 stages (lists, strings, numbers, grids, words, mixed), 6 unlabelled
train episodes + 1 dev + 4 test per family (168 test tasks). 25 families come from the nonneural-icl blind rounds
2-3 (dev data now); 9 are mine: three 3-step sequence programs (dedupe/sort desc/drop first; sort/rotate/reverse;
every-other/reverse/drop first) each appearing on lists, letters, digits and grid rows. I wrote both those
families and the carriers that lift list programs to letters, digits and rows, so the dev transfer numbers are an
upper bound on what lifting does; the blind streams are the real test.

### Run dev2 (code of continual-freeze-1), full mode vs baseline

| | baseline | full |
|---|---:|---:|
| ACC (final row) | 55.8% right, 1.6% wrong | **65.8% right, 0.0% wrong** |
| BWT | 0 | **+3.1** (lists rose 56 -> 72 after the strings stage) |
| FWT | 0 | +6.7 (numbers +37.5 after stage 2) |
| wrong-rate BWT | 0 | -1.3 |

Final row per stage (right %): lists 53 -> 72, strings 86 -> 86, numbers 50 -> 88, grids 42 -> 54, words 50 -> 50,
mixed 54 -> 46. 21 tasks gained, all through lifted entries (a strings program lifted back to lists, list and
string programs lifted to digits, a list program lifted to grid rows); 2 lost (the checker refused a right
"square then last digit" answer in the mixed stage). No forgetting event (no task right when learned and not
right at the end). Six sleeps committed; at stage 6 the first candidate failed the gate (a grid replay answer
lost, a word answer lost), the weights update was rolled back and the library update passed. Library 21-43 active
entries; mean solve time 3.3-5.3 s, no trend with library size at this scale.

The category learner never updated in the icl stream: neither dev nor blind streams had few-shot label tasks
whose words are in astra's vocabulary with repeated labels. Weight-level consolidation in the icl stream is
therefore only the answer checker. Run dev1 (before the grid-validity, pruning and checker fixes) is kept in
runs/dev1/full-run1-prefix for the record: it showed the checker refusing right answers in the unseen grid domain.

## 2. Weights that learn without forgetting: word categories across WordNet domains (bench/weights_stream.py A)

Setting: astra's 5-way, 2-shot word categorisation on the frozen Glimmer tables (penlogic/glimmer-v1), the
kernel-ridge classifier, 15 queries per episode. Stream stages = WordNet domains; training episodes use only
their labelled support sets; test episodes use groups never trained on (150 episodes = 2,250 decisions per
cell; words recur across episodes, so decisions are not independent and differences under about 1 point are
noise). "frozen" = astra's kernel.json weights, no consolidation.

### A1: sibling groups (astra's grouping), 3 domains with enough groups

| After stage | artifact | person | act |
|---|---:|---:|---:|
| frozen (no consolidation) | 50.4 | 60.5 | 45.2 |
| 1 artifact | 52.8 | 61.8 | 45.4 |
| 2 person | 53.5 | 63.0 | 44.9 |
| 3 act | **54.0** | **63.3** | **46.0** |
| same 3 stages, refit on the latest domain only | 51.3 | 63.2 | 45.2 |

(mixture + adapter, "both"). ACC 54.5% vs frozen 52.0%; BWT +0.8 points (learning later domains *raised*
artifact from 52.8 to 54.0); FWT +0.5. Refitting on the latest domain only forgets (BWT -0.6; artifact falls
back to 51.3 once person data replaces it). Mixture alone: ACC 53.5; adapter alone: 53.4; both: 54.5.

**Sequential = joint, checked.** After the last stage, the accumulated statistics of the sequential learner and a
learner trained once on all stages' episodes (shuffled) differ by at most 2e-13 (mixture Gram, max entry 296),
5e-14 (within-class scatter) and 1.5e-13 (between-class scatter); the mixture weights by 1.6e-15; the adapter's
subspace by 1.8e-15; test accuracy is identical and 100% of 1,800 sampled predictions agree. So forgetting of
the data is impossible by construction: the weights after any stream are the weights of training on all of it.

Cross-domain transfer (weights learned from one domain only, evaluated on each):

| Learned from | artifact | person | act |
|---|---:|---:|---:|
| none (frozen) | 50.4 | 60.5 | 45.2 |
| artifact | 52.8 | 61.8 (+1.3) | 45.4 (+0.2) |
| person | 50.7 (+0.3) | 62.8 | 44.3 (-0.9) |
| act | 51.3 (+0.9) | 63.2 (+2.7) | 45.2 |

Transfer to other domains is mostly positive but small (the adapter is 32 directions shared by all domains);
person -> act is slightly negative.

### A2: cousin groups (one level up), 5 domains: the harder case, and here the learned mixture hurts

Groups are all words under one grandparent synset, so more domains qualify (artifact, person, communication,
act, cognition; 14-23 training groups each). Final row (after all 5 stages), accuracy %:

| System | artifact | person | communication | act | cognition | ACC | BWT | FWT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen (astra's weights) | 40.8 | 43.2 | 51.5 | 45.5 | 56.3 | 47.5 | 0 | 0 |
| mixture only | 42.4 | 44.0 | 48.7 | 41.5 | 54.9 | 46.3 | -0.1 | -1.8 |
| adapter only | 41.7 | 43.2 | 51.1 | 46.0 | 56.8 | **47.8** | -0.1 | +0.5 |
| mixture + adapter | 42.4 | 43.6 | 48.2 | 42.6 | 56.2 | 46.6 | -0.9 | -1.1 |
| refit on latest domain only | 41.3 | 45.6 | 48.7 | 43.3 | 55.9 | 47.0 | -0.9 | -1.5 |

Sequential = joint again (statistics equal to 3e-13, identical predictions). But exactness only means nothing
learned is lost; it does not make the learned solution good for every domain. The 5 mixture weights refit on
artifact episodes move weight between Glimmer's tables in a way that costs communication and act 3-4 points, and
that damage is present from the first stage on (forward transfer, not forgetting). The adapter alone is the only
variant that helps on average here (+0.3). This is why the icl stream commits weights through the replay gate,
and why the next run below gates the deployed weights on seen domains' dev episodes.

**A2, run 2: gating the deployed weights.** Statistics always accumulate (nothing is dropped); the *deployed*
function switches to mixture / adapter / both only if no seen domain's dev accuracy drops, on dev episodes from a
quarter of the training groups held out for this (first try used episodes from the training groups themselves:
92% dev vs 43% test, useless). Fewer training groups than run 1 and different test episodes, so compare within
the run. Final row, accuracy %:

| System | artifact | person | act | communication | cognition | ACC | BWT | FWT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen | 40.8 | 43.2 | 51.4 | 38.0 | 56.3 | 45.9 | 0 | 0 |
| mixture only | 41.2 | 44.6 | 51.2 | 36.6 | 55.9 | 45.9 | +0.6 | -1.1 |
| adapter only | 41.5 | 44.9 | 51.8 | 38.1 | 57.1 | 46.7 | +0.1 | +0.3 |
| mixture + adapter | 42.9 | 46.3 | 51.6 | 37.2 | 56.8 | **47.0** | +0.8 | -0.5 |
| refit on latest only | 41.4 | 44.1 | 51.1 | 37.6 | 55.4 | 45.9 | -0.5 | -0.4 |
| gated deployment | 42.9 | 44.6 | 50.7 | 35.7 | 53.9 | 45.5 | +0.2 | -1.4 |

The gate chose the adapter after stage 1 and mixture + adapter after stage 2, then refused every later update
because some seen domain's dev score dipped (40 dev episodes = 600 decisions per domain: dips of a point are
noise). So it froze an early solution and ended below the ungated learner. A strict "no domain may drop" rule on
a small dev set is too conservative; it needs a noise margin or much more dev data. In this run mixture +
adapter is the best variant (+1.0 ACC, positive BWT), unlike run 1, so which variant helps depends on the data
split: the effects here are about a point, near the noise.

## 3. The correlation bank and the 39-weight ridge scorer, streamed over SciQ topics (part B)

astra's SciQ features (features.npz, pooled.npz; questions split by astra's hash parts: parts 1+ train, part 0
test), streamed over 5 topic clusters (k-means on the question vectors). Scorer = ridge on the 38 features
(astra's fit(): per-question centring, regulariser 3% of the Gram diagonal) + the 512x512 bank's association
score (weight 0.5 / number of questions seen).

- Sequential vs joint: Gram matrices differ by 9e-13 (max entry 164,282), ridge weights by 5e-14, bank by 4e-7
  (float32 sums, max entry 1.43); the argmax answer is the same on 100% of the 2,082 test questions.
- Accuracy: final ACC 35.0% (chance 25%), BWT -1.0 point; refitting on the latest topic only: ACC 35.2%, BWT -0.7.
  Here topic order barely matters: 39 weights are too few to specialise, so the joint fit is not better than a
  single topic's fit, and "no forgetting of data" does not mean "each topic's best accuracy" (topic 1 went
  31.7 -> 30.0 as other topics were added). astra's own fit reaches 40.2% with cross-fitting; this simpler
  version (no cross-fitted bank feature) is lower.

## 4. Blind stream 1, scored once at continual-freeze-1 (written by a separate agent; I saw no task before scoring)

`nonneural-continual-blind/stream1` (sha256 4241e0d2...), 6 stages (lists, strings, numbers, grids, words,
mixed), 5 families per stage, 6 unlabelled train episodes + 1 labelled dev task + 4 test tasks per family;
120 test tasks, each evaluated after every stage. Runs: `runs-stream1/{baseline,full}` (final_summary.txt).

| | baseline (icl freeze-4, no consolidation) | continual-freeze-1 (full) |
|---|---:|---:|
| ACC (final row, mean over 6 stages) | 37.5% right, 0.8% wrong | **51.7% right, 0.8% wrong** |
| BWT (learned stages, end vs when learned) | 0 | **+5.0 points** (no stage dropped) |
| FWT (R[j-1][j] vs baseline) | 0 | **+12.0 points** (numbers +40, grids +20) |
| wrong-rate BWT | 0 | 0.0 |
| online right while observing | 39.4% | 49.4% |

Final row per stage (right %): lists 40 -> 60, strings 60 -> 60, numbers 40 -> 80, grids 45 -> 70, words 40 -> 40,
mixed 0 -> 0.

- **17 test tasks gained over the baseline, none lost, no new wrong answer.** 16 of the 17 come from a
  cross-domain lift: a string op ("swap first and last") lifted to lists and to digits (it solved the *earlier*
  lists stage after the strings stage: backward transfer +20 points on lists), a list op ("collapse runs")
  lifted to digits, a list op ("odd positions") lifted to grid columns. One came from the answer checker
  accepting a refused grid answer.
- **Forgetting: none on learned stages.** BWT is +5.0, the wrong rate never rose. The gate blocked one change:
  at stage 6 the new checker made a grid replay answer wrong; the weights update was rolled back and the
  library update committed.
- **But one ability was lost before it was needed.** After stages 1-2 the system answered the mixed stage's
  "odd-position digits" family (20% of stage 6) with the lists op lifted to digits; at the stage-3 sleep the
  pruning rule removed that entry (30 number tasks had not used it) and stage 6 fell to 0. This is forgetting
  by pruning, invisible to BWT because stage 6 had not been learned yet. Fixed in freeze-2 (no pruning of
  harmless entries; section 5).
- **The mixed stage (compositions of earlier steps) stayed at 0%.** Its families compose two or three steps seen
  earlier ("collapse then swap ends"). The library had both steps, but icl's search ran out of states/time before
  composing them: library ops were appended last to a 926-op table, and icl's DP expands in insertion order and
  stops at 4,000 states and at half its 40-second budget; at a tenth of a core per process the library ops were
  rarely composed. Checked afterwards on my own examples (not the blind tasks): the same library finds
  `lib:L12 . std:itertools.groupby:keys` in 17 s. Freeze-2 searches library ops first.
- **Weights did little here.** The stream had no label-style word tasks, so the category learner never updated;
  the checker had too few rows to act until stage 5. Library size stayed small (5-10 active entries; 24 logged).
- Cost: mean test solve 3.5 s after stage 1 rising to 4.7 s after stage 6 (baseline's uncached pass: 4.6 s; the
  machine's load varied, so only large differences mean anything). The six sleeps took 40 minutes in all (92 s to
  16 min each; most of it is the replay gate and the checker's leave-one-out solves).

## 5. Blind stream 2, scored once at continual-freeze-2 (new families, same writer, same format)

Freeze-2 = freeze-1 + no pruning of harmless entries + library ops searched first (MAP section 5).
`nonneural-continual-blind/stream2` (sha256 37a23e4c...), runs in `runs-stream2/{baseline,full}`.

| | baseline | continual-freeze-2 (full) |
|---|---:|---:|
| ACC | 25.0% right, 1.7% wrong | 25.0% right, 1.7% wrong |
| BWT | 0 | 0.0 |
| FWT | 0 | 0.0 |
| online right while observing | 23.3% | 23.3% |

**No gain and no loss: every cell of R equals the baseline.** Why:
- Stream 2 is much harder for the wake system (baseline 25% vs 37.5% on stream 1). Its recurring steps (move the
  largest to the front, swap halves, insert a separator between elements) were never solved the first time they
  appeared: 0 of 6 online in lists for each. Only 24 of 180 episodes were verified; the library got 3-6 entries
  (adjacent products, sum of divisors, alternating digit sum and their lifts). **Consolidation can only keep and
  spread what the wake search solved at least twice; it cannot create an ability from failures.**
- The one reuse the library could have served ("sum of adjacent digit products" = digits, adjacent products,
  sum) needed the lifted list op to *return a list* from a number; carriers map results back to the input's kind,
  so products above 9 could not be written back as digits. A typed carrier with a different output kind is missing.
- The gate did its job: it rejected the weights (checker) update at stages 2, 4, 5 and 6, each time because the
  new checker turned a replay answer wrong or refused a right one, and kept the library update.

## 6. Ablation on dev: library only (code of freeze-2), run dev3

| | baseline | library only (freeze-2) | full (freeze-2) | full (freeze-1, dev2) |
|---|---:|---:|---:|---:|
| ACC | 55.8% | 65.2% | 65.2% | 65.8% |
| BWT | 0 | **+6.2** | **+6.2** | +3.1 |
| FWT | 0 | +5.0 | +1.7 | +6.7 |
| final wrong | 1.6% | 0.0% | 0.0% | 0.0% |

- The library alone carries the gains. With the same code, full mode ends exactly where library-only ends: the
  gate rejected the checker's update at 4 of 6 sleeps (each made a numbers, grids or words replay answer worse),
  and while an earlier checker was deployed it refused right answers in the mixed stage (55 -> 38%, back to 55%
  at the end), which is what lowers FWT.
- Searching library ops first has a cost: at the stage-1 sleep the candidate lost 2 right list answers and gained
  a wrong one (library ops crowding base ops out of icl's capped state table); the gate rejected all four
  attempts and stage 1 committed nothing.
- That rollback exposed a bug: lifted entries whose behaviour had been seen once were cached as "known" and
  could never be proposed again, so the grid and digit lifts of stage 1's programs never came back (grids stayed
  at baseline, unlike dev2). Fixed after the freeze (continual-freeze-2b); stream 2's full run used freeze-2
  with the bug, though its library had nothing to lift after a rollback.

## 7. After the freezes: post-hoc runs (NOT blind: I had seen each stream's scores and diagnosed on it)

**Stream 1 with freeze-2b** (freeze-2 + the lift-cache fix), runs-stream1-posthoc/full-freeze2b: ACC 54.2%
(freeze-1: 51.7%, baseline 37.5%), BWT +4.0, FWT +16.0, wrong 0.8%. The no-pruning fix did what it was for: the
mixed stage's "odd-position digits" stays solved through stage 6 (mixed 0% -> 20%). Searching library ops first
did not fix "collapse then swap ends": there the library op is the *second* step, and icl's DP never applied it
to the state "runs collapsed" because the state table had filled before its loop reached that state (the same
solve finds nothing in 28 s). Freeze-3b adds a DP pass that applies library ops to every state outside the cap;
with it the same episode is solved (`lib:L15 . std:itertools.groupby:keys`, 38 s at this load). That check used a
stream-1 episode, so stream 1 is now dev data for that change.

**Dev stream with freeze-3** (freeze-2b + discovery during sleep: refused episodes re-solved with 3x the time,
3x the state table and a wider beam), run dev4: ACC **68.6%** (baseline 55.8%), BWT +6.2, FWT +7.5, final wrong
0.0% (baseline 1.6%); 28 tasks gained (25 through lifted entries, 3 through plain entries), 4 lost. The deeper
sleep search verified 0, 0, 1, 6, 0, 0 extra episodes per stage (6 on grids) at a cost of 2-20 minutes per sleep.
All 4 losses are the checker refusing right grid answers ("rotate then swap colours"): by stage 5 it had enough
grid rows to act there, and the grid replay sample did not contain that family, so the gate could not see it.
Across dev2, dev3, dev4 and both blind streams the checker's net effect is one task gained (blind stream 1, an
accepted grid answer) against 2-4 right answers refused in each dev run; the library does the real work. Recommendation: run mode "library" (or drop the checker) until the checker has far
more rows per domain.

**Stream 2 with freeze-3b** (freeze-3 + the library pass outside icl's state cap), runs-stream2-posthoc/
full-freeze3b: again identical to the baseline in every cell (25.0%, 1.7% wrong, BWT 0, FWT 0). The deeper sleep
search re-solved 108 refused episodes with 3x the time and state table and verified **none**. Stream 2's
recurring steps (move the largest element to the front, swap the two halves, insert a separator between
elements) are not expressible in a few steps of icl's 918-op vocabulary, so more search does not reach them and
nothing reaches the library. The sleeps cost 2-38 minutes each (grids and words stages most).

## 8. Summary of what holds and what doesn't

- **No forgetting, measured:** 0 forgetting events (a test right when its stage was learned and not right at the
  end) in every run: dev2, dev3 (library and full), dev4, blind streams 1 and 2, the post-hoc runs. BWT was never
  negative (+3.1 to +6.2 on dev, +5.0 and 0.0 blind). The weights are exactly sequential = joint (1e-13).
- **Forgetting that the metric hides:** freeze-1's pruning removed an ability before the stage that needed it
  (fixed), and an updated checker refused right answers in stages not yet learned (dev2, dev4). Both are
  invisible to BWT, which only looks at learned stages.
- **Transfer across domains is real but narrow:** almost every gain is a solved program lifted to another
  domain's view (letters, digits, grid rows/columns, number ops over elements), including backward transfer
  (a strings program fixing the earlier lists stage). It only helps when the wake search solved the step at
  least twice somewhere first: blind stream 1 +14.2 points ACC, blind stream 2 +0.0.
- **Wrong answers:** never increased in any run (the gate counts them double); dev wrong rate fell 1.6% -> 0.0%.
- **Weights on astra's Glimmer space:** +0.5 to +3.6 points on few-shot word categories when they help, -1 to
  -3 on some domains when the learned mixture doesn't fit them; a strict small-dev-set gate froze too early.

## 9. Round 2 (continual-freeze-4): synthesis of new primitives, kind-changing carriers, icl-freeze-5 base

Changes: icl re-pinned to icl-freeze-5 (icl's own `solve` runs with the version's solver swapped into its solver
cache, so every route and threshold of v1.5 applies); sleep-time synthesis over a sequence grammar
(continual/synth.py: permutations, selection, split/merge, insertion, fitted element maps, filters, folds; about
280 specs x 4 views; a spec becomes an entry only if it solves >= 2 refused episodes with leave-one-out, then the
replay gate); carriers that change kind (`int.digits>list`, `grid.rows>list`, `grid.cols>list`); the library pass
outside icl's state cap kept; in-context ridge fits pooled into permanent sufficient statistics
(continual/repweights.py); two-phase sleep/commit and a workspace worker; re-wake at the wake budget.

**Check on stream 2 (no longer blind; used to develop this), first stage only.** Synthesis on the 20 refused
lists episodes ran in seconds and found three primitives, each solving 5-6 episodes: move the largest element to
the front, swap the two halves (middle element kept), insert a fitted separator between elements. With their lifts
(letters, digits, rows, columns, row sequence) the gate passed (lists replay 2 -> 6 right, 0 wrong). Test accuracy
after that one sleep, against icl-freeze-5 alone:

| stage's tests (20 each) | baseline (icl-freeze-5) | after sleeping on lists only |
|---|---:|---:|
| lists | 4 | **16** |
| strings (not seen yet) | 1 | **9** |
| numbers (not seen yet) | 8 | **16** |
| wrong answers | 0 | 0 |

The strings and numbers gains are forward transfer across domains of primitives that did not exist before the
sleep. Blind stream 3 (written for this: recurring steps that need new primitives) is the real test (section 10).

## 10. Blind stream 3, scored once at continual-freeze-4 (library mode) against icl-freeze-5 alone

Stream 3 was written (same writer, same format) to have recurring steps that need new primitives rather than
compositions of existing ops. `nonneural-continual-blind/stream3` (sha256 5143b08a...), runs in
`runs-stream3/{baseline,library}`. Both runs use icl-freeze-5; each scored once.

| | baseline (icl-freeze-5) | continual-freeze-4 (library mode) |
|---|---:|---:|
| ACC (final row) | 12.5% right, 4.2% wrong | **44.2% right, 4.2% wrong** |
| BWT | 0 | 0.0 (no stage dropped) |
| FWT | 0 | **+34.0** (strings +60, numbers +40, grids +40, mixed +30) |
| online right while observing | 13.9% | 41.7% |
| forgetting events | - | 0 |
| tasks gained / lost vs baseline | - | 38 / 0, no new wrong answer |

Final row per stage (right %): lists 40 -> 60, strings 0 -> 60, numbers 20 -> 60, grids 0 -> 40, words 15 -> 15,
mixed 0 -> 30.

**What did it:** almost everything came from the first sleep, after the lists stage (the R matrix is constant from
row 1 on). Three steps learned on lists carried to every later domain: "outside-in order" (first, last, second,
second-to-last, ...) was *synthesised*: the icl search solved 0 of its 6 lists episodes, the grammar search found
it in the refused episodes; "reverse blocks of 3" and "running records" were solved by icl on lists and
consolidated. Lifted, they answered the letters, digits, grid-rows/columns versions of the same steps (strings
0 -> 60, numbers 20 -> 60, grids 0 -> 40) and half the mixed stage's compositions ("records then outside-in" 100%,
a grid composition 50%), before any of those domains had been seen.

**What did not:**
- Later sleeps synthesised nothing: "group by frequency", "rotate the vowels / odd digits among themselves",
  "count inversions", "sum of digit factorials" are outside the grammar (a stable sort by a computed key, a
  rotation of a selected subsequence, pair counting, a map followed by a fold over digits). The grammar covers
  what I anticipated; a step of a new *kind* is still out of reach.
- The pooled in-context ridge fits never produced a validated cluster (0 of 16-57 clusters passed
  leave-one-episode-out), consistent with the icl agent's finding that these linear fits rarely generalise.
- Words: no change (15%), and the wrong rate there (20%) is icl's own.
- Cost: sleeps took 4-24 minutes; test solves 11-13 s each at load ~30 (icl-freeze-5 is slower than freeze-4).

**Caveats:** the grammar was written after I saw stream 2 (move-to-front, swap halves, insert between) and
before stream 3 existed; outside-in orderings were in it from the start. One blind stream of 120 tests; each
family is 4 tests, so family-level numbers are coarse.

**Stream 2 again with continual-freeze-4 (post-hoc, not blind: stream 2 was used to design the grammar)**, runs
`runs/r2/s2-{baseline,library}-f4`: ACC 25.8% (icl-freeze-5 alone) -> **60.8%**, BWT 0, FWT +23; 43 tasks gained,
0 forgetting events. But 2 **new wrong answers** (wrong 1.7% -> 3.3%): "move the fullest row to the top" on grids
was answered by the lists primitive "move the largest element to the front" lifted to grid rows, which compares
rows lexicographically, not by how full they are. The gate could not stop it: the entry was committed after the
lists stage, and grids had no replay items yet. A lifted entry is only protected in domains already seen; in a new
domain it can coincide with a different rule. Candidate fix: hold lifted entries to a higher description-length
cost until a verified use in the target domain exists.

## 11. Round 3 (continual-freeze-5): the grammar grows itself, safe lifting, icl-freeze-6

- **Grammar growth** (continual/synth.py, tag continual-grammar-5, committed before blind stream 4 existed, no
  grammar change since): higher-order combinators (sortby, groupby, select-then-apply, blocks, pairwise count,
  map-then-fold, map, then) whose arguments are grammar specs, icl list/num ops, plain library entries and specs
  accepted by earlier sleeps; each sleep also proposes one-slot variants (anti-unification) and two-step
  compositions of every accepted spec. About 870 proposals per sleep on top of ~280 base specs; the search over
  ~100 refused episodes takes 1-10 s. An offline check on stream 3's refused episodes (stream 3 is dev data now)
  found all four of its misses: group by frequency = sortby([neg_count, first_index]); rotate vowels / odd digits =
  select_apply(pred, rotate); count inversions = pairs(gt); sum of digit factorials = mapfold(factorial, add).
  This is tuning to stream 3 in the combinators' choice (the coordinator named them), which is why stream 4 is
  the test.
- **Safe lifting** (continual/consolidate.py): ops that order or compare elements are not lifted onto grid rows
  taken as elements (the stream-2 error: lexicographic row order); a lifted entry with no verified use in its
  target domain pays 2 extra description bits.
- **icl-freeze-6 pin**: on 231 matched dev items (streams 2 and 3) its outcomes never got worse than freeze-5's,
  it solved 20 more on stream 2, and it is faster (14 vs 19 s per call). Re-pinned for continual-freeze-5.
- **Sleep profile** (now in every sleep report): in a smoke test, gate on the old version 57 s (first evaluation
  of new items), re-wake 47 s, synthesis 9 s, gate on the candidate 12 s. The ridge memory is now incremental (it
  had recomputed grid-cell features for the whole store every sleep).

**Safe lifting, measured on stream 2 (post-hoc; same icl pin as round 2, freeze-5, library mode), run
`runs/r3/s2-library-r3`:** ACC 61.7% (round 2: 60.8%; icl alone 25.8%), wrong 1.7% = icl alone (round 2: 3.3%),
BWT 0, FWT +24; 43 tasks gained, **0 lost, 0 new wrong answers** (round 2: 2 new wrong on "move the fullest row
to the top"). Grids 45% right, 0% wrong (round 2: 40% right, 10% wrong). The check that stream 3's gains survive
safe lifting was started and then stopped to give blind stream 4 the CPU; not measured.

## 12. Blind stream 4, scored once at continual-freeze-5 (library mode) against icl-freeze-6 alone

The grammar was frozen (tag continual-grammar-5, 01:04) before stream 4 existed (file written 01:31); its writer
never saw the grammar and was asked for step kinds unlike streams 2-3. Runs: `runs-stream4/{baseline,library}`.

| | baseline (icl-freeze-6) | continual-freeze-5 (library) |
|---|---:|---:|
| ACC (final row) | 14.2% right, 1.7% wrong | **21.7% right, 1.7% wrong** |
| BWT | 0 | 0.0 |
| FWT | 0 | +8.0 (strings +20, numbers +20) |
| online right while observing | 16.1% | 21.7% |
| tasks gained / lost | - | 9 / 0, no new wrong answer; 0 forgetting events |

Final row per stage: lists 20 -> 20, strings 0 -> 20, numbers 0 -> 20, grids 20 -> 25, words 30 -> 30, mixed 15 -> 15.

- **All 9 gains are lifts of a step icl solved on lists** ("rotate the minimum to the front") to letters and digits,
  plus one grid task. Same mechanism as streams 1-3, smaller because only one of stream 4's recurring steps was
  solvable at wake.
- **The self-extending grammar found none of stream 4's new kinds.** Proposals grew from 872 to 1,085 per sleep as
  two specs were accepted (both base-grammar specs with support 2: "move the largest to the back" on digits,
  "split at the minimum and swap" on grid rows, the latter giving the one grid gain), but "one bubble-sort pass",
  "partition around the first element", "reverse rising runs" and "pairs summing to ten" were not reachable from
  the combinators and arguments it had. So: on stream 3 (whose misses the combinators were chosen for) the grown
  grammar covers them; on a stream whose writer never saw it, it added nothing. Composition of accepted specs
  cannot grow what no combinator can express; a richer base (loops with state, predicates over neighbours) or a
  real program synthesiser during sleep is what's missing.
- **Safety held:** no new wrong answers, no forgetting, gate passed at every sleep (one retry at stage 3).
- **Sleep cost** (profiled): 4-14 minutes per sleep. Re-wake of refused episodes (30-465 s) and evaluating the
  candidate on the replay items (139-353 s) dominate; synthesis with the grown grammar takes 2-4 s; the old
  version's gate evaluation is 15-184 s (new items only, the rest cached). Cutting it further means fewer re-wake
  solves (skip episodes whose kind no new entry can touch) and cheaper replay (smaller per-domain samples once a
  domain is stable).
