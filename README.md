# PenLogic-Code

PenLogic-Code writes Python functions from a task description. It uses no neural network. It combines search over small Python expressions, retrieval of existing code, and a few word statistics. We tested it on HumanEval and MBPP and compared it with Qwen3.5-0.8B on the same held-out tasks.

**Round 8 (candidate `cand-8`, not frozen; below):** retrieve-and-adapt kept with round 6's ranker and refusal model (dev +29 against +27). On blind set 4 (246 tasks) it gave exactly freeze-6's answers: 15 right, 6 wrong, 225 refused, +3. **The current system is `code-freeze-6`.**

**Round 7 (tag `code-freeze-7`):** retrieve-and-adapt candidates from all corpora. Dev MBPP best possible 86 -> 91, but top-1 and the weighted score did not move. Blind set 3 (208 tasks): freeze-6 14 right / 4 wrong / 190 refused (+6), freeze-7 22 / 10 / 176 (+2).

**Round 6 (tag `code-freeze-6`):** downloaded corpora (CoNaLa, CodeSearchNet, APPS, CodeContests, Python docs), mutated self-training tasks, recalibrated refusal. Blind set 2 (200 tasks): freeze-5 31 right / 6 wrong / 163 refused (+19), freeze-6 30 / 4 / 166 (+22).

**Round 5 (tag `code-freeze-5`):** scored on a fresh blind set of 175 MBPP-style tasks written by a separate agent: 24 right, 8 wrong, 143 refused (score +8 with a wrong answer at -2), thanks to calibrated refusal.

**Round 4 (tag `code-freeze-4`):** memory fix, more mining (125,391 pairs), self-training on new tasks each round with a growing sketch library; held-out MBPP 36/109, HumanEval 13/74.

**Round 3 (tag `code-freeze-3`):** a description-to-code corpus mined from local Python (75,157 pairs) trained the search prior, a code n-gram model and phrase alignments; held-out MBPP rose to 40/109, HumanEval stayed at 11/74.

**Round 2 (tag `code-freeze-2`):** verification, statement sketches and self-training were added; held-out MBPP rose from 32/109 to 33/109 and HumanEval from 10/74 to 11/74.

**Round 1 short answer:** on held-out tasks it solved 29% of MBPP (32/109) and 14% of HumanEval (10/74). On the 85 held-out MBPP tasks where we have Qwen3.5-0.8B outputs, the two are close: Qwen 29/85, PenLogic-Code 27/85. On HumanEval it is clearly weaker; a published third-party figure puts Qwen3.5-0.8B at about 32% there.

## Round 9 (in progress; not frozen, not blind-scored)

Round 9 adds a search over statement sequences (`stmt9.py`): loops with a running list, count, sum, string, set
or dict (get/setdefault/per-key max), filters inside the loop, first match, arg-max/arg-min, helper statements
(recursive flatten, all combinations, digits, divisors, prime factors), a second loop over the best statement
values, then an expression search over the parameters plus the statement values, and if/else branches when
there are two or more examples. Values are vectors over the example plus generated inputs, so equal behaviour is
kept once (observational equivalence). Loop skeletons are ordered by a table mined from the local corpora
(`data/stmt9_prior.json`). Candidates are checked in the sandbox on the visible example and then go to
freeze-6's ranker and refusal model (`run_eval2.py --round9`, `PLC_STMT9=<seconds>`).

Dev only (`results/r9/dev-scores.txt`, `score9.py`):

| dev | freeze-6 | + statement candidates |
|---|---:|---:|
| MBPP best possible (148) | 86 | **98** |
| MBPP tasks with no fitting candidate | 11 | **4** |
| HumanEval best possible (90) | 22 | **29** |
| HumanEval tasks with no fitting candidate | 35 | **26** |
| top-1 right, ranker only | 72 | 75 |
| weighted score at 2/3, all statement candidates | +25 (37 right, 6 wrong) | +25 (35 right, 5 wrong) |
| weighted score at 2/3, cheapest 3 per task | +25 | +27 (37 right, 5 wrong) |

The search finds real multi-statement programs (merge three dicts, per-key sums then arg-max, drop empty dict
items, flatten, join with a delimiter, number of divisors), but the frozen refusal model gives them low
P(right) (0.07-0.5), and every extra candidate lowers P(right) for the whole pool (its `log_ncands` weight is
negative). So best possible rises a lot and the weighted score barely moves. Not done: self-training with
verified statement programs (`selftrain9.sh` written, not run), the blind-set comparison and a freeze. Blind set 5
(219 tasks, `../penlogic-code-blind5/`, sha256 `50ef7d93…ec720`) was written by a separate agent and is unused and
unread. The work stopped here because the project is being merged into one system (tcmartin/penlogic).

## Round 8 (candidate tag `cand-8`)

Round 8 was kept small. The question was whether retrieve-and-adapt can stay in the system without round 7's loss, and what the tasks with no candidate need. A separate agent wrote blind set 4: 246 MBPP-style tasks in `../penlogic-code-blind4/`, sha256 `4bf6f47c…c397235ca`, never read here. Freeze-6 and the round-8 candidate were each scored on it once. The rule was to freeze only if the candidate beat freeze-6.

| blind set 4 (246 tasks) | right | wrong | refused | score (right - 2 x wrong) |
|---|---:|---:|---:|---:|
| freeze-6 | 15 | 6 | 225 | +3 |
| candidate (`cand-8`) | 15 | 6 | 225 | +3 |

**The two versions gave the same answer on every task.** They were right on the same 15, wrong on the same 6, and refused the same 225. An adapted candidate was never the top choice under round 6's ranker. Tasks with no fitting candidate went from 22 to 23, and the search's memory limit was reached 33 and 32 times, with no fatal errors. The candidate does not beat freeze-6, so it was **not frozen**: the workspace stays at `code-freeze-6`, and `cand-8` is kept only as a record.

Blind set 4 is also hard for this system: 21 answers, 15 right, +3. Across blind sets 2-4 freeze-6 scored +22, +6 and +3. It refuses about 85-90% of new MBPP-style tasks, and its answers are right about 70-80% of the time.

The blind-set answer files were deleted after scoring.

### Choosing the candidate on dev

Dev weighted score at threshold 2/3 over the 192 dev tasks with candidates. The freeze-6 refusal model was fitted with the dev pools included, so its rows are in-sample; the comparison between those rows is still fair.

| system | right | wrong | score |
|---|---:|---:|---:|
| freeze-6 (round-6 pools, ranker and refusal) | 37 | 5 | +27 |
| adapt + round-7 ranker + freeze-6 refusal | 40 | 10 | +20 |
| adapt + round-7 ranker + Platt fitted on a third of the training pools (logistic on the other two thirds) | 40 | 11 | +18 |
| freeze-7 (adapt, round-7 ranker, no Platt) | 44 | 14 | +16 |
| **candidate: adapt + freeze-6 ranker and refusal** | **37** | **4** | **+29** |

With the round-7 ranker, adapted candidates win the top spot more often, and the refusal model lets through wrong ones it has never seen. With round 6's ranker they stay in the pool: best possible rises from 86 to 91 on MBPP dev and from 22 to 23 on HumanEval dev. But they are chosen only when they beat everything else on round 6's terms. The Platt fit on a large training split (138 pools, a = 0.63) shrank confidence as much as the dev-half fits did, and scored lower on dev, so the candidate keeps freeze-6's recalibration.

### The real gap: tasks with no fitting candidate (dev only)

On dev, 11 MBPP and 35 HumanEval tasks have no candidate that reproduces the visible example (`gap8.py`). Their reference programs, grouped by what they need:

- **MBPP (11):**
  - dictionaries and tuples handled as whole values: merge three dicts; keep the dict items above n; drop empty items; join each tuple's elements with a delimiter; the maximum aggregate per key from a list of (key, value) tuples;
  - nested aggregation: the sum of digits over every number in a list;
  - formulas with a specific constant or a square root: circumference with 3.1415, the hypotenuse;
  - recursion or combinatorics: flatten a nested list, all combinations of a list;
  - a stateful partition: rearrange the first n elements.

  Most are 3-9 line programs the expression search can describe but does not reach in its budget, because they combine two or three operations on dicts or tuples that the operation prior rarely favours.
- **HumanEval (35):** 14 need a loop with running state, 13 several straight-line statements, 7 three or more conditions, 4 a helper function or recursion, 2 nested loops. These are longer multi-step programs with branches (parse a date, classify file names, interleave a delimiter, group parentheses), well beyond the sketches.

So the gap is not missing data. It is programs of 3-20 statements that combine several operations, with conditions, on structured values. Retrieval rarely finds them whole; adaptation only edits one thing; the search's budget runs out before depth 3-4 on dict and tuple operations. The next lever is a search over statement sequences, which these categories need, not more retrieval.

## Round 7 (tag `code-freeze-7`)

Round 7 turned near-miss functions into candidates: retrieve functions that almost fit from all corpora, then adapt them with small edits. A separate agent wrote blind set 3: 208 MBPP-style tasks in `../penlogic-code-blind3/`, sha256 `a7219878…b4f2def`, never read here. It was scored once with freeze-6 and once with freeze-7.

| blind set 3 (208 tasks) | right | wrong | refused | score (right - 2 x wrong) |
|---|---:|---:|---:|---:|
| freeze-6 | 14 | 4 | 190 | +6 |
| freeze-7 | 22 | 10 | 176 | **+2** |

**Freeze-7 scored lower than freeze-6.**
- **Task by task:** both right on 14. Freeze-7 answered 14 tasks that freeze-6 refused: 8 right, 6 wrong. The 4 that both got wrong stayed wrong. No answer came from an adapted candidate: all were search or retrieval programs, so the extra answers come from the refusal model.
- **Refusal model:** freeze-7's, fitted on training pools only without Platt, answers more: 32 answers at 69% right, against a predicted 84%. Freeze-6's answered 18 at 78%. Leaving Platt out, chosen because the separate-split Platt looked worse on dev, was the wrong call on this set. Freeze-6's recalibration shrank confidence and protected the score.
- **Blind set 3 is harder than set 2:** freeze-6 scored +6 here against +22 on set 2. 25 tasks had no fitting candidate with either version, and retrieve-and-adapt added a fitting candidate for none of them.
- **Memory:** no fatal errors; 29 and 30 caught MemoryErrors, all search-limit stops.
- **One slip:** one line of freeze-6's run log was read during the run (a refused task's candidate expression). The blind-set answer files were deleted after scoring.

### Retrieve and adapt (`adapt7.py`)

- **Corpus:** 82,943 functions. These are 41,367 from the local mined corpus plus CodeSearchNet (stdlib-only functions), 41,204 CoNaLa one-expression snippets (free variables become parameters), and 372 of the system's own verified programs. APPS and CodeContests are stdin/stdout programs, so they only feed the word prior; the library docs were already covered by the stdlib-callable index.
- **Retrieval:** BM25 over descriptions gives 300 hits, re-ranked by BM25 plus how well the function's operations fit the word-to-operation prior for the task; the best 30 are adapted.
- **Edit operators** (chains of at most two, fewer first, each chain recorded on the candidate):
  - align the signature: reorder, pack several arguments into a list, unpack a list argument, drop a trailing extra argument;
  - adapt the return value to the example's output type: list, tuple, bool, int or len, str, set;
  - swap an operation for the one the description names;
  - change a literal to a number the description mentions;
  - compose with one known operation after (sorted, len, sum, max, min, set, reverse, abs) or before (sorted, list, str, split, reverse), ordered by the prior.
- **Checking:** every candidate runs on the task's example in the sandbox; only passing ones are kept. The ranker and the refusal model then see them with the hard property checks, plus new features for the edit chain: the number of edits and each edit kind.

**Dev (measured before freezing):**

| dev | best possible before | with adapted candidates |
|---|---:|---:|
| MBPP (137 with candidates) | 86 | **91** |
| HumanEval (55) | 22 | **23** |
| MBPP training sample (200) | 110 | 117 |

- **What the new MBPP dev answers came from:**
  - "maximum difference between pairs": a `min_difference` function with min swapped for max;
  - "does a list contain a sublist": `contains_sublist` as found;
  - "number of divisors": a divisor-listing function wrapped in `len`;
  - "next perfect square" and "highest power of 2": verified generated-task programs, one with a constant changed.
- **Top-1 did not move:** 54 of 137 MBPP and 19 of 55 HumanEval, with either the round-6 ranker or the round-7 ranker. The ranker's edit weights were fitted with the round-6 score as a fixed offset on the 200 training pools. They came out positive for adapted candidates and for every edit kind, including the number of edits, so "fewer edits, more trust" was not borne out by the data.
- **Weighted score on dev MBPP at the 2/3 threshold** (refusal model fitted on training pools only): +13 before adaptation (29 right, 8 wrong) and +12 after (30 right, 9 wrong). The adapted candidates widen the pool but do not raise the score.

### Calibration on a separate split

The refusal model's logistic part was fitted on the training pools only (MBPP training tasks, 200 of them with adapted candidates). The Platt step was then fitted on dev, a split the logistic never saw, and checked by swapping halves of dev. It lowered the dev score: +9 (23 right, 7 wrong) against +16 (44 right, 14 wrong) without it, over 192 dev tasks with candidates. The Platt fits on the two halves were far apart (a = 0.60, b = -0.84 against a = 0.68, b = -0.06), because a 96-task split is too small to fit it reliably. Freeze-7 therefore uses the logistic fitted on training pools only, without Platt. Its dev numbers are fully out of sample.

### Self-training with adapted programs (`selftrain7.sh`)

Adapted candidates that passed the hidden checks became documents: on the 200 MBPP training tasks (only if they also agree with the reference on generated inputs) and on the 90 mutated tasks of round 6. That gave 89 new documents (14 MBPP adapted programs passed the asserts but disagreed with the reference), and the learned sketches grew from 252 to 285. On the fixed held-out curriculum (20 tasks) the best possible went from **10 before to 9 after**. So, judged by held-out tasks and not by pool size, the adapted documents do not help. Freeze-7 leaves them out and keeps round 6's documents, sketches and adaptation corpus.

### What freeze-7 is

Freeze-6 plus the retrieve-and-adapt candidates (82,943-function corpus built from round-6 documents), the edit-chain ranker weights (`data/rank_weights7.json`), and the refusal model fitted on training pools only (`data/abstain7.json`, no Platt).

## Round 6 (tag `code-freeze-6`)

Round 6 worked on generating more right candidates: downloaded corpora, a GPU enumeration test, self-training on new mutated tasks, and a recalibrated refusal rule. A separate agent wrote blind set 2: 200 MBPP-style tasks in `../penlogic-code-blind2/`, sha256 `f8b5891d…cb4ac7b9`, never read here. It was scored once with freeze-5 and once with freeze-6. Blind set 1 is used up, and its answer file was deleted.

| blind set 2 (200 tasks) | right | wrong | refused | score (right - 2 x wrong) |
|---|---:|---:|---:|---:|
| freeze-5 | 31 | 6 | 163 | +19 |
| freeze-6 | 30 | 4 | 166 | **+22** |

- **Score:** freeze-6 scores 3 points more than freeze-5 on the same 200 tasks. Both right on 27 tasks. Freeze-6 newly got 3 right and newly refused 4 that freeze-5 had right. It refused 3 that freeze-5 got wrong and answered 1 wrongly that freeze-5 had refused.
- **Answer precision:** 30 of 34 (88%) against 31 of 37 (84%). Freeze-6 predicted 80% on average, so the recalibration now leans slightly cautious.
- **No fitting candidate:** 10 tasks against 13. One right answer came from a CoNaLa one-liner.
- **Memory:** 25 caught MemoryErrors, all search-limit stops; no fatal errors (freeze-5: 18, none fatal).
- **Still mostly refusals:** on new MBPP-style tasks both versions answer fewer than one in five.

The blind-set answer files were deleted after scoring; only the counts above are kept.

### Downloaded data

Each dataset sits in its own folder under `/media/trevor/New Volume/datasets-nonneural/` (about 2.5 GB in total). Everything was treated as untrusted: it was parsed with `python -I` and never imported or run.

| source | kept | dropped as overlapping MBPP / HumanEval / blind sets |
|---|---:|---:|
| CodeSearchNet Python (train; docstring -> function) | 122,218 functions (24,073 self-contained) | 1,011 (853 same function name, 15 same normalised body, 106 same normalised text, 37 shared 8-word phrase) |
| CoNaLa mined (intent -> snippet), probability >= 0.1 | 90,427 documents; 41,204 one-expression snippets for retrieval | 20 (shared phrase); 11 more among the retrieval snippets |
| APPS train (problems with tests and solutions) | 4,939 | 60 |
| CodeContests train, 8 of 39 shards (Python 3 solutions) | 1,655 | 4 |
| Python 3.12 library reference (signature -> first sentence) | 5,034 | 1 |

Overlap was found through hashes (`blocklist6.py`): of the normalised description, its 8-word phrases, the normalised function body and the function name, for MBPP (257), HumanEval (164) and both blind sets. Only hashes of the blind sets were computed; their contents were never printed. Skipped: 239,566 CodeSearchNet methods (they need `self`) and 34,752 functions over 40 lines.

**What the data changed on dev:**
- **Word-to-operation prior** (dev op-ranking AUC, round-4 prior = 0.9013): CoNaLa at weight 0.1 gives **0.9102**, the largest gain since the first mined corpus. CodeSearchNet gives 0.9011 at weight 0.01 and 0.9004 at 0.02 (no gain); APPS and CodeContests 0.9020 at 0.02 and 0.8959 at 0.1; the library reference 0.9011-0.9015. Freeze-6 uses round-4's mined prior plus CoNaLa at 0.1.
- **One-liner retrieval from CoNaLa** (`conala_retrieve.py`): BM25 over intents, free variables bound to the task's parameters in every order, `print(x)` answers unwrapped to `x`. On dev MBPP, 19 tasks get a right CoNaLa candidate, but 18 of them already had one; the best possible went from 85 to 86. Examples: `len(arg0) != len(set(arg0))`, `max(map(len, arg0))`, `[x1 - x2 for x1, x2 in zip(arg0, arg1)]`. HumanEval: no change (22). Setting its ranker weight anywhere from 0 to 10.4 left dev top-1 at 53, so it is 0 in freeze-6.
- **CodeSearchNet functions in retrieval:** dev MBPP best possible 85 -> 88 (`contains_sublist` for "does a list contain a sublist", tuple and list subtraction).
- A bug found on the way: the sandbox runners read results from stdout, so a candidate that printed "1" was counted as a pass. The runners now send candidate output to /dev/null. In the earlier labelled pools only one candidate was affected, so earlier numbers stand; CoNaLa snippets print often.

### Bottom-up typed enumeration on the GPU

The shared GPU service (gpud, tag gpu-freeze-1, used read-only) has `typed.search`: bottom-up enumeration with observational equivalence over 38 operations on ints and int lists, up to depth 3, batched over tasks. We sent every dev task with one int or int-list argument: 44 MBPP tasks (35 programs found) and 22 HumanEval tasks (10 found). After rendering to Python and labelling, it gave **no** right program that the pools lacked. Its operations are a subset of what the CPU search already enumerates, with the example plus generated inputs and the learned prior as the search order. The candidate checks run arbitrary Python in a sandbox, and gpud has no kernel for that, so they stay on CPU worker processes.

### Self-training on new tasks (`mutate.py`, `selftrain6.sh`)

Each pass makes 30 new tasks by mutating verified programs:
- **swap:** an operation and the words that name it change together (max/min, upper/lower, even/odd, first/last, ascending/descending, any/all, sum/product, greater/smaller, vowels/consonants);
- **const:** a number shared by the description and the code changes in both;
- **compose:** two one-argument programs are chained, and the description joins the two.

Tests come from running the new program. A task is kept only if its description retrieves its operations under the word prior (AUC >= 0.75 and a used operation in the top 15). About 15% failed that round trip and 15-20% produced no usable tests.

| pass | new tasks | newly verified | documents | learned sketches |
|---|---:|---:|---:|---:|
| 0 (start: round-5 state) | - | - | 295 | 223 |
| 1 | 30 | 24 | 319 | 240 |
| 2 | 30 | 25 | 344 | 249 |
| 3 | 30 | 28 | 372 | 252 |

With new tasks every pass, verification keeps growing (24, 25, 28); the sketch library grows more slowly, because many verified programs share a shape. The fixed held-out curriculum set (20 tasks) did not move: best possible 10 before and 10 after. The mutants stay close to programs the system can already write, so they add coverage near what it knows, not new kinds of programs.

### Calibration

5-fold cross-validation by task over 596 labelled pools (MBPP training + dev), out of fold:

| predicted band | n | predicted | actual |
|---|---:|---:|---:|
| 0.00-0.30 | 233 | 0.14 | 0.16 |
| 0.30-0.50 | 117 | 0.40 | 0.42 |
| 0.50-0.67 | 83 | 0.58 | 0.55 |
| 0.67-0.80 | 62 | 0.73 | **0.65** |
| 0.80-0.90 | 53 | 0.85 | 0.85 |
| 0.90-1.00 | 48 | 0.96 | 0.92 |

The overconfidence seen on blind set 1 sits in the band just above the 2/3 threshold. A Platt-style recalibration fitted on the out-of-fold predictions (p' = sigmoid(0.775 logit p - 0.066)) moves the out-of-fold score at threshold 2/3 from +61 to +66 (114 right, 24 wrong against 129 right, 34 wrong). The fit and the check use the same out-of-fold set, so +66 is slightly optimistic. Freeze-6 uses the recalibrated model.

### What freeze-6 is

Freeze-5 plus: the CoNaLa prior, CoNaLa one-liner retrieval, CodeSearchNet functions in the retrieval index, round-6 documents and sketches (372 and 252), the recalibrated refusal model, and the sandbox stdout fix. The memory fix holds (tables take about 700 MB before the 1.5 GB limit).

## Round 5 (tag `code-freeze-5`)

MBPP and HumanEval had been scored several times, so round 5 was measured on a fresh blind set. A separate agent wrote 175 small Python tasks in MBPP style, each with 3 asserts, and checked every reference solution. It kept them where this project never read them (`../penlogic-code-blind/blind_tasks.jsonl`, sha256 `1718d983…c6b4f2a1`). The solver saw each task's text and first assert, exactly as with MBPP, and the set was scored once at `code-freeze-5`. A wrong answer counts -2, a refusal 0, a right answer +1.

| blind set (175 tasks) | right | wrong | refused | score (right - 2 x wrong) |
|---|---:|---:|---:|---:|
| freeze-5 | 24 | 8 | 143 | **+8** |

Of the 143 refusals, 128 came from the calibrated rule (P(right) below 2/3) and 15 from having no candidate that fits the example. The 32 answers were right 75% of the time; the model had predicted 84% on average, so it is somewhat overconfident. Of the 24 right answers, 17 came from retrieval (MBPP training solutions, templates, stdlib) and 7 from the search; the 8 wrong ones were 5 search programs (one from the second pass) and 3 retrieved functions. The second pass ran on 44 tasks. We did not grade the refused answers, to keep the single scoring clean, so we cannot say how many "answer always" would have got right. On dev that policy scored -112 on MBPP against +16 with refusals.

In plain terms: on new MBPP-style tasks, the system answers about one task in five and is right on three quarters of those answers. It solves 14% of the set outright, in line with 30-37% on MBPP held-out, where the training corpus's near-duplicates help retrieval.

### What was built

1. **Reading the description with the structure layer** (`frames_feat.py`, nonneural-structure at tag `structure-freeze-2`, run from an exported copy, read-only). Each description's frames become tokens: predicate, event class, role heads (the thing asked for, kept apart from its modifiers), words inside each role, wh-focus, quantity relations. We parsed 22,944 descriptions (all benchmark and training tasks plus part of the mined corpus) and added the tokens to the word-to-operation prior. Dev op-ranking AUC (corpus-only prior, 231 dev tasks): words only 0.8781; all frame tokens 0.8709; predicates and role heads 0.8751; role heads 0.8772; predicates 0.8775; theme-phrase words 0.8782; event, wh, relations 0.8787. **No variant helps**, because the words already carry what the frames add at this level. Frame tokens are therefore off in freeze-5 (`PLC_FRAMES` unset). We did not finish parsing the 108,000 mined descriptions after the corpus-only test came out flat. We did not build the frame-to-sketch mapping either: with under 100 verified sketch programs there was nothing to learn it from.
2. **The ICL library as an oracle** (nonneural-icl at tag `icl-freeze-4`, API 1.3, exported read-only; `icl_fit.oracle`). For tasks with at least two examples and one argument, `icl.api.solve` (dynamic programming over known operations and fitted steps, chosen by leave-one-out on the examples) predicts the outputs of three generated inputs. A candidate that matches every confident prediction gets the ranker feature `icl_oracle` (hand-set weight +1). On the 30 dev HumanEval tasks it applies to, it was confident on 11. Among those tasks' candidates, 40 of the 55 that agreed with it were right, against 12 of the 42 that did not. It cannot fire on MBPP-style tasks: one example leaves nothing for leave-one-out. It stays an oracle, not a candidate source, because its programs are compositions inside the library, not Python we can run in the sandbox.
3. **Refusing when an answer is probably wrong** (`abstain.py`). With wrong = -2, answering pays only when P(right) > 2/3. A logistic model estimates P(right) for the chosen answer from the ranker score and margin, cluster support, property evidence, crash rate, coincidence shape, source, and candidate counts. Fitted on the 473 MBPP training pools only and tested on dev (round-3 system pools):

   | dev | answer always: right / wrong / score | refuse below 2/3: right / wrong / refused / score |
   |---|---:|---:|
   | MBPP (137 with candidates) | 54 / 83 / -112 | 30 / 7 / 100 / **+16** |
   | HumanEval (55 with candidates) | 19 / 36 / -53 | 13 / 5 / 37 / **+3** |

   The frozen model (`data/abstain5.json`) was refitted on the training pools plus those dev pools.
4. **Self-training passes** (`selftrain5.sh`). Every verified program becomes a prior document and a learned sketch; then the solver runs again (10 s search, 4 s sketches) on training tasks that had none. Verified means the task's hidden checks pass, and for MBPP search programs agreement with the reference on generated inputs.

   | pass | what ran | newly verified | documents | learned sketches |
   |---|---|---:|---:|---:|
   | 0 | harvest of every earlier labelled training pool (1,004 tasks) | 449 tasks (292 kept; 100 MBPP programs passed the asserts but disagreed with the reference) | 292 | 220 |
   | 1 | 50 unverified MBPP training tasks + 27 unverified curriculum tasks | 9 tasks (3 kept as documents) | 295 | 223 |
   | 2 | the same 77 tasks, with pass 1's additions | 0 new (the same 9) | 295 | 223 |

   Pass 1 added 9 verified tasks: 4 came from mined retrieval, 2 from learned sketches, 3 from the search. Pass 2 added nothing, because new documents and sketches only help when new tasks arrive (round 4 showed the same). Freeze-5 uses pass 1's documents and sketches.
5. Memory: the round-4 fix carries over (tables loaded before the 1.5 GB limit, search bank freed before retrieval). The blind run recorded 28 caught MemoryErrors on 13 tasks, all search-limit stops, and no fatal errors.

### What freeze-5 is

The round-4 system, with the self-trained documents and sketches, the ICL oracle feature, and refusal below P(right) = 2/3. Frame tokens are off (they did not help).

## Round 4 (tag `code-freeze-4`)

Round 4 fixed round 3's memory bug, finished more of the mining, and changed self-training so that every round trains on new and harder tasks and grows a library of sketches.

| | MBPP held-out | HumanEval held-out | MemoryErrors that lost candidates (held-out) |
|---|---:|---:|---:|
| freeze-2 | 33/109 | 11/74 | — |
| freeze-3 | 40/109 | 11/74 | 3 fatal on MBPP; 10 HumanEval tasks left with no candidates |
| **freeze-4** | **36/109** | **13/74** | 0 (0 fatal; 61 search-limit stops on 25 tasks) |

**Short answer:** the memory fix works: no MemoryError cost a candidate on held-out or on the dev check. HumanEval held-out is the best so far, **13/74** (17.6%), with abstentions down from 31 to 24. MBPP held-out is **36/109**: 4 below freeze-3's 40 and 3 above freeze-2's 33. Against freeze-3 it gained 2 and lost 6, all from changed search orders or ranking flips (for example `max(arg0) + min(arg0)` now loses to a longer program, and a stdlib `min` to a retrieved function). None came from memory. The rounds 2-4 MBPP numbers (33, 40, 36) span about the noise of a 109-task set, so freeze-3's 40 was probably partly luck. Self-training now keeps producing new verified programs and the sketch library keeps growing, but the fixed held-out evaluation sets again did not move.

Held-out was scored once at tag `code-freeze-4` (`results/heldout4-*.jsonl`), with `run_eval2.py --round4`. Because freeze-3's memory bug suppressed HumanEval candidates, rescoring held-out at the new tag was agreed beforehand.

### The memory fix

- The worker now loads every table (prior with the mined counts, mined index, code n-gram model, alignments, spec model, ranker weights, learned-sketch library) before the address-space limit is set, and the limit is 1.5 GB instead of 850 MB. The loaded tables take about 634 MB, so the search has about 900 MB of headroom (freeze-2 had about 650 MB, freeze-3 about 450 MB).
- The search now frees its term bank before retrieval, sketches and the checks run in the same process. In freeze-3 the bank was still alive during retrieval, which is where the fatal MemoryErrors came from.
- Every caught MemoryError is counted per task, by place (`memwatch.py`; `mem_errors` and `mem_where` in the result files). "search" means the expression search reached the limit: it stops enumerating and keeps what it found. The limit has acted as the search's memory budget since freeze-1. Every other place (retrieval, sketches, mined retrieval, learned sketches, a fatal error for the whole task) loses candidates.
- Held-out: 61 caught MemoryErrors on 25 of 183 tasks (25 on 10 MBPP tasks, 36 on 15 HumanEval tasks), all of them the search reaching its limit. There were none in retrieval, sketches, mined retrieval or learned sketches, and no fatal errors (freeze-3: 3 fatal on MBPP).
- Dev: rerun of the 20 dev MBPP tasks that lost candidates or failed in freeze-3 (plus a few others) and of the 11 dev HumanEval tasks whose candidates shrank or vanished. There were 17 caught MemoryErrors, all search-limit stops, and none lost candidates. The five MBPP tasks that failed with a fatal MemoryError in freeze-3 now have 9, 42, 2, 0 and 0 candidates; one of them (flatten a nested list) now passes. HumanEval candidate counts recovered (for example 14 against 5, and 8 against 5). Three HumanEval tasks still have none: the search with the new prior finds nothing for them, and only one of the three ran into the limit. On these subsets freeze-4 passes 7 of 20 MBPP (freeze-3: 6) and 2 of 11 HumanEval (freeze-3: 2). We did not run the full dev set for freeze-4. At this load it would have taken about eight hours with one process.

### Mining, continued

The round-3 walk of ~/Projects had stopped early. We resumed it (files that had already produced pairs were skipped, and earlier bodies still deduplicate), and mined /srv/ai/projects completely (never /srv/ai/sealed). ~/Projects yielded 48,710 new pairs from 126,000 unique files (350,680 visited). We stopped it again after an hour, still inside ~/Projects (text-generation-webui's bundled environment); most of what remained was duplicate library copies. /srv/ai/projects gave 1,524 new pairs from 15,597 unique files. The contamination filter was the same as in round 3 (name, normalised body, shared 8-word phrase). Total: **125,391 unique pairs** (75,157 in round 3), 24,314 self-contained, 20,644 in the retrieval index.

- Mined prior: dev op-ranking AUC 0.9013 at weight 0.02 (0.8987 with the round-3 corpus, 0.878 without). The gain over round 3 is small, so more of the same mining mostly saturates.
- Code n-gram model retrained on 122,984 functions (3.02 bits per token on a new held-out sample of mined functions); alignments retrained on 124,116 pairs.

### Self-training that keeps going (`selftrain4.sh`, `curriculum.py`, `learned_sketch.py`)

- **New tasks every round.** A curriculum generator draws 20 new generated tasks per round with a new seed, and the share of harder levels grows each round. Level 1 is round 2's single-predicate families. Level 2 combines two predicates (and, or, and not) inside counts, sums of a map, first matches, next-number searches, longest runs, word filters and pair counts. Level 3 chains steps: filter, sort and take k; map then count; dictionaries of counts; the max-by-key among filtered words; increasing runs; digits with a property. Each round also adds a fresh slice of 20 mined-function tasks.
- **Longer searches on fewer tasks:** training searches get 8 s plus 4 s of sketches (round 3 gave 2 s plus 1 s), on 40 tasks per round.
- **A sketch library that grows.** Every verified program becomes a learned sketch: its code with predicate holes (the test of an `if`, `while`, conditional or comprehension filter that uses a loop variable) and integer-constant holes. For a new task, the nearest learned sketches by description are refilled from a predicate bank (even, odd, divisible by k, greater than k, prime, palindrome, square, power of two, uppercase, vowel, length ...) or with the task's numbers, and checked in the sandbox. Example: a verified "count the numbers that are even" program, refilled with the prime predicate, solved "count the numbers that are prime".
- Evaluation after every round on fixed held-out sets: 20 mined-function tasks, 20 tasks of the 9 held-out generated families, and 20 held-out curriculum tasks (levels 1-3, drawn once with another seed).

| after round | mined-function tasks (20): best possible / top-1 | held-out generated families (20) | held-out curriculum (20) |
|---|---:|---:|---:|
| 0 | 10 / 10 | 7 / 1 | 9 / 4 |
| 1 | 10 / 10 | 7 / 1 | 8 / 3 |
| 2 | 10 / 10 | 7 / 1 | 9 / 4 |

The loop no longer stalls on the training side. Round 0 verified programs for 20 of its 40 new tasks, and the sketch library grew from 137 to 145. Round 1 verified 13 of its 40 new, harder tasks (3 of them through learned sketches, so the library now feeds itself), and the library grew to 151. In round 3 the training tasks were reused, so round 1 found nothing new; here every round brings new tasks. The fixed held-out sets did not move, though. The library grows by only 6-8 sketches a round, and the new sketches rarely match the held-out families. Top-1 in this table uses the freeze-1 score, which never picks a learned candidate, so the table understates what learned sketches add to the pool: on the held-out curriculum, 3 of the 9 best-possible tasks are solved only by learned sketches. A bug lost one learning step: round 1's learning first read behaviour-cache files as pools and failed. It was rerun before round 2's evaluation (`st4_fix.sh`), so round 2 used the correct state.

### What went into freeze-4

The larger mined tables (prior at weight 0.02, retrieval index, n-gram model, alignments), the memory fix, and the learned-sketch library as it stood after round 1 of the round-4 self-training (145 sketches, `data/learned_sketches.jsonl`). Learned-sketch candidates get a hand-set weight of -1. Fitting that weight on the 40 training tasks produced nonsense weights near +9 that made the training choice worse, so we did not use the fit. The prior documents and TD costs from self-training are not in freeze-4; they never showed a gain.

### Round 4 files

`memwatch.py` MemoryError accounting · `curriculum.py` harder generated tasks each round · `learned_sketch.py` learned sketch library · `selftrain4.sh` self-training rounds · `build4.sh` round-4 tables · `final4.sh` held-out run · `data/rank_weights4.json`, `data/learned_sketches.jsonl`. The round-4 corpus and tables are in `data/mined4/` (not committed; `mine.py` and `build4.sh` rebuild them).

## Round 3 (tag `code-freeze-3`)

Round 2 showed that the checks recognise wrong answers, but the right program is usually not among the candidates. Round 3 therefore worked on generating candidates, using a corpus mined from local code. The number to move was the best possible score: is a right program anywhere in the pool?

**Short answer:** held-out MBPP rose from 33/109 to **40/109** (36.7%): 7 tasks gained, none lost. HumanEval stayed at **11/74**, and a memory bug in the frozen system cost it candidates (below). The gain comes from the word-to-operation prior learned from the mined corpus (dev op-ranking AUC 0.878 to 0.899), which changes what the search builds first. Retrieval and editing over library code added almost nothing for benchmark-style tasks (2 more dev MBPP tasks, both by coincidence; none on HumanEval). Two more rounds of self-training again changed nothing beyond noise.

| | MBPP held-out | HumanEval held-out |
|---|---:|---:|
| freeze-1 | 32/109 | 10/74 |
| freeze-2 | 33/109 | 11/74 |
| freeze-3 | **40/109** | **11/74** |
| freeze-3 abstained | 10 | 31 |

What changed on held-out MBPP. Five gains come from the search with the mined prior: "sequence given in the patterns array" (`arg0 == sorted(arg0, reverse=True)`); "closest smaller number" (`len(list(range(1, arg0)))`, a correct if odd `n - 1`); counting tuples regardless of order (`dict(collections.Counter([tuple(sorted(x)) for x in arg0]))`, not found before); `(2 ** arg0) // 2`; trapezium median `(arg0 + arg1) / 2`. Two come from ranking, where the ranker now prefers a stdlib function (`str.islower`, `min`). Exact McNemar test on 7 gained against 0 lost: p = 0.016.

**Memory bug in the frozen system.** The round-3 tables (mined prior counts, index, n-gram model, alignments) add about 200 MB to each worker, and the workers keep freeze-1's 850 MB address-space limit. Under that limit the search, the sketches or the retrieval check sometimes hit a MemoryError. It is caught, so the task simply gets fewer candidates. On held-out this left 10 HumanEval tasks and a few MBPP tasks with no candidates at all (3 MBPP tasks logged the error); 8 HumanEval tasks that had an answer at freeze-2 were abstained. Rerunning three dev HumanEval tasks with a 1.5 GB limit (what the task allows) restored the missing candidates. The held-out numbers above are from the frozen code with the bug; we did not rescore. The fix for round 4 is one line: raise `PLC_WORKER_MEM` to 1.5 GB, or load the tables before the limit is set.

Held-out was run once at tag `code-freeze-3` with `run_eval2.py --round3` (`results/heldout3-*.jsonl`). Dev was then run end to end with the same frozen code (`results/dev3-*.jsonl`): MBPP **54/148** (11 abstained, 5 MemoryErrors), HumanEval ****18/90** (35 abstained)**. Against freeze-2's 56/148 and 18/90, dev went down slightly while held-out MBPP went up by 7. Over dev and held-out MBPP together, freeze-3 has 94/257 against 89/257. The held-out gain is probably real but partly luck, and the two splits disagree on how large it is.

### The mined corpus (`mine.py`)

We walked the Python stdlib, the site-packages of the local conda environments and venvs, and the repos in ~/Projects and /srv/ai/projects (never /srv/ai/sealed, never this project). Identical files were read once. Every top-level function with a docstring or a comment right above it became a pair (first docstring paragraph, code without the docstring), skipping functions of 1 or over 40 lines. After deduplication by the normalised body (local names renamed), **75,157 unique pairs** remained; 14,810 of them use only builtins and the stdlib. Contamination filter: a function was dropped if its name is a HumanEval or MBPP test-split function name (345 drops across the two mining processes), if its normalised body equals a reference solution (16), or if its description shares an 8-word phrase with a benchmark description (13). The two processes covered 113,093 and 73,600 files (127,205 unique); the second was stopped early for time, so parts of ~/Projects and /srv/ai/projects were not read. Far fewer than "hundreds of thousands" of pairs.

### What was learned from it

- **Word-to-operation prior** (`mined_prior.py`): the mined functions as extra documents for the naive-Bayes prior, at weight 0.02 each. Dev mean ROC AUC for ranking the operations a reference solution uses rises from 0.878 to **0.899**; weights 0.05, 0.1 and 0.3 give 0.896, 0.894 and 0.888. This is the largest gain any word-to-operation source has given (the LLM weight-reading tables gave +0.005 to +0.010).
- **Phrase-to-fragment alignments, IBM Model 1** (`align.py`, 74,136 pairs, 4 EM iterations): t(fragment | word). Examples: sort → `sorted` 0.15, maximum → `max`, minimum → `min`, lowercase → `lower` 0.34, uppercase → `upper` 0.25, reverse → `reversed`, sum → `sum` 0.19, length → `len`, square → `2`, `*`, `**`. Used as a ranking feature: the mean over a candidate's code fragments of log p(f | description) - log p(f).
- **Code n-gram model** (`codelm.py`): 4-gram counts with interpolated absolute discounting over normalised Python tokens from 73,153 mined functions. 2.87 bits per token on 2,000 held-out mined functions, 3.44 on MBPP training references. It ranks edited and spliced candidates before they are checked, and gives the ranking feature `lm_bpt`. It does not generate code token by token: on its own an n-gram produces plausible fragments, not working functions, so it scores and orders; the search and the sketches build.

### Generation by retrieval, editing and splicing (`mined_retrieve.py`)

BM25 over the descriptions of 12,454 self-contained mined functions with 1-4 parameters. For each task the 30 nearest functions that fit the signature are renamed and adapted (both argument orders for two parameters, with the stdlib imports they need). Then they are edited: one numeric constant changed, or an operation swapped for its counterpart when the description asks for it (max/min, </>, upper/lower, any/all, first/last, ascending/descending, even/odd, startswith/endswith, sum/product). Retrieved one-argument functions are also spliced into statement sketches as a helper H: count, filter, map, sum, first match, all/any, max/min/sorted by key over the input list; next/previous number with H, count or list or sum of 1..n with H, the n-th number with H. Everything runs on the prompt's examples in the sandbox and only passing programs are kept.

### Best possible score (is a right program in the pool?)

| dev, best possible | freeze-2 pools | + mined retrieval/edit/splice | freeze-3 end to end |
|---|---:|---:|---:|
| MBPP (148) | 82 | 84 | 85 |
| HumanEval (90) | 21 | 21 | 22 |

The freeze-3 column is the dev run of the frozen system with every candidate dumped and labelled. On MBPP it has right programs for 5 tasks that the freeze-2 pools lacked (all from the search) and lost 4, one of them to the memory bug.

- Mined retrieval added two MBPP tasks: "divisible by 11" via `is_divisible_by_16` (a coincidence the weak tests accept) and "word containing z" via a spliced stop-word helper. Library code rarely does what an exercise asks.
- The mined prior was tested on the 66 dev MBPP tasks whose freeze-2 pool had no right program (search only, same budget). It found one for 5: tetrahedral number `math.comb(arg0 + 2, 3)` and `'z' in arg0` are real; three are coincidences. Tasks that already had a right program were not re-run, so any losses there are not counted.

### Ranking

On the same dev pools (freeze-2 search plus mined candidates), the freeze-3 ranker picks a right answer for 58 MBPP tasks where the freeze-2 ranker picks 54, and 18 for both on HumanEval.

The round-2 ranker plus two new features, fitted on the 473 MBPP training pools with the round-2 score as a fixed offset: `align_lift` +0.057, `lm_bpt` -0.011 per bit. 5-fold CV top-1 on those pools is 189, against 185 for the round-2 ranker, whose score is in-sample there. Mined candidates get a fixed weight of -3, so they are chosen only when nothing else fits the examples: on dev their only passes were coincidences, and there were no labelled training pools with mined candidates to fit the weight.

### Self-training, several rounds (`selftrain3.sh`, `mined_tasks.py`)

We made 122 tasks from mined functions: simple argument types (int, str, list of ints, pairs) are tried in the sandbox until the function runs and its output varies, then the task is built like a generated task, with hidden input/output pairs from the function itself. When one of these tasks is searched, retrieval leaves out the function and any copy with the same name. Each round: search (budget 2 s, sketches 1 s, mined prior) on 60 mined-function tasks and 40 tasks of the training families of the generated set. Verified programs become prior documents; TD recomputes operation costs and sketch-family values. Evaluation after every round on 30 held-out mined-function tasks and 30 tasks of the 9 held-out generated families.

| after round | mined-function tasks (30): best possible / top-1 | held-out generated families (30): best possible / top-1 |
|---|---:|---:|
| 0 (no self-training) | 14 / 14 | 10 / 3 |
| 1 | 14 / 14 | 10 / 4 |
| 2 | 14 / 14 | 10 / 4 |

Round 0 verified programs for 44 of the 100 training tasks; TD over 773 derivations then made `len`, `int`, `eq`, `sub`, `mul` and a few more operations dearer. Nothing carried over beyond one task. Rounds this small (100 training tasks, 2-second searches) are what the load allowed.

### Compute

The machine ran at a load average of 45-57 on 4 cores the whole time, and the round was kept to 1-2 processes. Mining 127,000 unique files took 30 minutes with two processes. Each self-training round of 160 tasks took about 40 minutes at a 2-second search budget. The held-out run took about three hours (two processes, one per benchmark). The dev run of freeze-3 took another three and a half hours. numpy ran very slowly until BLAS was limited to one thread (`OPENBLAS_NUM_THREADS=1`; now set by `run_eval2.py`).

### Round 3 files

`mine.py` corpus miner · `mined_prior.py` prior counts and AUC evaluation · `align.py` IBM Model 1 · `codelm.py` code n-gram model · `mined_retrieve.py` retrieval, editing, splicing · `oracle3.py` best-possible measurement on pools · `mined_tasks.py` tasks from mined functions · `selftrain3.sh` multi-round self-training · `data/rank_weights3.json` round-3 ranker. The mined corpus and its indexes (`data/mined/`, 170 MB) are not committed; `mine.py` rebuilds them.

## Round 2 (tag `code-freeze-2`)

Round 2 added checking, statement sketches and self-training around the freeze-1 system. Everything below ran without any neural network.

**Short answer:** held-out MBPP 33/109 (30.3%) and HumanEval 11/74 (14.9%), against 32/109 and 10/74 at freeze-1: one more task each, which is within noise. The checks find wrong answers well, but with one example per MBPP task the correct program is usually not among the candidates, so better ranking gains little. On generated tasks with whole families held out, the learned verifier ranker carries over clearly (35 against 23 of 107). Self-training for one round changed almost nothing.

| | MBPP dev | MBPP held-out | HumanEval dev | HumanEval held-out |
|---|---:|---:|---:|---:|
| freeze-1 (commit `177248f`) | 60/148 | 32/109 | 17/90 | 10/74 |
| freeze-2 (tag `code-freeze-2`) | 56/148 | **33/109** | 18/90 | **11/74** |
| freeze-2 abstained | 7 | 9 | 35 | 23 |

What changed on held-out, task by task. MBPP gained 4 and lost 3. Gains: counting true booleans (`sum(arg0)`, found once the probes stopped making it look constant), sum of the largest and smallest value, removing odd numbers (a retrieved function the new ranker preferred), and removing lowercase letters (found by the second pass). Losses: "closest smaller number than n", where the second pass replaced a flagged but correct `arg0 - 1` with `arg0 ^ 1`, and two ranking flips. HumanEval gained 3 (two higher-order programs the new search finds, one coincidence) and lost 2 (a fold sketch and a ranking flip). The second pass ran on 22 MBPP and 11 HumanEval held-out tasks; 3 of each then passed. HumanEval abstentions fell from 32 to 23.

The frozen benchmark system does not use the round-1 self-training outputs (learned prior documents, TD operation costs, TD sketch order): one round moved nothing measurable, and adding them would have needed a new dev run. It does use everything else above.

Held-out was scored once, with the code at tag `code-freeze-2` (`results/heldout2-*.jsonl`). The tag was moved once before any held-out task ran: a numpy import crashed workers under the memory limit, and the fix is the last commit. Dev numbers: the frozen ranker applied to the candidate pools the dev run dumped (the same first choice the frozen code makes), and the tasks whose first choice failed the hard checks re-run end to end with the second pass (`dev_final.py`). The ranker was fitted on MBPP training tasks only, not on dev. The search design was developed while looking at dev, as in round 1.

### What was built

1. **Typed input generator** (`gen.py`). It infers a schema from the example arguments (ints with sign and range, floats, strings by character class or words, lists, tuples, matrices, dicts) and keeps simple relations (an int equal to a list's length, an index, an element of the list, sorted lists). It also enumerates small domains exhaustively (ints 0-6, int lists of length at most 2 over {0, 1, 2}, short strings) for bounded checks.
2. **Behaviour runner** (`behave_run.py`, `verify.py`). All candidates run on about 36 generated inputs plus shuffled copies (order invariance), scaled copies (homogeneity), one-element changes (does the output depend on every position?) and f(f(x)) (idempotence), in one sandboxed process per task.
3. **Specifications from the description** (`specs.py`). 50 properties: permutation of an argument, sorted, same length, subset, member, substring, non-negative, integer, count bounds, within the argument's range, greater or less than the argument, idempotent, order-invariant, homogeneous of degree 1-3, monotone, non-constant, output type. We ran the 687 reference solutions of the MBPP train/validation/prompt splits and the dev splits on generated inputs, recorded which properties each satisfies, and fitted a naive-Bayes table from description words to properties. Leave-one-out AUC: homogeneous degree 2 ("area") 0.96, degree 3 0.93, member 0.91, monotone 0.88, permutation 0.87, idempotent 0.84, subset 0.83. A logistic regression was not better (mean AUC 0.69 against 0.71, `spec_lr.py`).
4. **Differential testing and clustering.** Candidates with the same outputs on the generated inputs form a cluster; cluster size counts distinct origins (AlphaCode-style).
5. **SMT checks** (`smt.py`, z3 in the project venv). Integer search programs are translated to z3 with Python's floor division and modulo; z3 looks for a counterexample to a predicted property (non-negative, monotone, greater than the argument ...) in the box 0..10^4, or proves it there.
6. **Verifier ranker** (`rank.py`, `rank_fit.py`). A listwise softmax over each task's candidates, with the freeze-1 score as a fixed offset, fitted on candidate pools of the 473 MBPP training tasks labelled by their hidden asserts. Features: source, crash rate, constant output, output type, property log-likelihood ratio against the property's base rate, confident property violations, SMT results, cluster size, position sensitivity, and the shape of the program (literal subscripts such as `arg0[2]`, numbers the description does not mention).
7. **Statement sketches** (`sketch.py`): `k = n + 1; while not P(k): k += 1` (and the downward version), first match (`for i, x in enumerate(a): if P: return x`), fold and scan with an accumulator, longest run, and structural recursion over nested lists and dicts. Holes are filled by the expression search, and where possible the examples are turned into examples for the hole (P(out) is true and P(v) false for every v the loop passes before it).
8. **Search changes** (`solve.py`, `checks.py`, `fit.py`). Numbers at the end of a sentence ("divisible by 11.") are now read as constants (a freeze-1 bug), and constants the description names win ties. Half the search's probe inputs are now drawn fresh from the example types: freeze-1's probes only reordered or nudged the input, so a correct count or sum often gave the same output on every probe and was thrown away as "constant". Solutions that look like coincidences (literal subscripts, unexplained numbers) no longer stop the search.
9. **Second pass** (`solve2.py`). When the chosen answer fails a hard check (crashes, constant, wrong type, a confidently predicted property violated, an SMT counterexample), the search runs again with the higher-order phase always on and does not stop until a solution fits the predicted properties; then the best candidate that passes the checks is chosen.
10. **In-context fitting.** (a) `fit.py`: the search accepts a solution only if it also fits the properties predicted for the task on the probe inputs (used in the second pass). (b) `icl_fit.py`: for tasks with at least three numeric examples, the code-only ICL library in `../nonneural-icl` (used read-only) fits ridge, polynomial, tree and other learners by leave-one-out; if the fit is exact its predictions on the generated inputs are a second opinion (feature `icl_agree`).
11. **Generated training tasks** (`synth_tasks.py`, 484 tasks): 399 compositions in 20 families that need loops, filters, state or several statements (count the numbers that are P, sum of f(x) over x with P, smallest number above n that is P, longest run, first match, pair counts, digit loops, running folds, word transforms ...); 50 stdlib functions described by their docstrings; 35 variants of MBPP training tasks with antonyms or numbers changed in the description and the code together. Each has 1 or 3 visible examples and 40 hidden input/output pairs from the reference.
12. **Self-training** (`pool.py`, `learn.py`, `td.py`, `selftrain.py`). Search, check, keep the verified programs, retrain, search again. A program counts as verified when it passes the hidden checks; for MBPP training tasks a DSL program must also match the reference on 30 generated inputs (differential testing). Verified programs become documents for the word-to-operation prior. A value for partial programs and sketches is learned by TD(0) (below) and reorders the search. Nine families were held out completely.
13. **Dynamic programming over programs.** The expression search was already bottom-up with observational equivalence: it keeps one program per distinct behaviour on the examples and probe inputs, and every kept term stores its output values, so larger programs are evaluated from memoised sub-expression values, never re-run. On 8 dev tasks, up to cost 5, it built 99,447 well-typed programs and kept 27,332 distinct behaviours (3.6 times fewer; with fresh probes 111,355 and 32,915, 3.4 times). The saving compounds with depth, because only kept terms are combined further.
14. **TD values** (`td.py`). Every search or sketch candidate in a labelled pool is a derivation tree; the reward (1 if verified) arrives at the root and TD(0) with sample-average steps and discount 0.9 backs it up to each sub-expression state (operation, parent operation). Sketch families get a value too. Operations whose value is at least twice the mean get cheaper in the search, those under a third dearer; sketch families get budget in order of value. Over 7,464 derivations: sorting by a key, tuples and joins came out valuable; bit shifts, `&`, floor division, subtraction and `ceil` came out poor (they are what coincidental fits are made of).

### Which checks catch wrong candidates

On the dev MBPP candidate pools of the final search (2,027 candidates, 1,763 wrong, so a check that flags at random has precision 0.87):

| check | wrong flagged | right flagged | precision |
|---|---:|---:|---:|
| output type differs from the example | 282 | 11 | 0.96 |
| same output for every generated input | 103 | 3 | 0.97 |
| crashes on over 20% more inputs than the best candidate | 118 | 8 | 0.94 |
| violates a property the words predict with p >= 0.85 | 640 | 60 | 0.91 |
| yes/no task, always the same answer | 18 | 3 | 0.86 |
| fails to load or run | 66 | 5 | 0.93 |
| SMT counterexample | 0 | 0 | — |
| any hard check | 942 | 75 | 0.93 |
| not in the largest behaviour cluster | 989 | 86 | 0.92 |

SMT translated and checked 677 integer candidates across dev. It found no counterexample the random inputs had missed, and proved at least one predicted property (on the box) for 85 of them. For programs this small, dense testing already does the job.

**Precision of the verifier.** On dev MBPP, the chosen answer is right 38% of the time. The hard checks flag 36 chosen answers, 24 of them wrong. Abstaining on flagged answers would raise precision from 0.38 to 0.40 and cost 12 correct answers, so we do not abstain; the flag triggers the second pass instead. Across dev MBPP and HumanEval the checks flagged 68 chosen answers, 53 wrong, but picking the next unflagged candidate instead changed nothing: the replacement was wrong too. The verifier knows the answer is wrong; the pool just does not contain a right one.

### What the search changes and sketches added

- Oracle (some candidate passes the hidden tests) on dev MBPP: 78/148 with freeze-1's search and retrieval, 82 with sketches. Sketches found the real answer for next smallest palindrome, dictionary depth, flattening a nested list and HumanEval's max element; the other sketch passes were coincidences.
- The second pass, on the 52 dev MBPP tasks whose first answer was flagged, raised the oracle from 20 to 25. Real fixes: length of the longest word (`max(len(x) for x in arg0)`), number of divisors, "word containing z"; two were coincidences. On 16 flagged HumanEval tasks it found nothing new.
- On the generated tasks the fresh probes matter most: freeze-1's search could not produce `sum(1 for x in arg0 if x > 6)` for "count the numbers greater than 6", because reordering probes made it look constant.

### Ranking: learned verifier against the freeze-1 score

| data | freeze-1 score | verifier ranker | oracle |
|---|---:|---:|---:|
| MBPP training tasks, 5-fold CV (473) | 176 | 180 | 261 |
| dev MBPP pools (141 with candidates) | 55 | 54 | 82 |
| dev HumanEval pools | 17 | 17 | 20 |
| generated tasks, 9 held-out families (107), ranker fitted on the other families | 23 | **35** | 46 |

On MBPP the learned ranker is level with the freeze-1 score (whose weights were fitted on dev, which favours it there). On generated tasks, where sketches and multi-statement programs matter and there are 1-3 examples, it carries over to families it never saw: +12 of 107.

### What self-training added

| | oracle | top-1 |
|---|---:|---:|
| held-out families, round 0 | 46/107 | 23 |
| held-out families, round 1 (learned prior + TD costs + TD sketch order) | 48/107 | 24 |
| held-out families, round 1 + verifier ranker | 48/107 | 35 |
| 85 MBPP training tasks, round 0 | 46 | 29 |
| 85 MBPP training tasks, round 1 (leave-one-out) | 47 | 29 |

Round 0 verified programs for 275 of 528 training tasks. The differential check threw out 79 MBPP search programs that passed all three asserts but disagreed with the reference on generated inputs, which shows how loose MBPP's tests are. One round of self-training moved held-out results by one or two tasks, within noise, and cut search CPU on the MBPP tasks by 11%. Only one round was run: at a load average near 50 on 4 cores, each round of pools took hours.

### What failed or did not help

- **Reranking on MBPP.** With one example and three hidden asserts, many "correct" candidates are coincidences themselves, and the right program is usually missing. Property predictions from words are uncertain (p >= 0.9 holds only 92% of the time), so they cannot be hard filters.
- **The verifier as a hard filter inside the search** (accept only programs that fit predicted properties at p >= 0.9): no change on 22 test tasks; the property predictions are rarely that confident.
- **Skipping the cheap phase when a higher-order form is likely**: the word prior rarely predicts higher-order forms, because MBPP references are written as loops. Self-training was meant to fix this; one round did not.
- **Dev MBPP went down**, from 60/148 at freeze-1 to 56/148 (first choice alone 54; the second pass adds 2). The final search with the freeze-1 score already scored 55: fresh probes change which of several equivalent programs is kept and how it ranks, and the learned ranker did not win that back on dev. Held-out MBPP went up by one, so both changes are within noise; we do not claim an improvement on MBPP.
- **ICL library**: only 5 dev tasks fit its input shape (numbers in, a number out, at least three examples); one gave an exact fit (sum to n). With three or four points, polynomial fits often pass leave-one-out by accident, so only exact fits are used.
- **GPU**: no checking step fits it. The candidates are arbitrary Python over strings, lists and dicts, run in a sandbox; the TD and ranker fits take seconds on the CPU.
- **Compute**: 4 cores at a load average of 45-57 throughout. We got about one core. That limited self-training to one round on 253 generated and 473 MBPP tasks, not the thousands planned.

### Round 2 files

`gen.py` input generator · `behave_run.py`, `verify.py` behaviour, properties, clusters · `specs.py`, `spec_lr.py` property prediction · `rank.py`, `rank_fit.py`, `verifier_precision.py` ranker and check statistics · `smt.py` z3 checks · `sketch.py` statement sketches · `fit.py` property-fitting and coincidence-shape search control · `icl_fit.py` ICL library bridge · `synth_tasks.py` generated tasks · `pool.py`, `merge_pools.py` candidate pools · `learn.py`, `td.py`, `selftrain.py`, `round1.sh` self-training · `solve2.py`, `run_eval2.py`, `dev_final.py` round-2 solver and evaluation · `data/spec_mined.jsonl`, `data/synth_tasks.jsonl`, `data/rank_weights.json`, `data/learned_docs_r1.jsonl`, `data/td_values_r1.json`, `data/op_costs_r1.json` learned data. Pools and behaviour caches are in `results/pools/` (not committed).

Reproduce the held-out run: `.venv/bin/python run_eval2.py mbpp heldout OUT.jsonl --budget 10 --sketch 4 --second` (the venv adds z3 and numpy; with the system python those two checks are skipped).

## Round 1 results (code-freeze-1)


pass@1 means the first and only answer passes all of the benchmark's hidden tests. Abstaining counts as a failure.

| | MBPP dev | MBPP held-out | HumanEval dev | HumanEval held-out |
|---|---:|---:|---:|---:|
| PenLogic-Code | 60/148 (40.5%) | **32/109 (29.4%)** | 17/90 (18.9%) | **10/74 (13.5%)** |
| abstained | 16 | 11 | 40 | 32 |
| same code, retrieval off | — | 27/109 (24.8%) | — | 8/74 (10.8%) |

The dev numbers are optimistic. We built the system while looking at dev failures, and we fitted the source-selection weights on dev. The held-out numbers are the honest ones. The system was frozen in commit `177248f` before held-out was scored once. The retrieval-off rows reuse that frozen code; they were run after scoring and changed nothing.

### Comparison with Qwen3.5-0.8B

We started a full Qwen3.5-0.8B baseline on the GPU, but stopped after 88 of the 183 held-out prompts. The GPU is shared with other work, and the project then decided not to run neural models for benchmark scores at all. The outputs we kept are graded in the same sandbox (`results/qwen-graded.jsonl`).

| Held-out tasks with a Qwen output | Qwen3.5-0.8B | PenLogic-Code | both solved | only PenLogic-Code |
|---|---:|---:|---:|---:|
| MBPP (85 of 109) | 29/85 (34.1%) | 27/85 (31.8%) | 14 | 13 |
| HumanEval (3 of 74) | 3/3 | 3/3 | 3 | 0 |

Read this with care. Generation ran shortest prompt first, so the covered tasks are the ones with the shortest prompts, which tend to be easier. The HumanEval subset is too small to mean anything. The two systems solve quite different tasks: only 14 of the MBPP tasks are solved by both.

Qwen's model card does not report HumanEval or MBPP. The only published numbers we found are third-party: 31.7% on HumanEval and 28.4% on MBPP (sanitized, all 427 tasks), using a 4-bit llama.cpp build, temperature 0.2, averaged over three runs, with the author's own harness ([Dev.to, March 2026](https://dev.to/alanwest/qwen-35-small-four-models-zero-api-cost-a-quick-benchmark-50f7)). Those settings differ from ours, so treat them as a rough guide. On that basis PenLogic-Code is about level with Qwen3.5-0.8B on MBPP and well behind it on HumanEval.

### Where the held-out solutions came from

| Source | MBPP held-out | HumanEval held-out |
|---|---:|---:|
| General search over expressions | 14 | 5 |
| Retrieved function, used as is | 13 | 4 |
| Retrieved function with one or two numbers changed ("template") | 4 | 0 |
| Function from the stdlib/site-packages index | 1 | 1 |
| **Total** | **32** | **10** |

About half of the result comes from the retrieval indexes and half from general search. With retrieval switched off, search alone solves 27 MBPP and 8 HumanEval held-out tasks, so retrieval adds 5 and 2. That is less than the table suggests, because search would have found some of the retrieved answers too. Five of the MBPP held-out solutions came from dev-split reference solutions in the corpus. For example, a dev task about decagonal numbers gave the octagonal formula after two numbers were changed. The protocol allows this, since dev data is training data for the frozen system.

## How it works

1. **Read the prompt.** `tasks.py` parses the signature and pulls input/output examples out of the docstring (`>>>` lines, `f(x) ==> y`, `For x = 1 the output should be 2`, `Input: … Output: …`). For MBPP the prompt is the task text plus the first `assert` from `test_list`. The other asserts stay hidden.
2. **Search** (`synth.py`). Bottom-up enumeration of Python expressions over about 150 building blocks: arithmetic, comparisons, string and list methods, `sorted`, `set`, `collections.Counter`, `itertools`, slicing and so on. Every candidate is run on the examples. Candidates with identical outputs are merged, keeping the cheapest. Lambda bodies are enumerated over list elements, so the search also builds maps, filters, sums, counts, `any`/`all`, `sorted(key=...)`, `max(key=...)` and joins, nested two deep. It also runs each candidate on perturbed copies of the inputs and rejects candidates whose output never changes.
3. **Word prior** (`prior.py`). A naive-Bayes table, fitted on the MBPP training splits and the dev references, estimates which operations a description asks for ("vowels" → `'aeiou'`, "sort" → `sorted`). Likely operations get cheaper in the search. Programs that miss a strongly signalled operation rank lower.
4. **Recurrences** (`recur.py`). For integer sequences it tries small linear recurrences such as Fibonacci-like rules.
5. **Retrieval** (`retrieve.py`). BM25 over three indexes: solutions from the MBPP train/validation/prompt splits plus dev references; 986 self-contained functions mined from CPython's stdlib and a local site-packages folder; and stdlib callables such as `math.gcd`. A hit is renamed to the target function. For the closest corpus hits it also tries changing one or two numeric constants. Only candidates that pass the prompt's examples, run in the sandbox, are kept.
6. **Choose.** A linear score picks one candidate across sources (`solve.WEIGHTS`, fitted on dev with `select_fit.py`). If nothing passes the examples, it abstains.

Each task gets a fixed CPU-time budget of 10 seconds for search, so results do not depend on machine load.

## What it can and cannot write

It can write one-line functions when the examples pin the behaviour down: `sorted(set(l))`, `tuple(x ^ y for x, y in zip(a, b))`, `dict(collections.Counter(...))`, `''.join(x for x in s if x not in t)`, Fibonacci-style recurrences, and closed-form formulas such as `n * (3 * n - 2)` when a similar task is in the corpus.

It cannot write programs that need several statements, state, nested loops with early exits, string parsing with many rules, or anything whose behaviour is described only in words. Most HumanEval tasks are like that, which is why it abstains on 32 of 74.

A single MBPP example rarely fixes the behaviour. Many wrong answers fit it by coincidence, for example `sorted(m)` instead of sorting rows by their sum. Yes/no tasks are the worst: any predicate that returns `True` on the one example fits.

## Reading Qwen's weights (exploratory, not in the scored system)

`embed_prior.py` reads only the token-embedding matrix of Qwen3.5-0.8B (no forward pass). Qwen ties input and output embeddings, so this is also the unembedding. For each description word it takes the cosine with the embedding of each operation's Python spelling (`" sorted"`, `" upper"`, `" %"` and so on). The matrix does carry this knowledge: "uppercase" lands nearest `capitalize` and `upper`, "average" nearest `mean` and `median`, "binary" nearest `bin`, "largest" nearest `max`, "reverse" nearest `[::-1]`. Some links are noise: "palindrome" lands nearest `factorial`.

On dev, we ranked the operations each reference solution uses. The word prior alone scores a mean ROC AUC of 0.875. The embedding table alone scores 0.581. Adding it to the word prior gives 0.883. That is a small gain, and we did not add it to the frozen system, so it does not affect any number above. The table is 1,316 words × 135 operations (`data/embed_prior.json`).

### Larger models: Qwen4-35B-A3B and Muse Glimmer 1.5 30B

`embed_gguf.py` repeats the experiment on two larger local GGUF models. It reads both the input embedding (`token_embd.weight`) and the output matrix (`output.weight`), and dequantizes only the rows it needs plus a fixed sample of 20,000 rows to estimate the shared mean. `run_gguf.sh` runs all four (CPU only).

| Matrix | Embedding table alone | Word prior + embedding |
|---|---:|---:|
| Word prior alone (no model) | — | 0.875 |
| Qwen3.5-0.8B, tied embedding | 0.581 | 0.883 |
| Qwen4-35B-A3B, input embedding | **0.633** | **0.885** |
| Qwen4-35B-A3B, output matrix | 0.626 | 0.884 |
| Muse Glimmer 1.5 30B, input embedding | 0.586 | 0.880 |
| Muse Glimmer 1.5 30B, output matrix | 0.611 | 0.883 |

The larger models give cleaner links on their own. Qwen4's input embedding is the best single table. Glimmer's output matrix is much cleaner than its input embedding: there "lowercase" goes to `lower`, "reverse" to `[::-1]` and "binary" to `bin`, while its input embedding mostly gives noise. But the gain on top of the word prior stays small, between +0.005 and +0.010 AUC, and the differences between models are within noise on 231 dev tasks. The word prior mined from about 700 solved tasks already captures most of what these tables add. None of these tables is part of the scored system.

### Inside Qwen4-35B-A3B: experts and attention heads (negative result)

`deep_qwen4.py` looks past the embeddings, still reading weights only on the CPU. (a) In each of the 41 layers it picks the 6 of 256 experts whose router most prefers Python tokens over plain English words. It runs each expert's MLP on every description word's embedding, weights the result by the router probability and reads it through `output.weight` onto the operations. (b) For the 11 full-attention layers it builds each head's OV circuit and scores heads, without task labels, on two things: whether `(`, `[` and `{` map to their own closers, and how much of a description word's output lands on Python tokens.

| Table | Alone | Word prior + table |
|---|---:|---:|
| Word prior alone | — | 0.875 |
| Code experts (246 experts) | 0.502 | 0.873 |
| Top 8 Python-output heads | 0.552 | 0.874 |
| Both | 0.527 | 0.872 |

These circuits carry no usable word-to-operation signal when read this way. The tables are at chance and slightly hurt the prior. Only 4 of 176 heads map all three openers to their own closer, which is about what chance gives (176/27 ≈ 6.5). The router scores do single out code-preferring experts (z up to 6.4; layer 36 expert 170, layer 1 expert 210). But the words that trigger them and the operations they promote look random ("polygon", "english" → `title`, `floor`). The likely reason is the method, not the model. Experts and heads act on the residual stream after earlier layers have mixed context into it, and this model also mixes four residual streams through hyper-connections. A single word's raw embedding is far from what these components see, so reading them this way misses what they compute. Notes per expert and head are in `results/deep-qwen4-notes.json`.

## Size

The run-time system needs this much code and data:

| Part | Bytes | xz -9 |
|---|---:|---:|
| Code (10 Python files, about 2,900 lines) | 94,786 | 24,072 |
| Corpus: MBPP train/validation/prompt solutions | 279,362 | 52,604 |
| Dev reference solutions (read from the benchmark files) | 126,793 | 27,936 |
| Library index: 986 functions from stdlib and site-packages | 932,839 | 153,628 |
| **Total** | **1,433,780** | **258,240** |

It needs only CPython 3.12 and its standard library at run time. The stdlib callable index is built from the installed Python, so it adds no data. The library index is the largest part and was the chosen source for 2 of the 42 held-out solutions. Dropping it would shrink the system to about 100 KB compressed.

## Contamination check

`build_index.py` checks the mined library functions against every HumanEval and MBPP task. Five share a name with a benchmark function (`unique`, `add`, `next_power_of_2`, `find`, `all_unique`); none is a copy of a benchmark solution. Ten share an eight-word phrase with a benchmark description. We removed those ten, including `next_power_of_2`, to be safe. The full list is in `data/contamination.txt`.

The MBPP train, validation and prompt splits are disjoint from the sanitized test split by task ID. By word overlap, 10 of 109 held-out MBPP tasks have a description with Jaccard similarity of at least 0.6 to some training description, and no HumanEval task does (`overlap.py`). MBPP has known near-duplicates. That is part of why retrieval works on MBPP and not on HumanEval.

## Protocol

- **Data.** HumanEval from `openai/openai_humaneval` at revision `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`. MBPP sanitized test and the full train/validation/prompt splits from `google-research-datasets/mbpp` at revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`. SHA-256 sums are in `data/SHA256SUMS`.
- **Split.** A task is dev if the SHA-256 of `"{benchmark}/{task_id}"` read as an integer (first 8 hex digits) is even. HumanEval: 90 dev, 74 held-out. MBPP: 148 dev, 109 held-out.
- **Grading.** Hidden tests run with `python3.12 -I` in a fresh temp directory under `unshare -rn` (no network), with CPU, memory and file-size limits and a 15-second timeout. All 421 reference solutions pass their own tests in this sandbox.
- **Qwen3.5-0.8B outputs.** Local checkpoint `Qwen/Qwen3.5-0.8B` at revision `2fc06364715b967f1860aea9cf38778875588b17`, bf16, transformers 5.27, on the GPU. Chat template with thinking disabled, greedy decoding, at most 512 new tokens. HumanEval prompt: "Complete the following Python function…" with the original prompt in a code block. MBPP prompt: the task text, then "Your code should pass this test:" and the same first assert our system saw. The first ```` ```python ```` block is the answer. 88 held-out prompts were generated before the run was stopped.

## Reproduce

```sh
# data (public, no login)
cd data
curl -sL -o humaneval.parquet https://huggingface.co/datasets/openai/openai_humaneval/resolve/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544/openai_humaneval/test-00000-of-00001.parquet
curl -sL -o mbpp_sanitized_test.parquet https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/sanitized/test-00000-of-00001.parquet
for s in train validation prompt; do curl -sL -o mbpp_full_$s.parquet https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/full/$s-00000-of-00001.parquet; done
sha256sum -c SHA256SUMS
cd ..
# the .jsonl files in data/ are these parquet files converted row by row (see git history)

python3.12 build_index.py                      # library index + contamination report
python3.12 run_eval.py mbpp heldout results/heldout-mbpp.jsonl --budget 10 --workers 1
python3.12 run_eval.py humaneval heldout results/heldout-humaneval.jsonl --budget 10 --workers 1
python3.12 report.py

# grade the saved Qwen outputs (no model run)
python3.12 qwen_baseline.py grade results/qwen-gen.jsonl results/qwen-graded.jsonl
```

Dev tuning: `run_eval.py BENCH dev OUT --dump` grades every candidate (dev only; the script refuses `--dump` on held-out), and `select_fit.py` fits the selection weights from those dumps.

## Files

`tasks.py` loading, splitting, example parsing · `synth.py` expression search · `solve.py` pipeline and selection · `prior.py` word prior · `retrieve.py`, `build_index.py` retrieval · `recur.py` recurrences · `checks.py` input perturbation · `sandbox.py`, `check_many.py`, `probe_run.py` sandboxed execution · `run_eval.py`, `select_fit.py`, `report.py`, `overlap.py`, `size_report.py` evaluation · `qwen_baseline.py` baseline · `embed_prior.py`, `embed_gguf.py`, `run_gguf.sh`, `deep_qwen4.py`, `run_deep.sh` weight-reading experiments · `results/` all outputs.
