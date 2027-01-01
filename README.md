# PenLogic-Code

PenLogic-Code writes Python functions from a task description. It uses no neural network. It combines search over small Python expressions, retrieval of existing code, and a few word statistics. We tested it on HumanEval and MBPP and compared it with Qwen3.5-0.8B on the same held-out tasks.

**Round 2 (tag `code-freeze-2`, below):** verification, statement sketches and self-training were added; held-out MBPP rose from 32/109 to 33/109 and HumanEval from 10/74 to 11/74.

**Round 1 short answer:** on held-out tasks it solved 29% of MBPP (32/109) and 14% of HumanEval (10/74). On the 85 held-out MBPP tasks where we have Qwen3.5-0.8B outputs, the two are close: Qwen 29/85, PenLogic-Code 27/85. On HumanEval it is clearly weaker; a published third-party figure puts Qwen3.5-0.8B at about 32% there.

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
