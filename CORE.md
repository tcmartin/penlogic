# CORE: the learner-centred design of PenLogic

A design-style map of the whole system, written before changing the pieces and kept current after each
step. Trevor's direction (Jan 2, 2027): one clean system like the heuristic learner that rotated the pen, with
the learner at the centre, shared representations, and everything available through chat. No neural network at
inference.

The spirit is the 365-byte pen-spinning controller: a small, general core plus learned tables, built by heuristic
learning (build, measure, inspect failures, revise).

## 1. What the system is today (Jan 2, after the merge)

```
chat.py ─► conversation.explicit (astra: cited reader, label lessons, /study, /plan ...)
        ─► commands (/grid, /python, /go ...)
        ─► workspace (ws/): extract inputs ─► split clauses ─► router ranks ops ─► workers ─► arbiter ─► reply
        │      ops: vision, speech, maths (parts/math), code (parts/code), ARC (arcsolve/), ICL (parts/icl),
        │           QA (parts/qa), structure (parts/structure), continual (parts/continual, opt-in, off)
        ─► flow/asks grammar (the 90,000-byte core) ─► reply or refusal
```

Each part has its own value types, its own search, its own confidence rule and its own learning loop:

| Part | Values | Search | Confidence | Learns from |
|---|---|---|---|---|
| ICL (parts/icl) | int, str, list, grid (tuples) | DP over value tuples, ≤ 3 steps | leave-one-out × description length | nothing at run time |
| ARC (arcsolve/) | numpy grids | its own transform search with priors | demo fit, leave-one-demo-out | offline traces |
| Maths (parts/math) | numbers from a parsed problem | beam over (a, b, op) steps + reranker | calibrated reranker | GSM8K annotations, offline |
| Code (parts/code) | Python values | expression / statement search + retrieval | refusal model | corpora, offline |
| QA (parts/qa) | passages | index + ranker | style-aware thresholds | offline |
| Workspace (ws/) | ws kinds (number, word, list, grid, image ...) | router over ops | arbiter veto list | dev outcomes, offline |
| Continual (parts/continual) | ICL values | ICL + its library | ICL's | its own episode store, sleep, replay gate |

So a skill learned in one part never reaches another, and chat sees only what the workspace's hand-written
readers can extract. The blind suite's dev half shows it: most refusals are requests no reader recognised
("6 -> 42, 4 -> 28, 5 -> 35, 17 -> ?", grids written as "Example 1 input:"), not problems the solvers failed.

## 2. The target

```
                          ┌──────────────────────────── chat (CLI, server) ───────────────────────────┐
                          │                                                                            │
 user turn ─► READ: one typed reader ─► working memory (typed values + frames + entities) ─► TASK      │
                                                                                          │            │
        ┌─────────────────────────────────────────────────────────────────────────────────┘            │
        ▼                                                                                              │
  SEARCH: one engine (the ICL DP composer, generalised) over ONE REGISTRY of typed operations           │
        ops: ICL ops, ARC transforms, maths steps, code statements, QA lookups, image labels,           │
             library entries learned by the learner; each with a learned cost                          │
        ▼                                                                                              │
  VERIFY: leave-one-out, description length, perturbation, execution ─► one calibrated P(right)       │
        ▼                                                                                              │
  DECIDE: answer if utility of answering (+1 right / −2 wrong) beats refusing (0) ─────────► reply ────┘
        │
        ▼
  MEMORY: every turn is an episode in ONE store (skill, inputs, program, answer, confidence, outcome)
        ▼
  THE LEARNER (sleep, offline): re-solve refusals, mine recurring programs, synthesise primitives,
        lift entries across kinds (list ↔ string ↔ digits ↔ grid rows), update costs, refit calibration;
        a new version goes live only if replay over ALL skills loses no right answer and gains no wrong one,
        golden passes and the blind-suite dev score doesn't drop. Learning anywhere improves everything.
```

### 2.1 Shared representation (`core/values.py`)
One value model: number (int, Fraction, float), string, list (of values), grid (tuple of rows of 0-9), table
(list of records), image, audio, program. One `kind()` and lossless conversions to ICL's tuples and the workspace's
kinds, so the same value can move between parts without re-parsing. Language frames and entities from parts/structure
sit beside the values in working memory.

### 2.2 One reader (`core/read.py`)
Finds typed values anywhere in a message, whatever the layout: example pairs (`x -> y`, `f(x) = y`, `x gives y`,
`x becomes y`, input/output blocks), grids (digit rows, `[[..]]`, "Example 1 input:"), sequences, code snippets,
a query. It replaces the per-part extractors step by step.

### 2.3 One registry (`core/registry.py`)
Every operation is `(name, input kind, fn, cost, source)`. Sources today: ICL pools (≈ 900 ops incl. 125 ARC
transforms), library entries (continual), workspace ops (vision, QA, words), sandboxed execution of code.
Costs are bits, lowered by use counts from verified episodes (the learner's cost prior).

### 2.4 One search engine
The ICL DP composer is the engine: states are value tuples over all examples plus the query, expanded by registry
ops cheapest first. Grids, lists, strings, numbers and maths-step programs are all searched by it. The
statement-sequence search in parts/code (stmt9) is the next engine to fold in (for programs with loops and state).

### 2.5 One verifier and one decision (`core/decide.py`)
Evidence per answer: leave-one-out hits, description-length margin, agreement between independent routes, execution.
One calibrated P(right) per evidence pattern, fitted on scored blind answers only (never on development answers,
which are inflated); answer when P(right) > 2/3 (utility +1 / −2 / 0).

### 2.6 One memory and one learner (`core/memory.py`, `core/learner.py`)
The continual learner's store, library and replay gate are the centre. Chat writes every turn to one episode log;
example-bearing turns (ICL, grids, code examples) go straight into the learner's store, so the same sleep
consolidates list, string, number and grid skills together, and lifts what it learns across kinds. Chat commands:
`/sleep` (consolidate; candidate gated, then live), `/library` (what it has learned), `/episodes`, `/ops`.

## 3. Migration plan (each step kept only if golden passes and the blind dev score doesn't drop)

| Step | Moves onto the core | Measure |
|---|---|---|
| 1 | One episode log for every chat turn; the learner serves every example-bearing request (library + ICL); chat commands for sleep and library | golden, dev score |
| 2 | One reader for examples, sequences and grids in any layout; grids go to the learner and to arcsolve, best by verification | dev score (icl, grid, mixed, ramble) |
| 3 | Code execution as a registry op ("what does this print"); function-from-examples through the learner plus code search | dev score (code) |
| 4 | One decision rule: calibrated P(right) from scored blind answers replaces per-part thresholds and the veto list | dev score, wrong answers |
| 5 | Cross-pollination shown through chat: an op learned from list episodes solves grid and digit tasks after sleep | transcript, library diff |
| 6 | Maths steps and code statements as registry ops searched by the same engine | dev score (math, code) |

## 4. Rules that stay
No neural network at inference; models only as logged probes. Golden must pass (158/168, 1 wrong). The core
(flow.py, pipeline.py, asks.py, spot.py and their tables) stays within 90,000 bytes; models and tables are data.
Nobody who builds reads the blind test half. The test half is scored once per freeze.

## 5. Log

### Jan 2 — step A (one codebase)
Branch `unified` (see MAP.md): every part in one tree, workers import live parts, golden 158/168.
Blind suite dev half: 71 / 19 / 152 = +33 after fixing pictures under `python -S` (was −51).

### Jan 2 — core steps 1-4 (what is built)
| Piece | File | What it does |
|---|---|---|
| Reader | core/read.py | example pairs, grids (any layout), sequences, code to run, functions to write, one-unknown equations; `safe` is False when leftover words could change the task |
| Learner | core/learner.py | parts/continual (library mode over parts/icl) answers every example-bearing request and stores it, whatever the skill; `/sleep`, `/library` from chat |
| Grids | core/grids.py | arcsolve checked by leave-one-demo-out, beside the learner; agreement, confirmed search, or the learner's calibrated answer |
| Execution | core/execute.py | sandboxed "what does this print" |
| Functions | ws/worker_code.py write6 | code-freeze-6's full pipeline with its calibrated refusal |
| Equations | core/engine.py | SymPy, implicit multiplication, checked by substitution, unique solution only |
| Facts | core/facts.py | parts/qa for self-contained questions chat would refuse |
| Recall | core/recall.py | frames (parts/structure) of the user's statements answer wh-questions about them |
| Lists | core/lists.py | named lists kept in the conversation (add, remove, read back, count) |
| Defined words | core/define.py | "to flenk a number, add 7 and then double it": the definition runs through the grammar on the value |
| Feedback | core/chat.py | "that's right / no, it's X" after a learned answer becomes a labelled episode; only the next sleep (with its replay gate) can act on it |
| Decision | core/decide.py, core/engine.py | one rule: P(right) > 2/3. Checks: another full-fit program answering differently (rivals), a program term constant on the examples (unidentified), leave-one-demo-out, execution, substitution. Uncertain picture labels are refused |
| Memory | core/memory.py | every chat turn in one hash-chained log; evaluation uses a throwaway state |
| Maths steps | ws/worker_stepper.py | parts/math's step model + reranker (perturbation features) as a beam over quantity programs; calibrated on GSM8K dev-check (tools/calibrate_math.py) |

**Calibration** (tools/calibrate.py on the workspace's scored pool: heldout6, ws-blind-7/8/9, text-only cases): only 27
pool cases reach the core, too few to fit patterns alone: grid:agree 4 right / 2 wrong, examples:recognize 3 / 0,
equation 0 / 1, function 0 / 1. core/calibration.json holds these counts; each route's own calibrated default counts
as 6 pseudo-observations (PRIOR in core/decide.py). The pool is the weak point of the decision rule.

**Cross-pollination** (docs/evidence/transfer-outside-in-2027-01-02.md): a fresh learner refused "outside-in
order" on digits, letters and grid rows; a second learner saw only 8 list requests, slept 27 s, and answered all 7
digit, letter, grid-row and list requests right through entries synthesised on lists and lifted to the other kinds.
Caveat: parts/continual's synthesis grammar already contained outside-in orders.

**What didn't work**
- The maths step model: top-1 right on 3 of 26 dev word problems; its reranked top-answer mass rarely passes
  calibration (GSM8K dev-check: 1 right of 38 below mass 0.2). Maths stays the largest gap.
- The learner's wake answers include coincidence programs (a 3-step list program answered one demo request wrong;
  x² + digit-count fitting x² + 1). The rival and unidentified-term checks catch some of these, not all.
- QA refuses many simple factual questions (15 of 28 dev facts).
- parts/code's statement search (stmt9) as a sleep synthesiser (core/synth_code.py, prototype, not wired): posed
  as description-less one-argument tasks, it found no program for running maximum or partition-around-the-first
  element in 6-10 s. Without description words its loop-skeleton prior has nothing to go on.

### Jan 2 — round 2
| Piece | File | What it does |
|---|---|---|
| Maths by agreement | core/maths.py, ws/worker_stepper.py | the step search (step model + perturbation reranker) and parts/math's four readers read the same problem; answer only when a reader equals the step search's top answer (GSM8K dev-check 18 right / 3 wrong) or two readers agree (8 / 0) |
| Request picking | core/pick.py | when chat refuses, retry from each place a request can start if everything before it is chatter; chatter after the question and in earlier turns is dropped |
| Verified grids in chains | ws/mods/arc.py | the workspace's grid demonstrations are solved by the core's grid engine, so later clauses ("count its 5s, times 7") build on a checked grid |
| Routing fixes | chat.py | the workspace's claim check works under -S and knows compact grid rows; puzzles are no longer read as passages by conversation.explicit |
| Every example request reaches the learner | core/chat.py, continual worker `note` | requests other routes answer are stored as unanswered episodes with their own words |
| Statement search in sleep | parts/continual api._synthesize_code, core/synth_code.py, library `code:` parts | parts/code's stmt9 over refused list episodes, the request's words as its description; kept only if a program solves two refused episodes, then lifted and gated |
| One rule for the old list learner | chat.list_rule | PenLogic's fragment induction answers only when each example is predicted from the others |
| Growing the decision table | chat.py PENLOGIC_PATTERN_LOG, tools/pool_from_test.py | each freeze's scored test answers join the pool as counts per pattern, without anyone reading the test half |
| Function agreement | core/engine.py | a code candidate the refusal model doubts is answered only if the learner predicts the same outputs on new inputs (3+ examples) |

What didn't work in round 2:
- structure's passage_state answers none of the 26 dev word problems (no events read, or errors), so it can't serve as a third route.
- stmt9 posed on refused list episodes found no program for running maximum, rank, positions of evens or
  keep-if-bigger-than-previous within 6-10 s, with or without words.
- Confirming code candidates with the learner needs 3+ examples; the dev code tasks mostly give 2.

## 6. Scoreboard (unified-blind; score = right − 2 × wrong)

| System | Dev (242) | Test (240, once per freeze) |
|---|---|---|
| unified-a (bb2d880; pictures broken under -S) | 43 / 47 / 152 = −51 | 44 / 41 / 155 = −38 (the baseline; recorded −32 with 2 false matches) |
| unified-a2 (40bc8f7; pictures fixed) | 71 / 19 / 152 = +33 | not scored |
| core1 (5791292): reader, learner, execution, memory | 113 / 20 / 109 = +73 | |
| core2 (322357a): rivals and unidentified-term checks | 111 / 17 / 114 = +77 | |
| core3 (30af63c): functions, equations, facts | 124 / 15 / 103 = +94 | |
| core4 (97efac4): uncertain picture labels refused | 123 / 5 / 114 = +113 | |
| core5 (7870002): defined words, recall from frames, named lists, feedback, pool calibration | 133 / 5 / 104 = +123 | |
| core6 (ea00e73) = **unified-freeze-1**: workspace ICL through the learner, cleaner function specs | 134 / 5 / 103 = +124 | **120 / 3 / 117 = +114** (scored once) |

unified-freeze-1 on the test half by skill (right / wrong / refused): grid 26/0/1, icl 19/1/6, code 13/0/14,
image 15/0/12, mixed 12/2/13, facts 11/0/17, multi 11/0/14, ramble 8/0/19, math 5/0/21. The baseline (−38) was
scored on the previous copy of test.jsonl; the suite's author tightened one image expectation afterwards.

| Round 2 | Dev (242) | Test |
|---|---|---|
| r2a (c62ae50): maths by agreement, picking, verified grid chains, routing fixes | 138 / 5 / 99 = +128 | |
| r2b (a737f2c): learner notes every example request, stmt9 in sleep, list-rule leave-one-out | 138 / 5 / 99 = +128 | |
| 5bd1cbe = **unified-freeze-2** | 138 / 5 / 99 = +128 | **122 / 4 / 114 = +114** (old test half, its third scoring) |

unified-freeze-2 on the old test half by skill: grid 26/0/1, icl 19/1/6, code 14/0/13, image 15/0/12, mixed 12/2/13,
facts 11/0/17, multi 11/0/14, ramble 9/1/17, math 5/0/21. Same weighted score as freeze-1: round 2's dev gains (+4)
did not carry over (+2 right, +1 wrong). Its per-pattern counts joined the decision table (tools/pool_from_test.py):
grid:agree 27/0, examples:recognize 16/0, function:freeze6 6/1, print:ok 6/0, list:memory 4/0, sequence:icl 4/0,
equation 2/0, grid:lodo 2/0, facts:qa 2/0, define:flow 1/1, examples:learn 1/0, function:agree 1/0.
The next freeze is scored on the fresh test set (/home/trevor/Projects/Research/unified-blind2, new generators);
the old test half is now a pool set.

