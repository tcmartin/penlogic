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

## 6. Scoreboard (unified-blind; score = right − 2 × wrong)

| System | Dev (242) | Test (240, once per freeze) |
|---|---|---|
| unified-a (bb2d880; pictures broken under -S) | 43 / 47 / 152 = −51 | 44 / 41 / 155 = −38 (the baseline; recorded −32 with 2 false matches) |
| unified-a2 (40bc8f7; pictures fixed) | 71 / 19 / 152 = +33 | not scored (next freeze) |
