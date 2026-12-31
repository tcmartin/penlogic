# Workspace map: one typed workspace over all the no-neural parts

Branch `workspace` (from `main`). This is the concrete interface for section 3 of
`nonneural-lm/SYSTEM-MAP.md`. Update this file whenever an operation, a value kind or the
router changes. Read it before adding a module.

## 1. The picture

```
request text + attachments
   │
   ├─► extractors ─► input values (image, audio, grid demos, list/code examples, word problem, expression)
   │
   ├─► clauses (flow.split_clauses)
   │      │
   │      └─► each clause: router ranks candidate operations ─► executor binds typed inputs ─► value
   │             candidates = workspace ops (vision, speech, maths, code, ARC, words)
   │                          + "flow" (the PenLogic value grammar, which handles memory, stories,
   │                            lists, dates, logic, letters, arithmetic, references)
   │             nested noun phrases ("the letters in the class name of this image") resolve
   │             inside flow.py's grammar, which calls back into the workspace for phrases it
   │             does not know (WFlow.np)
   │
   └─► history of values (shared with flow's `hist`, so "it", "that number", "the result" work
       across modules) ─► final answer text
```

## 2. Value kinds (`ws/values.py`)

| Kind | Python data | Produced by | Consumed by |
|---|---|---|---|
| number | int or float | maths, speech digit, counts, flow arithmetic | flow arithmetic, words, parity |
| word | str | vision class name, colour names, flow word ops, number→words | letters, vowels, reverse, synonyms |
| list | list of numbers or words | list rules, code runs, image colour lists | flow list ops, code |
| date | datetime.date | flow dates | flow dates |
| grid | tuple of tuples of ints 0–9 | extractor, ARC op | ARC op, grid facts (size, cells of a colour, colours) |
| image | `Image(raw bytes, path)` | attachment | vision ops |
| audio | `Audio(raw bytes, path)` | attachment | speech op |
| objects | list of `{colour, area, bbox}` | image facts | counts, colour lists |
| examples | list of (input, output) pairs | extractor | code synthesis, ARC, list rule |
| problem | str (word problem or expression text) | extractor | maths ops |
| program | `Program(code, name, source)` | code synthesis | run program on a value |

Every value in the workspace is a `V(kind, data, src)` where `src` names the op that made it.
Flow's history holds the plain Python data, so the existing grammar keeps working unchanged.

## 3. How a module registers an operation (`ws/registry.py`)

```python
@op("vision.classify", ins=("image",), out="word",
    cues="class label name kind object what picture photo image show")
def classify(ws, image): ...
```

* `ins` is the typed signature. The executor binds each input from (a) the phrase's own
  argument, resolved recursively, or (b) the newest workspace value of that kind.
* `out` is the kind it returns, so callers that need a number skip ops that make a word.
* `cues` are the op's seed words. They are only the starting router weights; the learned table
  adds to them.
* An op raises `Fail` (from flow.py) when it cannot answer. Failure is normal: the executor then
  tries the next candidate. A module never guesses when its own check fails.

Modules register in `ws/mods/`:

| Module | File | Operations |
|---|---|---|
| PenLogic grammar | `ws/mods/flow_mod.py` | `flow.clause` (the whole flow.py clause grammar, as one candidate) |
| Vision | `ws/mods/vision.py` | `vision.classify` image→word (photo.npz ridge classifier, Imagenette classes); `vision.objects` image→objects; `vision.count` image→number; `vision.count_colour` image,colour→number; `vision.colours` image→list; `vision.main_colour` image→word |
| Speech | `ws/mods/speech.py` | `speech.digit` audio→number (spoken.npz) |
| Maths | `ws/mods/maths.py` | `math.word_problem` problem→number (penlogic-math gsm_solver, frozen 011a4e7); `math.expression` problem→number (mathsolve handlers, frozen, then SymPy evaluation); `math.equation` problem→number |
| Code | `ws/mods/code.py` | `code.write` examples→program (penlogic-code search+retrieval, frozen 177248f); `code.run` program,value→value |
| ARC | `ws/mods/arc.py` | `arc.solve` grid demos,grid→grid (arcsolve at tag arc-freeze-1); `grid.count_colour`, `grid.size`, `grid.colours`, `grid.cells` |
| Words | `ws/mods/words.py` | `word.letters`, `word.vowels`, `word.in_words` (thin, typed copies of flow's unary rules, so the router can reach them from any producer) |

The maths and code solvers run in their own worker processes (`ws/workers.py`): their module
names clash with PenLogic's (`solve.py`, `grade.py`), they need SymPy, and a worker can be killed
on a timeout. Each worker checks at start that the solver files are unchanged since the freeze
commit and reports it if not.

## 4. From request to plan (`ws/plan.py`)

1. **Extract** input values with registered extractors: attachments, grids written as rows of
   digits or JSON, `input -> output` example pairs (lists, numbers, words, grids), a word problem
   (a sentence with two or more numbers that ends in a question), an arithmetic expression or an
   equation.
2. **Split** the remaining instruction into clauses with `flow.split_clauses`.
3. **Route** each clause. The router scores every registered op plus `flow.clause` on the
   clause's words and on which input kinds are present. Candidates whose input kinds cannot be
   bound are dropped (typed-signature matching).
4. **Execute** in score order; the first candidate that returns a value wins and the value goes
   on the history. If a clause has no working candidate, the whole request is refused (same rule
   as flow.py: answer only what was fully understood).
5. **Nested phrases**: flow.py's noun-phrase grammar is subclassed (`WFlow.np`). For a phrase
   flow does not know, the workspace tries `HEAD (of|in|for|from) ARG`: ARG resolves recursively
   to a typed value, and the router picks the op whose cues fit HEAD and whose input kind fits
   ARG. Bare references to inputs ("the image", "this picture", "the grid", "the recording",
   "the problem") resolve to the extracted value.
6. **Answer**: the final value is shown with flow's `show`; grids as rows of digits.

## 5. The router (`ws/router.py`)

Score of op `o` for clause words `W` and present kinds `K`:

`score(o) = seed(o, W) + Σ_{w ∈ W} learned[w, o] + kind_bonus(o, K)`

* `seed` = number of the op's cue words in the clause (version 0, typed-signature matching
  plus cues).
* `learned[w, o]` = log-odds from counts of how often choosing `o` for a clause containing `w`
  led to a right final answer on dev (`ws/router_table.json`). Dev training tries alternative
  routings when the greedy one fails (one decision changed at a time), so the table learns which
  choice fixes a case, not only which choice was made.
* The table only accumulates counts (no forgetting); halving can be applied when it grows.

The held-out comparison runs the same plans with `learned = 0` and with the learned table.

## 6. Tests

* `ws/cases.py`: cross-module questions (each needs two or more modules) and single-module
  regression checks. Split dev/held-out by `sha256(id) % 2`. Development looks at dev only.
* `ws/eval.py`: `python3 ws/eval.py dev` / `heldout` / `regress`; strict scorer: a refusal never
  passes.
* `golden.py` must still pass on this branch.

## 7. Gaps known at the start

* The byte LM is not wired yet (planned use: rank candidate parses and paraphrases).
* The maths solver is weak on word problems (GSM8K 2.1%); cross-module scores that depend on it
  will show that.
* The vision classifier in this repo is the 70% hand-feature model (photo.npz), not the 80% one in
  nonneural-visual; facts questions use synthetic shape images where ground truth is exact.
