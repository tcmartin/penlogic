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

## 2. Value kinds (`ws/core.py`)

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

As built: values are plain Python data in flow.py's history (`int`, `float`, `str`, `list`, `date`),
plus marker classes in `ws/core.py` for the kinds flow does not know (`Image`, `Audio`, `Grid`,
`Program`). `kind_of(v)` maps a value to its kind. Extracted inputs sit in `Workspace.inputs`
(`image`, `audio`, `grid_demos` + `grid`, `examples`, `problem`). Because flow's word and list rules
check types, they refuse an image or a grid instead of misreading it.

## 3. How a module registers an operation (`ws/core.py`)

```python
@op("vision.count", ins=("image",), out="number",
    cues="many count number shapes objects circles squares triangles picture image red green ...")
def count(ws, phrase): ...      # returns a value, None (not mine) or raises Fail (mine, but it failed)
```

* `ins` is the typed signature: the op is a candidate only if every input kind can be bound now
  (from the extracted inputs or a value already on the history). `"text"` is always bound.
* `out` is the kind it returns; a phrase that asks for a number ("how many", "the number of")
  skips ops that make a word or a grid.
* `cues` are seed words for the router (section 5).
* An op reads its own arguments out of the phrase and resolves sub-phrases with `ws.sub(...)`,
  which goes back through the whole grammar. That is how "run it on the class name of the
  picture" calls vision from inside code.

Operations as built (`ws/mods/`):

| Module | Operations | Source |
|---|---|---|
| Vision | `vision.classify` image→word; `vision.count` image→number (with colour and shape filters, or distinct colours); `vision.biggest_colour`, `vision.main_colour` image→word | k-means Imagenette classifier from nonneural-visual (79.9% val), refit as primal ridge weights in `ws/photo_km.npz` (`ws/fit_vision.py`); falls back to `photo.npz` (70%). Objects come from colour segmentation (SciPy labels, colour by nearest palette entry, shape by fill ratio). |
| Speech | `speech.digit` audio→number | `spoken.npz` linear classifier (FSDD) |
| Maths | `math.word_problem` problem→number (strict); `math.word_problem_guess` (the solver's best tree below its threshold, tried after the strict op); `math.expression` text→number; `math.variable` ("x" after solving for x) | penlogic-math at 011a4e7 (`gsm_solver`, `mathsolve` handlers) in `ws/worker_math.py`, plus a plain-English expression reader (SymPy) for powers, percentages, linear equations |
| Code | `code.write` examples→program; `code.run` program,value→value; `code.show` | penlogic-code at 177248f (search + retrieval) in `ws/worker_code.py`; runs in the same kind of sandbox (isolated interpreter, no network, CPU/memory limits) |
| ARC | `arc.solve` demos,grid→grid; `grid.count` (cells of a colour, non-zero, not-a-colour, all cells); `grid.rows` (a row, or all values) | `arcsolve/` checked out from tag `arc-freeze-1` |
| Word glue | `words.transform` (in words / backwards / capitals, chained); `date.shift` (N days after a date); `ref.last` ("the colour", "the class", "that product"); `number.digits`, `number.digit_sum`, `number.combine` ("multiply the two answers"); `word.letters`, `word.count_its`; `compare.count` ("are there more than 3 shapes") | new phrase forms that flow.py cannot hold: flow.py is at 49,998 of its 50,000-byte budget |

The PenLogic grammar itself is candidate `flow` at every decision (see section 4).

The maths and code solvers run in worker processes (`ws/workers.py`): their module names clash
with PenLogic's (`solve.py`, `grade.py`), they need SymPy, and a stuck call can be killed. Each
worker checks at start that the solver files are unchanged since the freeze commit
(`info["frozen"]`). Answers are memoised by request, since the solvers are deterministic.

## 4. From request to plan (`ws/plan.py`)

1. **Extract** inputs: attachments; ARC grids (labelled digit rows or `[[..]] -> [[..]]`);
   function examples (`f(2) = 4`, `'cat' -> 'tac'`, `[1, 2] -> 3`, `'listen' into 6`); a word
   problem (statement sentences with quantities followed by a How many / How much question, or
   "If ..., how many ...?"); "I am 40" / "my age is 33" as memory. Extracted text is removed from
   the instruction; the question of a word problem stays as a clause.
2. **Split** the instruction into clauses with `flow.split_clauses`, then also before
   "and run/apply/use/write/..." (flow's verb list lacks these).
3. **Route** each clause and, recursively, each noun phrase. `WFlow` subclasses flow.py's `Flow`
   and overrides `np` and `clause`, so every phrase flow meets (including the inner phrase of
   "the number of letters in the photo's label") goes through `Workspace.route`.
4. **Execute** candidates in rank order. The first that returns a value wins. If flow raises
   `Fail` (it did not understand), the next candidate is tried. If nothing works the request is
   refused, as in flow.py.
5. **Answer** with flow's report format (verdicts, answers along the way, final value); grids as
   rows of digits, programs as their code. If the photo or digit classifier was unsure, the
   answer says so (without repeating the label or digit).

`ws/chat_hook.py` connects chat.py: requests with grids, function examples, word problems or
attachments go to the workspace first; anything chat would refuse gets one workspace try.

## 5. The router (`Router` in `ws/core.py`)

`score(o) = seed(o) + Σ_f w[f, o]` over the phrase's features (its content words, plus a level
feature that is only updated for phrases with no content words).

* `seed(flow) = 3`; `seed(op) = min(2, number of cue words in the phrase)`. So with no learning
  the grammar is always tried first, then ops by cue overlap, then ops with no cue word.
* Typed filters before scoring: input kinds must be bindable, a number-asking phrase drops ops
  whose output is not a number, and a clause led by an op verb (apply, run, solve, count, ...)
  drops ops that lack that verb.
* Learning (`ws/train_router.py`) is a margin perceptron on development outcomes (dev split +
  `ws/probes.py`). Each epoch runs every case; for a wrong or refused answer it changes one
  decision at a time to each other candidate; the first change that makes the answer right is
  learned: `w` moves on that phrase's words so the working op outranks the failing one by 0.5.
  Passing cases are rerun each epoch, so an update that breaks one is corrected. Updates are
  sparse and local; nothing else moves (`ws/router_table.json`).

The held-out comparison runs the same system with `--plain` (seeds only) and with the table.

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
