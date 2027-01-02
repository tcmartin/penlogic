# Workspace map: one typed workspace over all the no-neural parts

Branch `workspace` (from `main`). This is the concrete interface for section 3 of
`nonneural-lm/SYSTEM-MAP.md`. Update this file whenever an operation, a value kind or the
router changes. Read it before adding a module.

## 1. The picture

```
request text + attachments
   │
   ├─► blackboard seeded by perception (ws/board.py): image facts, spoken digit, grid rows/columns/cells,
   │   each entry = value + kind + a description in words; computed lazily on first retrieval
   │
   ├─► extractors ─► input values (image, audio, grid demos, list/code examples, word problem, expression);
   │   word-problem sentences are grounded in the board ("every shape in this picture" -> "each of the 7 shapes")
   │
   ├─► clauses (flow.split_clauses)
   │      │
   │      └─► each clause: router ranks candidate operations ─► executor binds typed inputs ─► value
   │             candidates = workspace ops (vision, speech, maths, code, ARC, words)
   │                          + "flow" (the PenLogic value grammar)
   │             nested noun phrases resolve inside flow.py's grammar, which calls back into the
   │             workspace for phrases it does not know (WFlow.np)
   │             a phrase nothing reads ─► blackboard retrieval by content ─► span chart (typed
   │             combination of memoised span values) ─► else Fail
   │             a clause nothing reads ─► chart clause forms (comparisons, parity, "what is X") ─►
   │             settle loop: deferred, retried after later clauses add to the board; format and
   │             "look at this" directives handled separately
   │             examples ─► program search (penlogic-code) and in-context learning (nonneural-icl),
   │             ICL overrules search when it recognises the mapping with full leave-one-out support
   │
   └─► every clause result is posted to the board with its words; history of values shared with
       flow's `hist` ─► final answer text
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

* `ws/cases.py`: 112 cross-module questions written before the build (each needs two or more
  modules), split dev 55 / held-out 57 by `sha256(id) % 2`, plus 28 single-module regression
  checks (`regress`).
* `ws/probes.py`: 62 development probes written after the first dev runs.
* `ws/cases2.py`: 60 held-out questions written after held-out 1 was scored, before round two.
* `ws/cases3.py`: 60 held-out questions written blind by a separate agent that read only
  `ws/cases.py` (not the grammar, ops or results).
* `ws/cases4.py`: 95 held-out questions written blind by a separate agent that read only
  `ws/cases.py` (sha256 6b6313d4...), committed unread before round four; scored once at
  `workspace-freeze-4` (section 7).
* `ws/probes4.py`: 20 round-four probes, written by the workspace author after building the core.
* `ws/eval.py SPLIT [--plain]`: strict scorer (a refusal never passes); `--plain` turns the
  learned router weights off. `ws/eval_before.py SPLIT` scores main's chat (e75633f) on the
  same questions, with images and audio sent as inline parts.
* Each held-out set is scored once at a tagged freeze, then becomes development data.
* `golden.py` must still pass on this branch.
* `ws/evalall.py TAG` (every development split in one process), `ws/ablate.py FULLTAG PIECE` (a piece
  with and without it, on the cases where it fired), `ws/snap_run.sh TAG` (both, from a snapshot
  worktree of HEAD so development can continue). Results in `ws/results/ablate/`.

## 7. Results (strict: pass / wrong / refused)

Cross-module sets. "Plain" is the router with cue words only; "learned" adds the perceptron table.
"Main chat" is chat.respond on branch main (e75633f), the system before the workspace.

| Set (n) | Scored | Plain | Learned | Main chat |
|---|---|---|---|---|
| Dev (55) | development | 49 / 6 / 0 | 52 / 3 / 0 | 4 / 30 / 21 |
| Held-out 1 (57), written before the build | once, at `workspace-freeze-1` | 42 / 8 / 7 | 42 / 8 / 7 | 1 / 33 / 23 |
| Held-out 2 (60), written by the same author after round one | once, at `workspace-freeze-2b` | 53 / 2 / 5 | 55 / 0 / 5 | 3 / 35 / 22 |
| Held-out 3 (60), written blind by a separate agent | once, at `workspace-freeze-3` | 30 / 7 / 23 | 31 / 6 / 23 | 4 / 33 / 23 |
| Held-out 4 (95), written blind by a separate agent, asked for harder cases | once, at `workspace-freeze-4` | 8 / 6 / 81 | 8 / 6 / 81 | 0 / 66 / 29 |
| Held-out 4, same questions, freeze-3 code (baseline) | once | 2 / 5 / 88 | 2 / 5 / 88 | |
| Held-out 5 (120), written blind by a separate agent (incl. simple world knowledge about the photo) | once, at `workspace-freeze-5` | | 4 / 8 / 108 | |
| Held-out 5, same questions, freeze-4 code (baseline) | once | | 4 / 10 / 106 | |
| Held-out 6 (144), written blind by a separate agent | once, at `workspace-freeze-6` (77d39a6) | | 11 / 11 / 122 | |
| Held-out 6, same questions, freeze-5 code (baseline) | once | | 7 / 3 / 134 | |
| ws-blind-7 (191), written blind by a separate agent | once, at `workspace-freeze-7` (90ea7b5) | | 20 / 6 / 165 (weighted +8) | |
| ws-blind-7, freeze-6 code | once | | 24 / 13 / 154 (weighted -2) | |
| ws-blind-7, freeze-5 code | once | | 11 / 5 / 175 (weighted +1) | |
| ws-blind-8 (231), written blind by a separate agent | once, at `workspace-freeze-8` (038ce3f) | | 24 / 6 / 201 (weighted +12) | |
| ws-blind-8, freeze-7 code | once | | 19 / 6 / 206 (weighted +7) | |
| ws-blind-9 (276), written blind by a separate agent | once, at `workspace-freeze-9` (a1b177d) | | 40 / 13 / 223 (weighted +14) | |
| ws-blind-9, freeze-8 code | once | | 40 / 15 / 221 (weighted +10) | |

Held-out 4 (scored Jan 1, 2027): freeze-4 8/95 against freeze-3 2/95 on the same questions (+6 right,
+1 wrong, -7 refused). New passes: 6, each using the new core (board and chart: u23, u88; board and
grounding: u56; ICL: u66; chart and ICL: u79, u82). New wrong answers: 2 (u42: a weekday count; u57:
retrieval matched "the kind of building shown in the photo" to "the kind of shape", fixed after the
freeze by dropping unknown words only in count queries), and one freeze-3 wrong answer became a
refusal (u43). The set is much harder than set 3: 81 refusals, most of them wording and formats no
rule reads ("Pair 1, before:", "Price list: every square costs...", "a secret code", "Pretend one of the
things ...") or world knowledge the system lacks ("What breed of dog is this?", "which sport is it for",
"the sides of every shape"). The learned router table changes nothing here (plain = learned).

Round four (shared core, section 8), all development splits, TD off, run `full6` at the freeze code:
dev 52/3/0, probes 59/3/0, held-out 1 50/7/0, held-out 2 59/0/1, held-out 3 55/4/1; total 275 / 17 / 2
of 294 (the freeze-3 code on the same questions: 249 / 19 / 26). Regression checks 27/28. Round-four
probes 16/20 (12/20 before the fixes they prompted). Per-piece gains: `LLM-MECHANISMS.md` section 3.
ICL first versus program search first: identical on the 59 cases with examples (57/1/0 both); search
stays first because it shows readable code.

After round three (all of the above except held-out 3 used as development data): dev 52/55,
probes 59/62, held-out 1 50/57 (all 7 misses are photo-classifier errors), held-out 2 59/60.

Single-module regression checks (28: photo class, shape count, spoken digit, word problem, MATH
expressions, code writing, ARC grids, flow): 27/28 through the workspace at every freeze; the one
miss is the photo classifier's own error. Main chat: 13/28. `golden.py`: 155/168, gate PASS,
unchanged from main. `test_multimodal`: OK.

The first held-out-2 run was OOM-killed at case h57 (the code worker's search grew past 4 GB)
before any score was recorded; worker memory is now capped at 1.5 GB and the set was then scored
once. The subagent's report quoted five of the blind questions to me before scoring.

What the numbers say:
* Wiring the parts together is most of the gain: 1-4 right per set before, 31-55 after.
* The learned router helped a little and only on held-out sets 2 and 3 (+2, +1; each a wrong
  answer turned right); it made no difference on held-out 1. It learned 5 updates from ~230
  development questions; it can only reorder existing candidates, not learn new phrasings.
* My own questions overstate generality: 55/60 on held-out 2 against 31/60 on the blind set. On
  the blind set the misses are mostly refusals (23), not wrong answers (6).


## 8. The shared core (round four, workspace-freeze-4)

Why these pieces: `LLM-MECHANISMS.md` ranks what makes LLMs work; the top two for mixing skills are a
shared read/write stream and content-addressable retrieval over it. Switch any piece off with
`WS_OFF=board,soft,chart,settle,icl,vote,ground,td` (ws/settings.py).

| Piece | File | What it does | LLM mechanism |
|---|---|---|---|
| Blackboard | ws/board.py | typed entries with word descriptions; perception posts lazily at the start (image label, counts by shape and colour, biggest/smallest shape and its colour, most common colour, spoken digit, rows/columns/corner and centre cells/counts of the output and input grids); every clause result is posted | residual stream as a shared bus |
| Retrieval | `Board.find` | a phrase's content words (stemmed, synonyms, filler dropped) must all be explained by an entry; IDF-weighted, most specific entry wins; ties between different values refuse | attention as content-addressable memory |
| Soft matching | `Board.soften` | a query word no entry knows is mapped through the weight-derived word neighbours (weights-neighbors.json) to a known word, never across a contrast set (shapes, colours, ordinals, sides, superlatives) | shared embedding space |
| Span chart | ws/chart.py | for a phrase nothing reads, every split at each operator word ("add up X and Y", "X times Y", "the gcd of X and Y", "the sum of X", "X in reverse order", comparisons, parity, multiples) is tried; spans resolve as literal, reference, board entry, or the full grammar (with the chart off inside); span values are memoised per board version; disagreeing readings refuse | dynamic programming (CKY-style chart) |
| Settle loop | `run` in ws/plan.py | a clause that fails is deferred, the rest run, deferred clauses are retried on the richer board (up to 4 passes); "answer in capital letters" is applied to the final value; "look at these examples" is skipped | extra serial compute, chain of thought |
| Grounding | `board.ground` | text-only modules get references to inputs replaced by board values | modules share one stream |
| ICL path | ws/worker_icl.py, `ws/mods/code.py` | when program search finds nothing, nonneural-icl's `api.solve` (recognise, compose by DP, fit; leave-one-out) learns the mapping; grids the ARC DSL cannot solve go to it too | in-context learning as fitting |
| Vote | `run_program` | ICL overrules the program search when it recognises a known operation with full leave-one-out support and disagrees | self-consistency and verifiers |
| TD values | ws/td.py, `Router.q` | Q(op given phrase features) learned by TD(λ) over the chain of routing attempts: -0.2 for each attempt that fails (no labels needed), +1/-1/-0.3 for the verified final answer; added to the router's scores | RL against verifiers, TD |

Measurement: `ws/evalall.py TAG` scores all development splits in one process;
`ws/ablate.py FULLTAG PIECE` reruns only the cases where a piece fired with that piece off (the system is
deterministic, so the other cases cannot change). Results in `ws/results/ablate/`.

## 8b. Round five (toward workspace-freeze-5)

**Merge of learn-freeze-7.** Branch `learn` (value-search parser, 4c43e5b) merged cleanly (fbfabfc); chat.py
keeps both the workspace hook and `asks.cross`; golden passes (153/168, 1 wrong; the learn baseline accepts
pass→refuse on mixed_sealed 47, 49, 59 as approved on Jan 1). Used as the workspace's grammar as-is, the new
parser cost a lot on the workspace's development sets (run `r5pre`, merged code): dev 52→44, probes 59→47,
held-out 1 50→38, held-out 2 59→44, held-out 3 55→36 (freeze-4 → merged). The workspace composes modules
through the old grammar's noun-phrase callbacks (`Flow.np`), which the new parser does not use. So the
workspace now keeps the freeze-4 grammar as its primary grammar (`ws/legacy/flow_v4.py` and
`pipeline_v4.py`, copied unchanged except imports and a shared `Fail`) and adds the new parser as a
clause-level candidate (`ws/mods/parser.py`, op `parser.spot`, sharing the history). Chat outside the
workspace uses the merged parser.

**New pieces** (switches in ws/settings.py):
* `consume` (ws/consume.py): consumed-word accounting. An operation's reading is rejected if it leaves a
  content word unread (its vocabulary, the sub-phrases it resolved through the grammar, and filler count
  as read). Full-match operations read everything by construction.
* `knowledge` (ws/wiki.py): facts about the pictured thing (kind, sport, use, place, dog breed) voted over
  the local Wikipedia text through its suffix arrays. Board entries, lazily. The ImageNet classifier will
  replace the Imagenette one behind `vision._classify` when it freezes; the QA agent's retrieve-and-cite
  module (nonneural-qa) will back or replace this lookup when its adapter lands.
* `paraphrase`: hook for penlogic-math/normalise (ws/worker_norm.py); inactive until that module exists.
* `learned_templates` (ws/learn_templates.py): chart operator templates induced from refused development
  questions, verified against the answer key, stored as word bags.
* `WS_PROBE_ALT=1`: measurement mode that records competing readings (the input a byte-LM ranker would need).

**Held-out 5** (scored Jan 1, 2027, once): freeze-5 4 / 8 / 108 against freeze-4 4 / 10 / 106 on the same
120 questions. One freeze-4 wrong answer became right (w29, weekday from a board count), one became a
refusal (w32, consumed-word accounting), and one freeze-4 pass became a refusal (w30). So round five
changed almost nothing on new questions: it cut wrong answers slightly and added no coverage. Most
refusals are still clause wording no rule reads; by skill the refused cases involve flow 73, maths 53,
vision 49, code 30, speech 29, grids 28 (a case counts once per skill).

**Round-five measurements** (all development splits incl. held-out 4 and probes4, TD off, run `r5c`, freeze-5
code): dev 52/3/0, probes 59/3/0, held-out 1 50/7/0, held-out 2 59/0/1, held-out 3 55/4/1, held-out 4
10/3/82, probes4 16/1/3; total 301 / 21 / 87 of 409 (freeze-4 code on the same: 299 / 24 / 86, from runs
`full6` and the freeze-4 held-out 4 score). Regression checks 27/28. Golden PASS.

| Piece | Fired in | With | Without | Effect |
|---|---|---|---|---|
| Consumed-word accounting | 15 | 3 / 0 / 12 | 2 / 2 / 11 | +1 right, -2 wrong |
| New parser as a clause candidate (`spot`) | 0 | | | never produced a value the grammar had not |
| Knowledge entries (Wikipedia lookup) | 1 | 0 / 0 / 1 | 0 / 0 / 1 | 0 |
| Learned chart templates | 0 | | | 11 learned, none supported by two questions, so none used |

* **Consumed-word accounting** found its own vocabulary gaps on the first run (it refused "How many cells
  does it have in total", "light blue cells", "After applying the rule ..."); those were fixed by widening
  the generic request words and stemming -ing/-ed forms. Net: fewer wrong answers, as intended.
* **Template learning** (verified against the answer key): the candidates per refused clause ranged from 0
  to 50 coincidental matches, and no word-bag template was found twice, so leave-one-out support was 0/3.
  With a few hundred development questions, templates cannot be learned this way; it needs generated
  paraphrase families (the maths agent's normaliser will supply pairs).
* **Byte LM to rank readings**: measured first whether there is anything to rank. Over all 409
  development questions only 7 phrases had two candidates that both read them with different values, and
  in none of them would the other reading have turned a wrong or refused answer right. So there is nothing
  for a ranker to gain here yet; not wired.
* **World knowledge**: the local Wikipedia shards lack the main articles for most Imagenette classes
  (no "Tench", "Golf ball", "Parachute" or "Chainsaw" page); facts come from voted definitional sentences
  and are sparse (golf ball -> sport golf; church -> building; tench -> fishing). Wire nonneural-qa when
  its adapter lands, and the ImageNet classifier when it freezes.

## 8c. Round six: one grammar, grid layouts, option knowledge

**learn-freeze-8 merged** (e5ecef7). The parser now speaks the workspace's noun-phrase contract, so the
workspace uses it directly: `import flow` in ws/plan.py, `parser.spot` and ws/legacy removed (2baf5e3). The
"letters in X as a word" rewrite now applies only when X is a number (it had cost h8). Golden then went
refuse→wrong on mixed_sealed 47 ("the letter" retrieved an earlier clause through a neighbour-guessed
word); retrieval now refuses when every query word was guessed, and golden passes (157/168, 0 regressions).
Run `r6b` reproduces the parser agent's clone: 307 / 21 / 81 on the 409 development questions (clone
306 / 22 / 81); held-out 4 15 / 5 / 75; held-out 5 (now development data) 7 / 12 / 101.

**New pieces** (round six, development data):
* `gridread` (ws/gridread.py): ARC-style examples in the layouts the blind sets used (input/output blocks
  without colons, Before/After with digit-string rows, dots for empty cells, one pair per line with slashed
  rows, prose "when the input is [[..]] the output is [[..]]", any short "label:" over rows for the test),
  plus layout sentences skipped, "look at the top row of the output", "count the 3s", empty-cell counts,
  "R by C". Fired in 28 cases: 11 / 4 / 13 with it, 0 / 0 / 28 without.
* `knowledge` option choice (ws/mods/knowledge.py): "Is the instrument a string, brass or percussion
  instrument?", "live in water or on land?", and conditions "If the animal in the photo is a dog, ..." are
  decided by co-occurrence of each option with the photo's label in the local Wikipedia windows; refuses
  unless one option clearly leads. Fired in 12: 4 / 0 / 8 with it, 0 / 1 / 11 without.
* Consumed-word accounting under the unified grammar: fired in 48: 16 / 3 / 29 with it, 14 / 9 / 25 without
  (6 fewer wrong answers).
* Named values: "let n be X", "if n is X", "call that n" bind a name that maths expressions use.
* Run `r6c` (before the last grid fixes): 330 / 37 / 162 on all 529 development questions incl. held-out 5
  (held-out 4 17 / 5 / 73, held-out 5 21 / 16 / 83).

**Round-six numbers** (run `r6g`, HEAD, all 529 development questions incl. held-out 4 and 5, TD off):
dev 53/2/0, probes 59/3/0, held-out 1 50/7/0, held-out 2 59/0/1, held-out 3 55/4/1, held-out 4 19/5/71,
probes4 16/0/4, held-out 5 23/14/83; total 334 / 35 / 160 (after the merge alone, `r6b`: 314 / 33 / 182).
Regression checks 27/28; golden PASS (157/168). Per piece, where it fired (runs `r6c`, `r6e`, `r6f`):
grid layouts 12 / 3 / 17 vs 0 / 0 / 32; option knowledge 4 / 0 / 8 vs 0 / 1 / 11; consumed-word accounting
20 / 4 / 30 vs 18 / 11 / 25; stated facts +1 right and +1 wrong before two fixes (a condition read as a
fact; a wh-question retrieving a number), re-checked by hand after; structure rewording fired 5 times and
changed nothing; QA fired 62 times and changed nothing (its server errors, see below). These are
development numbers: held-out 4 and 5 were looked at while building round six.

**Structure layer and QA pipeline** (wired Jan 1, both pinned by tag through read-only `git archive` exports
in ws/ext/, made by `ws/pin_ext.sh`; untracked models, indexes and binaries are linked from the live repos,
so those are not pinned):
* `structure` (ws/worker_struct.py, nonneural-structure at structure-freeze-1): a clause nothing reads is
  reworded canonically from its frames and read once more; a word problem the strict solver refuses is
  retried on its canonical wording. Routing on predicate plus role set is not built yet.
* `qa` (ws/worker_qa.py, the adapter in nnqa/workspace_adapter.py, qa-freeze-4, 51c3267; was qa-freeze-2.1): op `qa.answer` for
  knowledge questions no other reader takes (the photo's label is put into the question), and option
  questions go to its `choice` before the co-occurrence chooser. Answers carry the pipeline's citations in
  the reply ("(Source: Wikipedia: ...)"). On Jan 1 every call returned an error from the index server
  ("KeyError: 'leads'", "JSONDecodeError") in both the pinned export and the live repo, so the path
  refuses and falls through; it needs the QA agent to check its server binary (idx/target2 is a link to the
  live build, which is not pinned).
* Stated facts ("Remember these: red is 3, ...", "my lucky number is 5", "the code word is 'lantern'") are
  posted on the board; "which colour has the number said in the clip" looks a value up in reverse.

## 8d. Round seven (in progress, toward workspace-freeze-6)

* **Blind set 6**: 144 cases written blind by a separate agent reading only ws/cases.py (sha256 24772763...),
  committed unread (51c28ca). To be scored once at workspace-freeze-6 against workspace-freeze-5.
* **Photo labels with ImageNet** (opt-in `WS_ON=imagenet` until the ImageNet agent's sealed score is
  confirmed): nonneural-visual `imagenet-freeze-1` pinned as a subtree (ws/worker_imagenet.py). On 300
  Imagenette validation photos (indices 300-329 per class) the Imagenette classifier is 81.3% right and
  ImageNet's 1000-way top-1 is 81.3% on these classes. Rule: state the Imagenette label when it is confident
  and in ImageNet's top 5, or when ImageNet's top 1 is the same class: 226 of 300 photos, all 226 right; an
  ImageNet label outside the ten is stated at probability >= 0.7 (never happened on these photos);
  otherwise the label is refused and so is any request that needed it (the parser had read "the name of the
  object in the photo" as the word "object" when the photo op refused).
* **Signature traces** (ws/collect_sigs.py, ws/sigroute.py; 1,064 clause readings): 771 clauses were read by
  the grammar itself ("flow"), 159 refused; 233 clauses had no frame. At clause level a frame-signature
  table mostly predicts "flow" (108 of 122 keys have one operation, nearly all "flow"), so it cannot route
  between modules there. The table has to be learned at the noun-phrase level, from the operations the
  grammar calls inside a clause; that collection is the next step.

**Round seven results.** workspace-freeze-6 is 77d39a6 (ImageNet fusion on, QA at qa-freeze-2.1, structure
at structure-freeze-1, ICL at icl-freeze-1). Development (runs `r7j` and `r7jb`, 529 questions): dev 53/0/2,
probes 59/2/1, held-out 1 53/0/4, held-out 2 59/0/1, held-out 3 53/3/4, held-out 4 18/5/72, probes4 16/0/4,
held-out 5 24/15/81; total 335 / 25 / 169 against 334 / 35 / 160 in round six (ten fewer wrong answers,
mostly photo labels now refused or corrected by ImageNet); regression checks 26/0/2; golden PASS 158/1/9.
Photo labels: 276 of 300 calibration photos stated, 99.3% right (Imagenette label in ImageNet's top 5: 242,
99.2%; ImageNet's top 1 another of the ten: 34 of 34); ImageNet labels outside the ten at softmax >= 0.5
(92.2% precise on its dev split). QA fired in 41 development cases and changed no grade.
**Blind set 6, scored once:** freeze-6 11 / 11 / 122, freeze-5 7 / 3 / 134 on the same 144 questions: +4 right,
+8 wrong. The new wrong answers come from several pieces: knowledge option choice (x4, x11), grounding (x60),
the chart (x71), stated facts and settle (x75), ICL's memory fit (x79), grids (x110, x125), and a code/chart
combination (x115). More readers reach more questions, and each adds some wrong readings.
**After the tag:** b0f18cf (not by this agent) re-pins QA at qa-freeze-4 and adds a guard; it is not part of
freeze-6 and was not measured here.

## 8e. Round eight: central arbitration (workspace-freeze-7)

Weighted score = right - 2 x wrong (refusal 0). Merged: learn-frames-freeze-1 then learn-frames-freeze-2 (frame
reader, request-sentence picking, structure-freeze-3 snapshot; core 88,518 of 90,000 bytes); QA pinned at
qa-freeze-5 (d83207a) with b0f18cf's arithmetic and after-tool-result guard kept. Golden 158/168, 1 wrong, PASS.

* **What the arbiter sees** (ws/arbiter.py): each answer's reader statistics (maths strict/guessed/expression,
  code search or ICL and ICL's agreement with search, ICL's fit kind and leave-one-out confidence, ARC, grid
  layouts, photo label, speech certainty, board, chart (and whether several readings agreed), settle and late
  resolution, grounding, facts, knowledge (and weak option margins), QA, the kind of the final value).
* **Calibration tried on development data, cross-validated by question (673 questions, utility +1/-2/0):**
  no arbitration 346/35/292, utility 276. Logistic P(right) with "answer only above 2/3": best 345/34/294,
  utility 277. Weakest-link over per-path precision: at best 276. A veto of low-precision paths: 262. So on
  development data nothing beats answering everything: 91% of development answers are right because the
  readers were built while looking at those questions. On held-out 6, which was never developed on, the
  same readers were right on 11 of 22 answers.
* **What froze:** a veto. An answer is refused if it used a path right less than 75% of the time on
  development data (at least 2 answers): ICL programs (5/7), ICL disagreeing with search (2/4), the vote
  (1/2), knowledge option choice (4/6, weak margin 1/2), QA (3/6), guessed and strict word problems (14/22,
  27/38), settle deferrals (12/18) and late resolution (2/5), uncertain spoken digits (5/8). The cut sits
  above the 2/3 break-even because development precision is inflated; it was chosen after seeing held-out
  6's fresh precision (development data, scored once at freeze-6), never ws-blind-7.
* **Measured:** on development data the veto costs utility (276 -> 267: 291/12/370); on held-out 6 it turns
  11/11 (-11) into 9/2 (+5); on ws-blind-7, scored once, freeze-7 is 20/6/165 (+8) against freeze-6 24/13/154
  (-2) and freeze-5 11/5/175 (+1). Of the 11 ws-blind-7 answers it vetoed, freeze-6 had 7 wrong and 4 right.
* **Signature routing table:** not used. At clause level it predicts the grammar itself; nothing showed a gain.

## 8f. Round nine: calibration pool, QA routing, task-setup readers (workspace-freeze-8)

* **Frozen system, full run** (r9base, workspace-freeze-7 code, 673 development questions plus ws-blind-7):
  dev 47/0/8, probes 53/0/9, held-out 1 45/0/12, held-out 2 53/0/7, held-out 3 43/0/17, held-out 4 13/3/79,
  probes4 13/0/7, held-out 5 15/7/98, held-out 6 9/2/133, ws-blind-7 20/6/165 (the freeze score reproduced);
  regression checks 24/0/4. The arbiter's vetoes cost development passes (dev 53 -> 47) as expected.
* **Calibration pool** = held-out 6 + ws-blind-7 (blind sets nobody developed against; ws-blind-8 joins once
  scored). Only code reads them (ws/arbiter.py, ws/refusal_report.py print counts). Answers the arbiter
  withholds are graded too (grade_raw) so the pool sees every reader's output.
  - Fitting per-path precision on the pool alone (59 answers, 59% right) vetoes nearly everything:
    leave-one-set-out utility -1, against -13 with no arbiter.
  - Development per-path precision with a cut chosen on the pool: leave-one-set-out +2 (freeze-7 code).
  - Chosen for freeze-8, by leave-one-set-out over candidate lists on the candidate's pool answers: the
    development-fitted list of freeze-7 with "QA was consulted" replaced by "QA was asked and refused":
    held-out 6 +4, ws-blind-7 +10 (other candidates: -4 to +6 per set).
* **QA inside the workspace** (counts only, ws/qa_probe.py over every development and pool case that reached
  QA): 79 calls, 78 refused by QA itself (56 low confidence, 12 options not separated, 8 no definitional
  sentence, 2 no passages), 1 answered (wrong). QA's answers were never the problem; the vetoed feature was
  "QA was consulted", which marks requests nothing else could read. Routing now sends QA only
  self-contained lookups (no digits, nothing pointing back into the request; photo references only after
  the label is put in): 90 clauses were kept away from it. QA is pinned at qa-freeze-6 (protocol 3, supplement
  index) and its short answer is used.
* **Refusals on ws-blind-7 by category** (ws/refusal_report.py, no text): 152 of 165 refusals are an unread
  clause; by form: instruction 79, statement 31, wh question 15, how-many 9, yes/no 9, condition 9; top
  skill x form: code/instruction 26, flow/instruction 25, arc/instruction 24. Built: task-setup readers for
  code and grid tasks (a clause made only of task words: "Learn this from the examples", "Figure out f",
  "Code this up", "Solve the test case", "Apply the same change to the last grid") and wider apply forms
  ("apply this/that/h to X", "feed X to it"); ops now know the level they read at; a grid count that had
  counted every cell for "cells in the output are not 0" fixed.
* **Candidate full run** (r9c, QA freeze-5): dev 47/0/8, probes 53/0/9, held-out 1 45/0/12, held-out 2 53/0/7,
  held-out 3 48/0/12, held-out 4 21/6/68, probes4 14/0/6, held-out 5 24/10/86, held-out 6 13/7/124 and
  ws-blind-7 26/8/157 (with the round's first veto list; the chosen list gives 12/4 and 22/6).
* Structure passage state (structure-freeze-4) was not wired: narrative statements were not among the top
  two refusal categories.
* **ws-blind-8, scored once each:** freeze-8 24/6/201 (weighted +12), freeze-7 19/6/206 (+7). Five more right
  answers at the same number of wrong ones. ws-blind-8 now joins the calibration pool.

## 8g. Round ten: pins, frame reader, passage state, continual library (workspace-freeze-9)

* **Pins, one at a time** (ws/pin_trial.py reruns only the cases where the component ran, against run r10base =
  freeze-8; development and pool utility separately, +1/-2/0):
  ICL freeze-5: development -3, pool +1 (not adopted); ICL freeze-6: development -3, pool +1 (not adopted; ICL
  stays at freeze-1, with a 90 s limit per warm call); code-freeze-6: 0 and 0 (adopted, ws/ext/code6);
  arc-freeze-4: development +6, pool 0 (adopted, ws/ext/arc4); structure-freeze-4: 0 and 0 (adopted, needed for
  passage state). QA stays at qa-freeze-6 (414447b).
* **Frame reader** (ws/framereader.py, ws/oplex.json): an unread clause's frame -> verb -> operation through a
  lexicon of seed verbs widened with synonyms WordNet and ConceptNet agree on (64 verbs after a hand stoplist),
  rewritten in that operation's wording. Precision where it answered: development 3 right / 11 wrong, pool 2 / 12.
  The arbiter vetoes it. The rewrites lose the roles' modifiers; that is the next thing to fix.
* **Passage state for statements**: unread statements plus an unread quantity question replayed by
  structure-freeze-4's passage_state; pool 0 / 2; its answers also involve deferred clauses, which the arbiter
  vetoes.
* **Continual library** (continual-freeze-4, ws/worker_continual.py): wired as an opt-in fallback when ICL
  refuses (WS_ON=continual), marked for the arbiter; not measured on the pool yet, so off in freeze-9.
* **Arbiter**: veto list chosen by leave-one-set-out over three pool sets (held-out 6, ws-blind-7, ws-blind-8):
  freeze-8's list plus the frame reader and grid setup (pool utility by set 6 / 10 / 12 in-sample; LOSO total 26).
* **Candidate full run** (r10c): 351 / 44 / 700 over all development and pool cases before the new list.
* **ws-blind-9, scored once each:** freeze-9 40 / 13 / 223 (+14), freeze-8 40 / 15 / 221 (+10). Same right answers,
  two fewer wrong. ws-blind-9 joins the pool. Coverage did not move this round: the new readers were wrong more
  often than right on fresh data and the arbiter kept them quiet.

## 9. Gaps

After round four (development data; held-out 4 result in section 7):
* **Greedy operations.** An op that matches part of a phrase ("number of shapes" inside "the gcd of 18
  and the number of shapes") returns a value and hides the rest. Vision and grid counts were fixed one
  at a time; the general fix is for an op to report which words it consumed and for the router to
  reject a reading that leaves content words unexplained, the same rule the blackboard already uses.
* **Word problems.** The GSM solver's below-threshold guess is the largest source of wrong answers on
  development data (held-out 3: t29, t34). Broadening what counts as a word problem made more of them;
  it was reverted.
* **Perception errors.** Photo classifier and spoken-digit errors cause most remaining wrong answers
  (held-out 1: all 7). The answer says when the classifier was unsure.
* **Phrase coverage is still hand-written.** The chart's operator templates and the clause forms are
  regular expressions. They generalise better than whole-phrase patterns because their arguments are
  found by retrieval, but a new operator word still needs a template. The round-four probes (written by
  me after the build) passed 12/20 at first, so new wording still breaks it.
* **TD routing values** were learned and measured: 2% fewer routing attempts, no change in answers; off
  in the freeze. TD would need far more verified episodes (generated multi-skill requests) to matter.
* **Not wired:** the byte LM (paraphrase scoring), speech beyond single digits, real-photo object facts.
* **Merge pending:** branch `learn` (value-search parser) will be merged by the coordinator; the
  board, chart and settle loop sit in ws/ and call flow.py only through `Flow.np` / `Flow.clause`.

## Reading and writing in chat

When the client supplies no tools, `chat.respond` checks explicit requests for
passage reading, summaries, short poems, calendar comparisons and past tool
values in `conversation.py`. Other turns go to the existing structured router.
If it declines, the reader searches operator notes, local Wikipedia articles and
science passages. A reply may cite a source and use it on the next turn.
These routes never execute retrieved text or write to the blackboard.
See `OPEN-CHAT.md` for index setup, tests and limits.

## Weight-based transfer

With no tools supplied, the explicit chat path in `conversation.py` accepts
`Learn labels:`, `Add labels:`, `Classify:` and `/classify`. It also recognizes
questions with lettered alternatives. `weight_space.py` maps five local metric
tables read-only. Label examples stay in user turns. They fit a kernel ridge
classifier for that conversation. The multiple-choice path uses separate
association weights and identifies its answer as a guess. See `GLIMMER.md`.

## Category transfer and rule chains

With no tools selected, `conversation.explicit` recognizes requests to compare
the breadth of two terms, choose among named categories or follow a supplied
set of single-successor rules. `category_transfer.py` marks inferred links as
guesses and shows the path. An explicit link takes precedence. These chat
commands leave the workspace frame reader, arbiter and calibration data alone.

The label classifier now uses two more read-only tables when installed.
PENLOGIC_COMPACT_LABELS=1 selects the old five-table model. The original
Glimmer tables and the separate continual learner are unchanged. See
`RELATION-TRANSFER.md` for the build and comparisons.

## Visual lessons

For an inline list of images in a user turn with no tools, `conversation.explicit`
checks for the explicit image lesson commands in `visual_lesson.py`. The last
image is the query. Ordinary requests go to the existing media paths.
`Classify images` and `Spatial images` use non-neural features. Only
`JEPA images` and `Hybrid images` load a local CPU neural encoder. All four
fit a kernel ridge classifier from the other images in the same message.
See `VISUAL-LESSONS.md`.

## Compact weights and simulated control

Set PENLOGIC_FOLD to the packed chat.plc path for compact category, lesson
and answer scoring. The default keeps the wide tables. The /pushsim command
uses the local CPU planner with simulator state and optionally a learned
label. See [FOLD.md](FOLD.md) for the portable build and source row index.

## Continual learning and compact chat

Run chat.py with --compact for the graph and word table in ../fold-v2.
Use --history with a local journal path to reload lessons in terminal chat.
The chat API reconstructs procedures from the supplied user turns. Before
the regular router, procedures.py handles Teach, Apply, /skills, /probe,
follow-ups and matching numeric sentence frames. quantity.py fits exact
formulas. sense_memory.py ranks WordNet definitions for contextual questions.
See [CONTINUAL.md](CONTINUAL.md) for examples, evaluation and limits.

## Learning from examples, reading and action

The explicit chat route calls practice.handle before the existing procedure
and workspace routes. /study, /predict and /request use named demonstrations
from user messages. Terminal journals retain accepted lessons. /say and
/sequence open learned sequence tables on demand. /plan predicts actions
in a learned simulator model without executing them. See [LEARNING.md](LEARNING.md)
for the independent skill files, selector options, training, and evaluation.
