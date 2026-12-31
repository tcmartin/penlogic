# System map: how PenLogic answers a multi-skill chat message

Written before further edits, at commit after "Memory: general statement table" (train 62/488).
Updated as the design changes; the "Status" section at the end records what was done.

## 1. Components

| File | Role | In byte budget |
|---|---|---|
| chat.py | Dispatcher. `respond()` tries, in order: slash commands, media, tool calling, **cross()** (multi-skill), the old `combine` path for "then/next" messages, then single-skill modules (recall, list_rule, logic, arithmetic, relative_day, synonym, story, small_talk), then a refusal. Also holds the old memory regexes (`FACTS`, `remember`). | no (kept to wiring only) |
| asks.py | Message-level layer: sentence segmentation, context detection (story, list examples, puzzle, memory statements), memory statement table, canonical memory questions, the truth-teller puzzle solver, the filler test. `cross()` builds the context and calls flow. | yes |
| flow.py | The value grammar. `split_clauses` cuts the request into clauses; `Flow.clause/clause1` match a clause form (question, instruction, yes/no check); `Flow.np` evaluates a noun phrase recursively through skill readers (`memory`, `unary`, `story`, `listrule`, `toolref`, `logicref`, `binary`). Any unparsed clause makes the whole message refuse. `run` reports values. | yes |
| pipeline.py | Shared helpers: number words, dates, neighbours, `Ctx` (list-rule induction, story queries, synonym lookup, arithmetic), `OPS` (used by td_ops/combine). | yes |
| events.py, stories.py | Story reasoning (`reason(text)`), robust to "Later,", lowercase names. | no |
| induction.py, fragments.py, recurrence.py | List-rule induction from examples. | no |
| bbh/ | Older logic solver, still a fallback for "is X lying?" | no |
| golden.py | The gate: 168 frozen cases (mixed_cases, mixed_dev2, mixed_sealed, conv). No regressions, wrong answers not rising, byte budget. | — |
| learn_eval.py | Training score on mixed_train.py, split 80/20 by hash (train / check). | — |

## 2. Data flow of one request

```
messages ─► chat.respond
              ├─ cross(): asks.cross
              │     users' turns ─► sentences ─► context?  story ─► story list (all turns)
              │                                            demo  ─► list examples (all turns)
              │                                            puzzle/memory ─► dropped from request (read elsewhere)
              │     memory: chat.FACTS + asks.MEM  ─► state.facts
              │     previous turn's values (recursive cross on the earlier prefix) ─► prev
              │     request text ─► canon_memory ─► flow.run
              │           split_clauses ─► for each clause: clause() ─► value | Fail
              │                 Fail ─► (skip if pleasantry) else refuse whole message
              │           values ─► history; report every question answer, verdict and unconsumed value
              └─ if cross returned None: single-skill fallbacks answer whatever they recognise
```

## 3. Where the training failures cluster (train split, 426 misses at train 62/488)

Grouped by the mechanism that fails, not by case. Counts are approximate (first failing clause).

1. **Single-skill fallbacks answer one part of a two-part message (most of the ~190 "wrong").**
   When flow refuses, `respond` falls through to modules such as `synonym` or `list_rule`, which
   answer one question and ignore the rest, often with a different reading ("A synonym for buy is
   buying"). A wrong answer is worse than a refusal, and this path produces nearly all wrong answers.
2. **Segmentation: framing text around and inside requests (~90).** Preambles before a colon or dash
   ("Reconciling something: ...", "On break -- ..."), openers inside a clause ("Cool, now ..."),
   enumerators ("(1)", "Action item:"), sign-offs, and format requests ("Just the number is fine").
   One unparsed preamble makes the whole message refuse, hiding everything behind it.
3. **Skill phrases are matched only as whole clauses or narrow noun phrases (~150).** The same
   value is named many ways, and each reader knows only a few:
   - synonym choice: options as "(a) x (b) y", "x / y", "from this list: ...", "whichever of ... is a
     synonym for ...", "the word among ... that means ...", targets quoted or bare;
   - list rule: "the output for X", "what X becomes", "the list you get from X", "the largest number you
     get from X", "how many numbers are in ...", "the length of ...", "the final entry of ...";
   - story: "the number of things X is carrying", "which room is the kite in", "wherever X is now";
   - dates: "the number of days between A and B", "the day A lands on", "the name of the day ...";
   - tools: "the page count", "the date the calendar gave", "the stock price it returned".
   Composition with arithmetic is then blocked because the inner phrase is not a value.
4. **Context detection misses setup sentences (~25).** Puzzle claims without truth words ("X and Y
   are the same kind"), corrections ("Actually, scratch that"), lowercase story lines, and memory
   lines not starting with "I/My" end up in the request and fail.
5. **References across turns and to "the answer" (~15).** "What's the answer?", "What's its digit
   sum?" after an answer given by a different module.
6. **Chains written with symbols (~5):** "X → letter count → +28 → in words".
7. **Real limits:** list rules the inducer cannot learn, synonyms the neighbour table lacks
   (gift/present).

## 4. Redesign (mechanisms, not patches)

A. **Answer all or refuse in multi-question messages.** Count the asks in a message (question marks,
   enumerators, "two questions", "answer both"). If flow refuses and there is more than one ask, the
   single-skill fallbacks are not allowed to answer. Removes most wrong answers at once.

B. **Segmentation layer before the grammar.** Each clause is reduced to its request core: strip a
   leading run of framing words, cut at the last "label:" or "--" whose right side starts a request,
   and retry from each later request word when the clause fails. A clause that still fails is skipped
   only if it is framing (no topic word, no number, list or quote, not an operation verb at the start);
   otherwise the message refuses.

C. **Reduce to literals (the main change).** Instead of making every clause form know every skill
   phrase, recognisers find skill phrases anywhere in a clause, evaluate them, and substitute a
   literal (a number, a quoted word, a [list], an ISO date). Iterate to a fixed point, then parse the
   simplified clause with the small core grammar (arithmetic, letters, reverse, words, parity...).
   One recogniser per skill, each written over canonical forms:
   synonym choice (find option list + target anywhere), list rule (any "<list> becomes/turns into",
   "output for/of <list>", "you get from <list>"), story (carrying/holding/where/room), dates
   (days between, weekday of), memory (canonical "my X"), puzzle (`asks.pq`), tool fields.
   Skill phrasings then compose with every operation for free, which is what the blind set tests.

D. **Context detection by content, not by sentence start:** a sentence is puzzle context if it
   mentions two or more puzzle names with truth words or kind words; story if it matches the event
   pattern; memory if it states a fact about the user; corrections drop the previous fact.

E. **Learned pieces, guarded by the gate.** (1) word-to-operation mapping from neighbors.json for
   unknown operation verbs; (2) TD(λ) over candidate readings for ambiguous clauses (which preamble
   cut, which recogniser span) with sparse features, replay buffer, gate as guard. Only after A–D,
   once there are real ambiguities to learn from.

## 5. Status

- Done: dead composer removed from pipeline.py; puzzle solver (verb-agnostic claims, T/F normal
  form); asks.cross with context detection, cross-turn values, unconsumed-value reporting; memory
  table and canonical memory questions. train 19 → 62/488, golden 155 → 156/168, wrong 2 → 1.
- Next: A, then B, then C (recogniser by recogniser, measuring each), then D, then E.
