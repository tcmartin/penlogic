# Can it learn from its own mistakes?

The earlier learners were fit once and then frozen. This branch lets PenLogic keep learning while it answers. It predicts, you tell it the right answer, and it changes its rule only when the answer proves the rule wrong. Lessons are saved in a small SQLite file, so they survive a restart. A lesson that would break an earlier lesson is rejected and nothing is saved. Everything still runs on the Python standard library. No neural network is called.

## Try it

```sh
python -S adaptive.py accumulate --db lessons.sqlite < lesson.json
echo 'Kai went to the lab. Kai reported to the library. Where is Kai?' | python -S events.py --answer lab --db lessons.sqlite
echo 'Mia went to the shop. Mia reported to the office. Where is Mia?' | python -S events.py --db lessons.sqlite
```

The first command shows the learner `[1] → [1]` and `[2] → [2]`, so it guesses that the rule copies its input. It then gets `[1,2,3,4]` wrong and is told the answer is `[1,4,11,26]`. It refits to `output[i] = value + 2 × previous output` and predicts `[4,10,29,59]` for `[4,2,9,1]`. The second command first answers "library", is told "lab", and learns that "reported to" does not move anyone. The third uses that lesson on a new story and answers "shop".

## Lists

Each learner first saw two examples. It then answered six more one at a time and received the correct answer after each. Finally it was scored on 24 unseen inputs. A task counts only if all 24 are right.

| 100 List Functions tasks | All 24 correct | Correct outputs |
|---|---:|---:|
| Frozen after two examples | 48 | 1,347 / 2,400 |
| Updated after every mistake | **58** | 1,410 / 2,400 |
| Earlier batch learner given all eight at once | 57 | — |

Most of the gain comes from seeing eight examples instead of two. The batch learner given the same eight examples does almost as well. The feedback loop matches it while refitting only 54 times across 600 corrections. It never contradicted an example it had already been shown. The frozen learners got 141 of their own earlier examples wrong. These 100 tasks were already used to score the [induction branch](DISCOVERY.md), so this is not a fresh test.

The new [recurrence learner](recurrence.py) fits rules where each output depends on the previous output, such as running sums. It solves exact linear systems over fractions and only accepts whole-number coefficients. We tested it on 60 generated tasks of the form `output[i] = a·value + b·previous output + c·index + d`. The first two examples were one number long, so the rule was ambiguous at first. Scoring used lists of 14–30 numbers after six corrections on lists of 3–7.

| 60 generated recurrence tasks | All 24 correct |
|---|---:|
| Frozen after two examples | 0 |
| Updated after mistakes, list operations only | 2 |
| Updated after mistakes, with recurrences | **60** |

We wrote the task generator and the recurrence features ourselves. This shows the mechanism works. It does not show it would find rules outside that family.

## Stories

The story interpreter used to treat any unfamiliar verb followed by "to the" as movement. So "Kai reported to the library" moved Kai. Now an unknown verb is decided in three steps:

1. A lesson from feedback, if there is one.
2. Otherwise its nearest neighbours in a model's word embeddings, compared with six seed verbs that move and six that don't.
3. Otherwise movement, as before.

The neighbours come from the input embedding tables of Qwen4-35B-A3B and Muse-Glimmer-1.5-30B. [probe_verbs.py](probe_verbs.py) reads 159 verbs from each GGUF file, and [neighbors.json](neighbors.json) keeps only the 40 nearest verbs for each. No model runs when PenLogic answers. In both models "gave" and "took" are each other's nearest neighbour. That suggests an exchange happened but not who ended up holding the item, so direction comes from "to" and "from" in the grammar.

We taught eight verbs (rushed, rode, sailed and hurried move; wrote, nodded, shouted and objected don't). We then tested 23 verbs that none of these sources had labelled:

| Story test, "X went to the lab. X *verb* to the library. Where is X?" | Movement verbs (12) | Non-movement verbs (11) |
|---|---:|---:|
| Grammar only | 12 | 0 |
| Qwen4 neighbours | 11 | 9 |
| Glimmer neighbours | 11 | 5 |
| Both models | 11 | 8 |
| Both models plus the eight lessons | 11 | 9 |

"Dashed" fails every time. Its nearest labelled neighbours in both models are "pointed" and "waved". Gestured and emailed also fail. Embedding similarity is a weak signal, and we did not tune these lists after seeing the results.

### Who has the item?

The [role learner](roles.py) turns giving and receiving into the same event, so "Bill gave the apple to Jeff" and "Jeff received the apple from Bill" mean the same thing. It then learns how to answer five kinds of question about these events from 64 training stories in bAbI task 5.

| bAbI task 5, 1,000 test questions | Correct |
|---|---:|
| Original wording | 998 |
| Every transfer rewritten as "X received the Y from Z" | 998 |
| Twelve earlier bAbI tasks, 12,000 questions | 12,000 |

Both misses are ambiguous questions. In each, one person gave the other two different items, and the question asks what was given. PenLogic picks the most recent item. That matches the label in 11 of 13 such cases in the training split and 11 of 13 in the test split. The supporting-fact indices would settle it, but PenLogic only sees the story and the question.

We knew task 5 and its question types in advance, and we wrote the "received from" rewrite ourselves. Read this as a check that the two wordings agree, not as a held-out benchmark.

## Reproduce

```sh
python -S -m unittest
python -S feedback_eval.py ../lists
python -S event_eval.py
python -S roles.py tasks_1-20_v1-2/en
python -S roles_eval.py tasks_1-20_v1-2/en
```

Regenerating the neighbour table needs NumPy, the `gguf` package and both model files:

```sh
python probe_verbs.py Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
python rank_words.py ..
```

[List results](feedback.log) · [Story results](events.log) · [Role results](roles.log) · [Probe output](verb_probe.log)
