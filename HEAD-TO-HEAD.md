# PenLogic against Qwen3.5-0.8B

PenLogic is plain Python. No neural network runs when it answers. We compared it with Qwen3.5-0.8B on three kinds of task: structured reasoning, tool calls and short conversations. Both systems saw the same questions and were graded by the same code.

| Test | PenLogic | Qwen3.5-0.8B |
|---|---:|---:|
| BIG-Bench Hard, 5,157 unseen questions | **92.3%** | 35.5% answering directly |
| Same, 1,080 of them | **91.3%** | 47.3% reasoning step by step |
| Tool calls, BFCL held-out (610) | 40.7% | **65.4%** |
| Tool calls, BFCL live sample (406) | 33.3% | **68.0%** |
| Conversation checks (44) | 31 | **38** |

PenLogic wins by a wide margin where the task has an exact answer that code can compute. Qwen wins where the task needs broad knowledge or flexible reading of real requests.

## BIG-Bench Hard

We de-duplicated each of the 27 tasks, shuffled it with the seed `bbh-<task>` and used the first 50 questions for development. Nobody looked at the remaining 5,157 until the solver in [bbh/](bbh) was frozen. Its file hashes were recorded before any answer on those questions existed. [sealed_eval.py](sealed_eval.py) rebuilds the split from the pinned BBH files and reproduces every number below.

| On the 5,157 sealed questions | Correct |
|---|---:|
| BBH rule solver ([bbh/](bbh)) | 4,762 (92.3%) |
| Original PenLogic, with fallback guesses | 3,967 (76.9%) |
| Original PenLogic, abstaining when unsure | 3,452 (66.9%) |
| Qwen3.5-0.8B, three worked examples, direct answer | 1,832 (35.5%) |

On the first 40 sealed questions of each task (1,080 in all), Qwen reasoning step by step got 511 right (47.3%). The rule solver got 986 (91.3%).

The rules score 99–100% on the 19 tasks that are really computation: Boolean logic, arithmetic, bracket matching, sorting, orderings, swaps, schedules, shapes, dates and tables. They are weaker on tasks that need judgment:

| Task | Rules | Most common answer | Qwen direct |
|---|---:|---:|---:|
| Causal judgement | 50% | 56% | 56% |
| Translation error types | 47% | 24% | 33% |
| Sarcasm | 59% | 53% | 48% |
| Pronoun reference | 74% | 38% | 47% |
| Sports plausibility | 87% | 57% | 57% |

The causal rules do worse than always answering "No". On the development questions the answer was "Yes" 70% of the time, and the rules learned that lean.

### Does it depend on wording?

We rewrote the sealed questions without changing their meaning and scored the frozen rules again ([bbh/perturb.py](bbh/perturb.py)).

| Rewrite | Before | After |
|---|---:|---:|
| Shuffle the answer options | 2,944 / 3,221 | 2,938 |
| Rename the people in swap puzzles | 800 / 800 | 800 |
| Rename the objects in ordering puzzles | 358 / 358 | 358 |
| Triple every step count in the walking puzzles | 200 / 200 | 200 |

Renaming people first broke 470 of the 600 swap puzzles: the router only recognised questions that began "Alice, Bob". We fixed it to route by sentence shape. The fixed version gives the same answer as the frozen one on all 6,507 original questions.

## Tool calls (BFCL)

[tools.py](tools.py) picks a function and fills its arguments with rules. It matches words to function names using word neighbours read from three Qwen models' embeddings ([WEIGHTS.md](WEIGHTS.md)), and it learned which words fill which parameter names from the development half. We split the non-live BFCL v4 categories by a hash of each question id, tuned on one half and froze the code before scoring the other half and the live categories. [bfcl_eval.py](bfcl_eval.py) follows BFCL's AST checking rules.

| BFCL v4 | Questions | PenLogic | Qwen3.5-0.8B |
|---|---:|---:|---:|
| Simple | 205 | 49.3% | **73.7%** |
| Multiple functions | 94 | 43.6% | **68.1%** |
| Parallel calls | 105 | 8.6% | **45.7%** |
| Parallel, multiple functions | 96 | 9.4% | **60.4%** |
| Irrelevant requests correctly declined | 110 | **80.0%** | 70.9% |
| **Held-out overall** | 610 | 40.7% | **65.4%** |
| Live sample, real user requests | 406 | 33.3% | **68.0%** |

Qwen ran through llama.cpp with its own chat template, greedy decoding and thinking turned off ([bfcl_qwen.py](bfcl_qwen.py)). The live sample takes a fixed, hash-ordered subset of each live category. PenLogic generalises within the kind of question it was built on: held-out is 40.7%, development 41.6%. Real user wording is much harder for it.

## Conversation

[chat.py](chat.py) is a rule-based chat agent with an OpenAI-compatible endpoint. It remembers facts you tell it, follows short stories, solves puzzles, finds rules behind number lists and makes tool calls. We wrote 44 checks in [conv_cases.py](conv_cases.py) before running either system on them. They include knowledge and writing questions that PenLogic was not built to answer.

| Category | Checks | PenLogic | Qwen3.5-0.8B |
|---|---:|---:|---:|
| Remembering what you said | 8 | **8** | 6 |
| Short stories | 6 | 5 | **6** |
| Reasoning | 6 | **6** | 5 |
| Number-list rules | 3 | **3** | 1 |
| Small talk | 3 | **3** | 2 |
| Tool round trips | 6 | 4 | **6** |
| Answering without a tool | 2 | 2 | 2 |
| General knowledge | 6 | 0 | **6** |
| Writing | 4 | 0 | **4** |
| **Total** | 44 | 31 | **38** |

These are PenLogic's first-run scores. After that run we added synonyms from the models' word neighbours, which made it 32. The checks were written after PenLogic's abilities were designed, which favours it in the categories it covers.

## Reproduce

```sh
python -S sealed_eval.py bbh-source/bbh
python -S bfcl_eval.py heldout
python -S bfcl_eval.py live
python -S conv_eval.py penlogic
```

BBH and BFCL data are not included. [sealed_eval.py](sealed_eval.py) reads BBH from a pinned clone, and [bfcl_eval.py](bfcl_eval.py) expects BFCL v4 files in `../bfcl-data`. Saved Qwen results hold hashes of each question and target, never their text.
