# PenLogic, unified: what's where

One repository, one branch (`unified`), one entry point (`chat.py`). Every part of the no-neural system now
lives in this tree, with its history kept. Nothing at inference is a neural network: rules, statistics,
tables read from model weights, learned linear weights, and search. Models run only as logged probes or to
distill training text.

Read this first, then `CORE.md` (the design the parts are moving onto) and `WORKSPACE-MAP.md` (how chat
routes a request through the parts today). The running log of the whole effort is `parts/lm/SYSTEM-MAP.md`.

## How to run it

```
python3 -S chat.py                  terminal chat; "[image: photo.jpg]" or "[audio: clip.wav]" attaches a file
python3 -S chat.py --serve 18090    OpenAI-compatible /v1/chat/completions (images as image_url, audio as input_audio)
python3 -S golden.py                regression gate (must pass: 158/168, 1 wrong, no regressions; core <= 90,000 bytes)
tools/link_data.sh                  after a fresh checkout: link each part's untracked data (models, indexes, tables)
```

Python: `/home/trevor/anaconda3/envs/cool/bin/python3` (3.9). Python 3.11+ rejects some of the grammar's regular
expressions.

## The parts

| Folder | Was | Brought in at | What it does | Best measured (held-out) |
|---|---|---|---|---|
| `flow.py`, `pipeline.py`, `asks.py`, `spot.py`, tables | branch `workspace` + `learn` | learn-frames-freeze-3 merged | the PenLogic value grammar (the 90,000-byte core) and its frame reader | golden 158/168 |
| `core/` | new (Jan 2) | **the learner-centred core** (CORE.md): one reader, the learner serving every example-bearing request, grids, execution, functions, equations, facts, recall, lists, defined words, feedback, one decision rule, one episode memory | blind dev +124 at unified-freeze-1 |
| `ws/` | branch `workspace` | workspace-freeze-9 + later | the shared workspace: typed values, operation registry, router, board, chart, arbiter, workers per part | ws-blind-9: 40 / 13 / 223 (+14) |
| `arcsolve/`, `gen/`, `arc_eval.py` | branch `arc` | 89548af | ARC-AGI-1/2 grid-program search | arc-freeze-4: ARC-AGI-1 30.25%, ARC-AGI-2 2/120 (sealed) |
| `arc3/` | branch `arc3-r4` | 8ada107 | ARC-AGI-3 game agent (on hold) | arc3-freeze-2: 3-5 of 82 levels |
| `conversation.py`, `prose*.py`, Glimmer tables | branch `adaptive-chat` (astra) | 525a15d | offline cited reader, label lessons, Glimmer weight tables | see ADAPTIVE.md, OPEN-CHAT.md |
| `parts/continual` | nonneural-continual | cc56c72 (continual-freeze-5 line) | **the learner**: episode store, sleep, synthesis, lifting, replay gate | blind stream 3: 12.5% → 44.2%, no forgetting |
| `parts/icl` | nonneural-icl | 48b3cf1 (icl-freeze-6) | in-context learning: typed ops, DP composer, fitters, MDL confidence | round-7 blind 32.3 weighted |
| `parts/math` | penlogic-math | ee484be (math-freeze-7) | MATH handlers, GSM8K step model and reranker | GSM8K test 17 / 4 / 1,298 |
| `parts/code` | penlogic-code | aa4a072 (round 9; code-freeze-6 is best frozen) | program synthesis: expression search, retrieval, stmt9 statement-sequence search (PLC_STMT9) | code blind 2: 30 / 4 / 166 |
| `parts/qa` | nonneural-qa | f904da3 (qa-freeze-8) | grounded Wikipedia QA with citations | QA blind 7: 99 right of 107 answered |
| `parts/structure` | nonneural-structure | fe4817e (structure-freeze-5) | parser, frames, coreference, passage state | see its README |
| `parts/visual` | nonneural-visual | 2ec18ff (imagenet-freeze-1) | ImageNet/Imagenette classifiers, code-only decoders | Imagenette 80%+ |
| `parts/gpu` | nonneural-gpu | a41f6d0 (gpu-freeze-4) | gpud, the shared GPU service | ARC search 9.1× |
| `parts/lm` | nonneural-lm | 4c45a65 | system map, job scripts (gpu_run.sh, scoring, push), byte LM source (`parts/lm/ngram`) | 1.46 bits/byte |
| `parts/distill` | nonneural-lm/distill | f7a4b69 | distilling Qwen next-token predictions into byte-LM tables | |
| `parts/mechanisms` | nonneural-lm/mechanisms-deep | 6befa09 | weight-reading notes and tables (Glimmer relation heads) | |

Each `parts/<name>` came in with `git subtree add`, so `git log -- parts/<name>` shows its whole history. Later
commits in an original folder come in with `git subtree pull --prefix=parts/<name> <folder> <branch>`. New work
should happen here, not in the original folders.

No part vendors another part inside this tree any more: the workspace workers import `parts/<name>` (`ws/partdirs.py`),
ARC uses `parts/icl`, ICL's ARC operations use the root `arcsolve/`, and the continual engine uses `parts/icl`. The old
copies (`parts/continual/vendor`, `parts/icl/data/vendor`, `third_party/icl_f*`) are only used outside this tree.

## Left as branches

| Branch | Why |
|---|---|
| `workspace`, `learn`, `arc`, `adaptive-chat`, `arc3`, `arc3-r4` | merged here; their owners may keep committing, and those commits get merged again |
| `main` (e75633f), `feedback`, `generalization`, `induction`, `tools`, `sealed` | older lines from before the workspace; everything useful is already in `workspace` |
| `nonneural/<project>/<branch>` on the remote | the separate repos as pushed on Jan 2; now also here under `parts/` |

## Data (never in git; referenced by path)

| What | Where |
|---|---|
| Each part's models, tables, virtualenvs, built binaries | its original folder, linked into `parts/<name>` by `tools/link_data.sh` |
| QA index (protocol 3, `bin/qaidx-p3`) and supplement v2 | /srv/ai/projects/nonneural-qa-index, /srv/ai/projects/nonneural-qa-index2/idx_v2 |
| ImageNet, Imagenette, RE-ARC, BARC, code corpora | see `parts/lm/SYSTEM-MAP.md` |
| Continual state for chat | /srv/ai/data/ws-continual-state |
| Blind and held-out sets | their own folders (`*-blind*`, /srv/ai/sealed); never read by builders, never committed |

## One scoreboard

`/home/trevor/Projects/Research/unified-blind/`: 482 chat cases in nine skills (facts, math, code, grid, icl, image,
multi-turn, mixed, rambling), dev half (242, readable) and test half (240, only its runner reads it). Score =
right − 2 × wrong. A change counts only if the dev score improves; each freeze is scored once on test. Golden stays the
regression gate. Results are in `CORE.md`, section 6.
