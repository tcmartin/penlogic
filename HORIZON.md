# When does it pay to give up a point?

In one Dots and Boxes endgame, drawing edge 13 takes a box and loses the remaining game by one. Drawing edge 0 takes nothing and wins the remaining game by one. Both outcomes assume optimal replies. PenLogic picked edge 0 after learning how much unfinished chains of boxes are worth on smaller boards.

Try it with `python -S chat.py` and enter the following.

```text
/boxes {"size":[3,3],"open":[0,2,5,8,11,13]}
/grid {"examples":[[[[1,2]],[[2,1]]],[[[3,4]],[[4,3]]]],"query":[[6,7]]}
```

Edges start at zero. Number the horizontal edges in row order, then the vertical edges in row order. The list contains only the edges still open. The reported strategy uses three moves of search including the initial move. The grid command takes pairs of examples and a query and returns the selected rule with its prediction.

## What transferred

The first learner grouped moves by their immediate features. It missed all 17 required sacrifices in 2,000 generated 2×3 endgames. [Original result](boxes.log)

The second learner used exact minimax to solve short endgames on 2×2 and 2×3 boards. It grouped remaining boxes by shared open edges, then recorded each group's missing sides and connections. Averaging the future score margin for each pattern produced [209 table entries](endgames.json). At the search limit it looks up that estimate. For an unseen pattern, it tries dropping one group at a time and averaging the known estimates. The exact larger-board solver only grades decisions.

| Larger-board test | Greedy optimal | Three moves, no table | Three moves with table |
|---|---:|---:|---:|
| [1,000 random 3×3 endgames with at most two missing sides per box](chains.log) | 993 | 994 | 1,000 |
| [1,000 random 3×4 endgames with six to nine edges open](chains-stress.log) | 1,000 | 1,000 | 1,000 |
| [500 deliberately constructed 3×4 two-chain sacrifices](sacrifices.log) | 0 | 0 | 363 |

A required sacrifice means every optimal move gains fewer boxes immediately than the highest immediate gain. Only six cases in the first row required one. None did in the second. The third row specifically tests this situation, with one opened two-box chain and one unopened chain. Its 72.6% is conditional on that design. These are optimal move counts, not whole-game wins or evidence of stronger Go play.

A separate [experience graph](horizon.py) propagates new rewards back to earlier actions. On [300 generated delayed-payoff paths](payoff.log) it picked the full route 300 times with a discount of 0.94 and zero times with immediate rewards. Both saw all transitions in shuffled order. The arcade explorer has to discover transitions for itself.

## Benchmark results

| Evaluation | Comparison | New result |
|---|---:|---:|
| [MMLU test](mmlu-blind.log), pooled across 57 subjects | Sparse retrieval 3,590/14,042 (25.57%) | Learned ranker 3,988/14,042 (28.40%) |
| [ARC-AGI-1 evaluation](grid1-blind.log), exact first attempt | 34/400 | 41/400 (10.25%) |
| [ARC-AGI-2 evaluation](grid2-blind.log), exact first attempt | 0/120 | 0/120 |
| [ARC-AGI-3](arcade-blind.log), public games with at least one level cleared | Random 1/25 | Explorer 5/25 |

**Evaluation boundaries.** The grid evaluation splits had already been scored in this repository. We used invented grids for development this round. The grid solver receives only the demonstrations and test inputs. Predictions were written and hashed before aggregate scoring. The multiple-choice isolation script used MMLU stems to exclude duplicate or overlapping practice material. No MMLU labels, choices or examples were used to fit the ranker. Both QA methods answered the same shuffled choices. Scripts store predictions locally, and only aggregate measurements and hashes are checked in. The interactive policy was fixed before its first game and learns within a run. We did not inspect game implementations or tune to failures. Public evaluations cannot substitute for a fresh private test.

**MMLU.** Commit a206232 froze the ranker. We used the training splits of [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa), [SciQ](https://huggingface.co/datasets/allenai/sciq) and [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa). We excluded repeated normalized stems, matches to [MMLU](https://huggingface.co/datasets/cais/mmlu) and stems sharing a nine-word sequence with the test set. Paraphrases may remain. Of 116,314 practice questions, 104,814 formed the retrieval bank, 10,000 trained a boosted-tree classifier, and 1,500 were used for development. The ranker uses retrieval, wording, option length and similarity between choices. Its gain could come partly from test-writing conventions. Macro accuracy was 28.92% versus 25.85%. It was right alone on 2,378 questions and retrieval was right alone on 1,980.

**Static grids.** Commit 43a9d1f froze the solver. It retains the previous exact programs, then tries periodic and reflected restoration, repeated edits relative to a marker, intermediate grids followed by orientation and palette inference, and local edits before falling back to the older cell learner. Intermediate results can differ substantially from the desired output. New candidate rules must reproduce every demonstration. Correctness requires every query in a task to match. The new rules gave no measurable gain on ARC-AGI-2.

**Interactive games.** Commit 6dea902 froze the explorer. We used all 25 anonymously available games in the saved cache, one run each, with seed 42 and 256 actions per game including subsequent resets. Random play samples available actions and uniform click locations. The explorer uses connected regions for clicks, novelty, action persistence and discounted rewards. The comparison cannot isolate which mechanism helped. Both runs used 6,400 actions. Neither finished a whole game. [Replaying those same actions](arcade-replay.log) reproduced one versus five levels and returned local SDK scores of 0.01397 and 0.05406. These are raw local scorecard values, not official competition scores. See [the ARC Prize guide](https://docs.arcprize.org/tools/ARC-AGI-Toolkit/local-vs-online).

## Reproduce

Use a fresh results directory. The QA and grid scripts refuse to overwrite predictions. The arcade runner resumes matching game IDs, so use a new directory for a changed policy. The original local run used Python 3.12, a single BLAS thread and the versions in requirements-blind.txt. The preparation script checks dataset and game-version hashes.

```sh
python -m pip install -r requirements-blind.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python prepare_holdout.py ../blind
python knowledge.py ../blind --clean
python knowledge.py ../blind
python blind_qa.py ../blind
python -S blind_grids.py ../arc-data/data/evaluation 400 ../blind/grid1
python -S blind_grids.py ../arc2-data/data/evaluation 120 ../blind/grid2
env -u ARC_API_KEY python prepare_holdout.py ../blind --arcade
env -u ARC_API_KEY python blind_arcade.py ../blind
env -u ARC_API_KEY python arcade_replay.py ../blind
python -S payoff.py
python -S boxes.py
python -S chains.py
python -S chains.py --stress
python -S sacrifice_check.py
python -m unittest test_horizon test_transfer test_reasoning
```

Use the [ARC-AGI-1 snapshot](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34) as ../arc-data and [ARC-AGI-2 snapshot](https://github.com/arcprize/ARC-AGI-2/tree/f3283f727488ad98fe575ea6a5ac981e4a188e49) as ../arc2-data. External data stays outside Git.

For interactive multiple choice, start `PENLOGIC_PRACTICE=../blind/practice.jsonl python chat.py`. The first request fits the ranker locally. Subsequent requests reuse it in the same process.

```text
/choice {"question":"Which organ pumps blood?","choices":["liver","heart","lung","skin"]}
```
