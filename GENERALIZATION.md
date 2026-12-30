# How far do the rules travel?

The original PenLogic broke when we changed two names. We built two new Python programs to test different kinds of transfer. One interprets stories using a small vocabulary it learns from examples. The other infers visual rules from scratch for each new puzzle. Neither calls a neural network. These are separate experiments, and we did not run Qwen on them.

## Stories

Try a question from the command line with Python 3.9 or later.

```sh
echo 'Nora and Luca walked to the station. Then they ran to the library. Where is Luca?' | python -S reason.py
```

The [event interpreter](stories.py) represents people, possessions and places. It searches for an action for each verb by measuring how many training questions the resulting program gets right. It learned four movement verbs from bAbI task 1, then 11 verbs for taking, dropping and giving from tasks 7 and 8. The candidate actions, grammar, pronoun handling, time ordering and question procedures were written by hand. We inspected training data from tasks 1, 2, 3, 6, 7, 8, 9 and 10.

We knew the other task descriptions in advance and built the interpreter with those capabilities in mind. We froze it in commit 5251fd2 before reading examples from tasks 11–14. We scored the English 1k test split. Only preceding statements and the question went to the interpreter. It never received supporting fact indices or earlier answers. For lists we ignored order.

| Withheld task | Correct | Without pronoun handling | Without groups | Without time sorting |
|---|---:|---:|---:|---:|
| 11 · Basic coreference | 1,000 | 0 | 1,000 | 1,000 |
| 12 · Conjunction | 1,000 | 1,000 | 515 | 1,000 |
| 13 · Compound coreference | 1,000 | 0 | 511 | 1,000 |
| 14 · Time reasoning | 1,000 | 1,000 | 1,000 | 542 |

Removing the learned vocabulary gave zero on all four tasks. All four rely on movement. This test does not establish that the program discovered pronoun resolution, learned every action from a single story or understands unrestricted English. [All scores](language.log) include the eight familiar tasks.

### What still breaks?

We used the same 4,000 questions for a follow-up diagnostic. These rewrites were part of development.

- Replacing people's names preserved all 4,000 answers.
- Also changing the movement verbs to walked, hiked, ran and drove lost all 4,000.
- We learned which sentence patterns had a unique action on the training split. For example, an unfamiliar verb followed by “to the” and one argument suggests movement. This recovered all 4,000 answers.
- Putting the destination first broke all 4,000 again. Moving the initial prepositional phrase back to the end recovered all 4,000.

The [follow-up parser](wording.py) is in the CLI. It can still mistake “pointed to the library” for walking there. A consistent sentence pattern is weak evidence of meaning outside this dataset.

## Grids

[grids.py](grids.py) receives only demonstration pairs and test input grids. It searches for transformations such as reflections, panel overlays and object crops, then checks whether a single color mapping explains all the demonstrations. When no program fits and dimensions stay fixed, it learns a categorical decision tree over cell neighborhoods, rays and connected components. Otherwise it falls back to copying the input.

The initial search solved 47/400 ARC-AGI-1 training tasks. Adding the cell rules raised that to 87/400. We froze the solver in fd2c5bf. Each task counts only if the first prediction matches every test grid exactly, including dimensions. The scorer sees the target grids after prediction. It records the method used on the first test grid of each task.

| Public evaluation | Solved | Accuracy |
|---|---:|---:|
| [ARC-AGI-1](arc-evaluation.log) | 34/400 | 8.5% |
| [ARC-AGI-2](arc2-evaluation.log) | 0/120 | 0% |

The grid solver is identical across both runs. The scoring script now accepts the second dataset's 120-task size. The first evaluation used the earlier 400-task assertion. The logs record both file hashes. No evaluation tasks were used to tune the grid solver.

## Reproduce

Run from this branch's root. All solver and scoring code uses the Python standard library. Data downloads are separate.

```sh
python -S -m unittest
curl -fL https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz -o babi.tar.gz
echo '84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c  babi.tar.gz' | sha256sum -c -
tar xzf babi.tar.gz tasks_1-20_v1-2/en
python -S language_eval.py tasks_1-20_v1-2/en --fit
python -S language_eval.py tasks_1-20_v1-2/en
python -S wording.py tasks_1-20_v1-2/en

git clone https://github.com/fchollet/ARC-AGI.git arc1
git -C arc1 checkout 399030444e0ab0cc8b4e199870fb20b863846f34
python -S grid_eval.py arc1/data/training
python -S grid_eval.py arc1/data/evaluation
git clone https://github.com/arcprize/ARC-AGI-2.git arc2
git -C arc2 checkout f3283f727488ad98fe575ea6a5ac981e4a188e49
python -S grid_eval.py arc2/data/evaluation 120
```

To try a new grid puzzle, pipe a JSON task with train and test arrays to `python -S reason.py --grid`. Each train entry needs input and output grids. Each test entry needs only an input grid.
