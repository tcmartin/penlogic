# PenLogic

[Learning from examples, reading and experiments](LEARNING.md)

[Continual learning, targeted feedback and portable v3](CONTINUAL.md)

[Compact Glimmer weights, fast recovery and simulated control](FOLD.md)

[Visual lessons and optional JEPA encoder](VISUAL-LESSONS.md)

[Transferring noun categories to verbs and following user rules](RELATION-TRANSFER.md)

[Learning from Glimmer weights and new examples](GLIMMER.md)

[Offline reading, writing and chat setup](OPEN-CHAT.md)

[Delayed rewards, sacrifice tests, MMLU and ARC-AGI results](HORIZON.md)

[Adaptive chat, strategy, Python and games](ADAPTIVE.md)

[Head to head with Qwen3.5-0.8B: unseen BBH, tool calls and conversation](HEAD-TO-HEAD.md)

[What we read from the Qwen weights](WEIGHTS.md)

[Learning from its own mistakes](FEEDBACK.md)

[Learning reusable Python operations from examples](DISCOVERY.md)

[Follow-up experiments on bAbI and ARC](GENERALIZATION.md)
[Read the experiment](BLOG.md) · [Results by task](final.log) · [Try the puzzle](puzzle.txt)

A Python program for structured reasoning questions. The frozen version scored **698/1,080 (64.6%)** on a local split of BIG-Bench Hard. A saved Qwen3.5-0.8B direct-answer run scored **408/1,080 (37.8%)**. Both saw familiar formats. PenLogic abstained 349 times, all counted as misses.

## Try it

Use Python 3.9 or later. The solver runs offline with the standard library.

```sh
python solve.py < puzzle.txt
python solve.py --manual '((-7 + 3) * 6) ='
python -m unittest
```

The default reads a dictionary of discrete word categories. Pass `--manual` to skip it. No model inference occurs in either mode. This is research code for short benchmark inputs. Keep it away from untrusted services.

## Replay the comparison

```sh
git clone https://github.com/suzgunmirac/BIG-Bench-Hard.git bbh-source
git -C bbh-source checkout 9ee07bd481feebf959a6b59d61ea57bdcf30964d
python replay.py bbh-source/bbh
python transfer.py bbh-source/bbh
```

The public replay runs the Python solver and checks input and target hashes against the saved comparison. It reads Qwen correctness and cap flags from [baseline.json](baseline.json). It does **not** regenerate or independently regrade Qwen. The original comparison regraded the saved outputs with [grade.py](grade.py). The public replay uses normalized exact matches for the solver and reproduces the same totals. We omit the benchmark text and raw model completions. Please respect the upstream benchmark's request to keep evaluation data out of training corpora.

We deduplicated exact input strings within each task, shuffled with Python's `random.Random("bbh-" + task)`, used the first ten for development and scored the next forty. This is a custom split across 27 files, not an official leaderboard score. Astra saw the earlier project's router, grader and aggregate scores. These were held-out questions for this iteration, not new task families.

The saved baseline used Qwen3.5-0.8B in BF16 with greedy decoding, thinking disabled, example prompts adapted from the official chain-of-thought files, an answer prefix and 96 new tokens. See [prompt.py](prompt.py) for formatting. Of 280 capped answers, 170 were wrong. A reasoning-enabled comparison remains open.

## What the weights added

[inspect_weights.py](inspect_weights.py) is optional. It uses NumPy and a locally cached Qwen3.5-0.8B safetensors checkpoint to regenerate lexicon.json. See [weights.log](weights.log) for the snapshot and measured tensor statistics. We assigned single-token words to eight hand-defined categories by cosine similarity to seed centroids, keeping scores above 0.29 with a margin above 0.035. This produced 9,819 labels. Manual labels take precedence. They alone got 692 right. The expanded dictionary added six correct adjective-order answers.

## Reading the outputs

In final.log, strict is the default and strict_manual uses only the hand-written vocabulary. The other columns include fallback guesses. The last lines record hashes from the original private run. The source of the frozen solver is unchanged.

The transfer test prints the dataset name, size, original score and revised score. It exercises a separate swap parser. The 1,000 synthetic examples come from a single new template with a fixed seed and a reverse-tracing answer key. They test one procedure and are excluded from the main comparison.
