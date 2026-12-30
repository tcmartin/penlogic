# Can a Python program invent operations it can reuse?

Give the learner a few lists before and after an unknown transformation. It writes a Python function and uses that function on new inputs. The learner itself uses the Python standard library. It has no neural model, no API and no task descriptions.

## Try it offline

Use Python 3.9 or later. The example asks the program to infer a rule from seven pairs.

```sh
python -S discover.py < example.json
python -S discover.py --mode scratch < example.json
python -S discover.py --mode fragments < example.json
```

The first command discovers a rule equivalent to the following.

```python
def transform(x):
    i = x.index(max(x))
    return x[:i] + x[i + 1:]
```

For `[9, 1, 4, 9, 3, 2]` it returns `[1, 4, 9, 3, 2]`. The second nine survives. Scratch search fails to fit all seven examples. This example was deliberately designed to exercise the learned operation. It assumes a nonempty input.

To try your own rule, edit [example.json](example.json). Supply 2–32 pairs of lists and one or more query lists. Each list can contain up to 100 integers from 0 to 999. A null program means the learner found no fit within its search limits. A null prediction can also mean the learned function was undefined on that input.

## What was learned?

[The search](induction.py) starts with hand-written ingredients including slices, arithmetic, filters and iteration. Each candidate emits part of an output for every demonstration. A search state tracks how much of every target has been produced. The learner joins fragments only when they agree with the next section of every target. It also tries simple length conditions. This produces executable programs, which can still be wrong outside the demonstrations.

Next, it extracts reusable patterns from programs that pass all the development examples. For example, the programs `x[:1] + x[2:]` and `x[:2] + x[3:]` suggest `x[:k] + x[k+1:]`. The learner finds corresponding numbers that change together. It also shifts offsets in single programs and generalizes literal sequences to argument slots. On a new task it can bind a slot to a constant or, for positions, to a hand-written expression such as the index of the maximum. The resulting [21 operators](learned.py) include rotations, deletions and swaps. Some are accidental patterns.

The discovery is bounded. We wrote the grammar, the ways of introducing parameters and the possible index expressions. The program discovers how to combine them. It compiles its own generated expressions locally. Use the numeric CLI for small trusted experiments. Do not pass arbitrary source strings into the internal compiler.

## What transferred?

We used [BIG-bench List Functions](https://github.com/google/BIG-bench/tree/092b196c1f8f14a54bbc62f24759d43bde46dd3b/bigbench/benchmark_tasks/list_functions) with a custom split. Task 1 was inspected during setup and assigned to development. Python shuffled IDs 2–250 with seed 101. The first 149 joined task 1. The remaining 100 were held back. Different IDs can encode similar or identical operations.

For each function we supplied only the first eight input–output pairs. We scored the next 24. A task counted as solved only if **all 24** outputs matched. Failures to produce code count as misses. Of 150 development functions, 85 met that threshold and supplied the patterns. The search and comparisons were frozen in commit 19fa47c before the 100-task run. There was no Qwen comparison in this experiment.

| Max pieces | Scratch | Shuffled patterns | Learned patterns | Ungrouped fragments¹ |
|---|---:|---:|---:|---:|
| 1 | 34 | — | 41 | — |
| 2 | 42 | 46 | 47 | 44 |
| 6 | 55 | — | 55 | 57 |

¹ After seeing the main results, we tested [a control](matched.py) that breaks the same patterns into individual expressions. It reached 57/100. That is an exploratory result on the same tasks. No fresh test split was used for this control.

The two-piece solver gained five tasks with reuse. The shuffled control gained four. At depth six, the solver did just as well from scratch and ran faster. A learned operation counts as one piece even when it emits several slices. These are depth limits, not equal compute budgets. The logs count candidate and search edge checks, which vary in cost. The evidence for a broad advantage from preserving learned structure is weak.

In a separate, purpose-built stress test, we combined four edits with three choices of position. We supplied eight examples of length 6–13 and tested 200 lists of length 20–80 per combination. Duplicate extrema distinguish editing a single occurrence from filtering. Scratch solved 2/12 combinations perfectly, shuffled patterns solved 4/12, and both intact and ungrouped learned patterns solved 12/12 at depth six. These probes were designed around available operations. They are a demonstration of composition and length transfer, not independent evidence of general reasoning.

[Main results](list-final.log) · [Per-task programs and scores](discovery.json) · [Longer inputs](extrapolation.log) · [Fragment control](matched.log)

## Reproduce

Only the data fetch needs network access. It uses curl with GitHub CLI as a fallback. No task files are included in this repository.

```sh
python -S -m unittest
python -S fetch_lists.py ../lists
python -S discover.py --refit ../lists < example.json
python -S list_eval.py ../lists --dev
python -S list_eval.py ../lists
python -S extrapolate.py ../lists
python -S matched.py ../lists
```

The refit command verifies that the development data reproduces the bundled patterns. The main evaluation rewrites discovery.json. The development check uses a 100/50 subdivision within the 150 development IDs. The public benchmark should stay out of training corpora.
