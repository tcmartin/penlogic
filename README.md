# PenLogic math: a solver with no neural network

This folder tests how far plain code can go on two standard LLM math benchmarks.
The solver uses Python, SymPy and a small linear model. It has no neural network.
We compare it with Qwen3.5-0.8B on the same questions.

Short answer: on held-out questions the solver gets **16.5% of MATH-500** and
**2.1% of GSM8K**. On the 460 held-out GSM8K questions where we have Qwen3.5-0.8B
outputs, Qwen gets **61.1%** and the solver gets 2.8%. The solver is right 95% of
the time on the MATH questions it answers, but it answers few of them. On
grade-school word problems it is not useful.

The Qwen MATH-500 run has not happened yet (see "Qwen status" below), so there
is no MATH comparison yet.

## Results

Accuracy counts an abstention as wrong. Precision is accuracy on the questions
the solver chose to answer.

### Held-out (scored once, after the freeze commit)

| Benchmark | n | Solver answered | Solver accuracy | Solver precision | Qwen3.5-0.8B accuracy |
|---|---|---|---|---|---|
| MATH-500 | 242 | 42 | 16.5% (40) | 95% | not run yet |
| GSM8K | 673 | 74 | 2.1% (14) | 19% | 61.1% (281 of the 460 run so far) |

On the 460 held-out GSM8K questions Qwen answered, the solver got 13 right.
On the 65 of those where the solver gave an answer, the solver got 13 right and
Qwen got 41 right. Qwen hit the 1,024-token cap on 42 of the 460.

MATH-500 held-out by subject (solver only):

| Subject | n | Answered | Accuracy | Precision |
|---|---|---|---|---|
| Algebra | 58 | 17 | 29.3% | 100% |
| Counting & Probability | 22 | 2 | 9.1% | 100% |
| Geometry | 20 | 0 | 0.0% | - |
| Intermediate Algebra | 46 | 4 | 8.7% | 100% |
| Number Theory | 28 | 7 | 21.4% | 86% |
| Prealgebra | 42 | 7 | 14.3% | 86% |
| Precalculus | 26 | 5 | 19.2% | 100% |
| All | 242 | 42 | 16.5% | 95% |

### Dev (used to build the solver)

| Benchmark | n | Solver answered | Solver accuracy | Solver precision | Qwen3.5-0.8B accuracy |
|---|---|---|---|---|---|
| MATH-500 | 258 | 95 | 36.8% (95) | 100% | not run yet |
| GSM8K | 646 | 64 | 3.3% (21) | 33% | 64.5% (202 of the 313 run so far) |

The gap between dev and held-out on MATH (36.8% vs 16.5%) shows how much of the
solver is tuned to the problem shapes we saw. Every rule was written to be
general, but problem wording varies a lot, and many rules only fire on a
narrow phrasing.

## How it works

### MATH-500 (`mathsolve.py`, `latexmath.py`)

The solver pulls the LaTeX out of the problem and tries 56 handlers in order.
Each handler looks for one kind of problem. If the wording or the math does not
fit, it returns nothing and the next one is tried. If none answers, the solver
abstains. Handlers cover:

- evaluating a constant expression (exact, then checked against a 60-digit numeric value)
- solving equations and small systems, with words like "largest", "sum of all" or "positive"
- a numeric root search when exact solving fails (only a single root with a short exact form is accepted)
- function definitions, including piecewise ones, and evaluating compositions
- remainders, modular inverses, congruences, units digits, bases, gcd/lcm, divisor counts, decimal expansions
- polynomial division, expansion, factoring, Vieta sums and symmetric functions of roots
- domains, horizontal asymptotes, inequalities, one-variable minimum/maximum
- vectors and matrices (dot/cross product, determinant, powers), coordinates, triangle area and angles
- simple counting and probability with explicit dice or number ranges

Time limits count CPU seconds, not wall time, so results do not change with
machine load.

### GSM8K (`gsm_solver.py`)

1. Pull out the numbers, including number words, "half", "twice", "dozen" and
   percentages. Add a few unit constants such as 7 days a week when the text
   mentions both units.
2. Search arithmetic expression trees that use every number exactly once, with a
   beam over subsets. Problems with more than four numbers are skipped.
3. Score each tree with a linear model over the words around each pair of
   numbers and the words of the question (after Roy and Roth, 2015). An averaged
   perceptron learned the weights from the GSM8K *train* split, using only the
   final answers. It never saw test questions.
4. Answer only if the best tree beats the best tree with a different value by a
   score margin. The margin was chosen on dev as the lowest one with at least
   30% precision. No threshold reached 50%.

Only problems with at most four numbers are searched: 423 of 646 dev and 421
of 673 held-out problems. On the training problems of that size, a tree with the
right value was in the beam for only 35% (1,777 of 5,046), and in the last
training pass the scorer ranked it first for under half of those (842). Most of
GSM8K needs more steps, extra facts, or numbers used twice.

## What it cannot do

- Diagrams. Geometry questions with `[asy]` pictures are almost always skipped.
- Word problems that need a model of the story: who has what, what changes and
  when. This is most of GSM8K and much of MATH prealgebra and counting.
- Proof-style reasoning: inequalities such as AM-GM, functional equations,
  clever counting, invariants.
- Anything phrased in a way no handler expects. A rule that answers "What is the
  remainder when X is divided by 7" will miss "Find X mod 7 as a residue" unless
  both phrasings were anticipated.

## Size

| Part | Bytes | gzip -9 |
|---|---|---|
| `mathsolve.py` + `latexmath.py` (MATH solver) | 90,287 | 23,693 |
| `gsm_solver.py` (GSM8K solver code) | 22,344 | 7,116 |
| `gsm_weights.json` (17,525 learned weights) | 648,867 | 209,615 |
| `grade.py` (answer checker, shared with Qwen) | 11,561 | |

The MATH solver needs no data files. It depends on SymPy (and mpmath, which
SymPy pulls in) and antlr4-python3-runtime 4.11 for SymPy's LaTeX parser. The
GSM8K weights could be made much smaller (most weights are tiny), but we did not
change them after the freeze.

## Protocol

- Data: MATH-500 from `HuggingFaceH4/MATH-500` at revision `6e4ed1a`, GSM8K
  from `openai/gsm8k` at revision `740312a`. SHA256 sums are in `data.sha256`.
  GSM8K train is used only to learn the GSM8K weights.
- Split: an item is held-out when the first byte of SHA256 of
  `"math500:" + unique_id` or `"gsm8k:" + question` is odd. That gives
  258/242 (MATH) and 646/673 (GSM8K) dev/held-out items.
- The answer checkers (`grade.py`) were written before any solver. GSM8K uses
  exact numeric match. MATH normalises LaTeX, then compares with SymPy (tuples
  in order, lists as multisets, intervals by endpoints).
- Grader fixes. Three bugs in the checker were fixed during development: `\pm`
  answers, digit grouping such as `10,\!080`, and (found after held-out
  scoring) a gold answer written `x \in [-2,7]`. The last fix changed the
  solver's held-out MATH count from 39 to 40. All fixes apply to Qwen too. No
  solver code changed after the freeze commit.
- Freeze: commit `011a4e7` ("Freeze solvers before held-out scoring").
- Qwen3.5-0.8B: Hugging Face checkpoint, bf16, transformers 5.27 on an RTX 3090.
  The prompt is the problem, a blank line, then "Please reason step by step,
  and put your final answer within \boxed{}." Chat template with thinking
  disabled. Greedy, up to 1024 new tokens, left-padded batches. The first 613
  GSM8K outputs used batches of 256 and the next 160 batches of 32; the queued
  runs use batches of 8. We grade the last `\boxed{}`
  (GSM8K falls back to the last number). Batched greedy output is not always
  token-identical to one-at-a-time output: in a 4-question check, 2 answers
  took a different but equivalent wording within 64 tokens.

### Qwen status

Qwen outputs exist for 773 GSM8K questions (460 held-out, 313 dev), from the
shortest prompts up. They are in `qwen_outputs/gsm8k.jsonl`. The rest of
GSM8K and all of MATH-500 did not run. The GPU is shared with the local
Glimmer server, which leaves about 1.2 GB free when loaded, and Qwen3.5-0.8B in
bf16 needs about 2 GB even at batch 8. Under the current machine rules Qwen
runs only through `nonneural-lm/jobs/gpu_run.sh`, which waits for enough free
memory. `qwen_loop.sh` is queued that way (systemd unit `pm-qwen-loop2`) and
`report.txt` is rebuilt when it finishes. `report.py` prints every table from
the saved files.

## Reproduce

```sh
./fetch_data.sh                                    # download and check hashes
uv venv .venv && uv pip install --python .venv/bin/python sympy "antlr4-python3-runtime==4.11.*" pyarrow
.venv/bin/python -m unittest test_grade            # checker tests
.venv/bin/python train_gsm.py 6 15                 # GSM8K weights from the train split (about 15 minutes)
.venv/bin/python run_gsm.py dev                    # picks the margin threshold
.venv/bin/python run_math.py dev && .venv/bin/python run_math.py heldout
.venv/bin/python run_gsm.py heldout
python qwen_baseline.py gsm8k --split heldout      # needs torch + transformers + a GPU
python qwen_baseline.py math500 --split heldout
.venv/bin/python report.py                         # all tables
```

`run_qwen_session.sh` wraps the Qwen runs for this machine: it stops the local
Glimmer server only when the GPU is idle, runs for at most nine minutes, and
restarts Glimmer.
