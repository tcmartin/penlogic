# PenLogic

PenLogic answers structured English reasoning questions using Python rules. It reads a question from stdin or a command line argument. Python 3.9+ is enough. Keep the files together.

```sh
python -S solve.py '((-7 + 3) * 6) ='
python -S solve.py --manual 'Sort the following words alphabetically: List: pear banana apple'
python -m unittest
python bench.py
python bench.py --final
```

The default reads a JSON dictionary of word classes. The --manual flag skips that file altogether. Neither mode uses a neural network or calls a service. The benchmark needs the sibling no-neural-bbh directory with its dev set, grader and saved Qwen answers.

## How the code learned

I followed [Jiayi Weng's heuristic learning approach](https://trinkle23897.github.io/beating-neural-nets/). I inspected development failures and revised the source code. There is no autonomous training loop. I saw the existing project's routing code, task scores and grader before building this separate implementation. The solver uses no existing solver modules. It recognizes question formats, then runs an appropriate procedure. Examples include testing candidate permutations against ordering constraints, updating an ownership map after each trade, and counting inversions in adjective order.

I used the first 10 examples of each of 27 tasks for development. With fixed answer fallbacks, the first version scored 193/270 and the second scored 221/270 after adding table queries, object filtering, calendar arithmetic and shape rules. The default policy drops the blanket fallback, abstains on adjective ties and combines manual and extracted words. It scored 186/270 in development. Some individual procedures still use heuristics such as choosing the date with the most common components.

## Results

The comparison uses indices 10 through 49 in each local dev file. These were held back from iteration here. They are public benchmark questions and the previous project already worked with this split. The separate sealed set was untouched. Each case has the same target and grader for both systems. The solver receives only the question text. The saved local Qwen3.5-0.8B run used BF16, greedy direct answers, example prompts, thinking disabled and a 96-token cap. This tests one configuration. No new model inference was run. The runner checks the recorded targets and recomputes every model grade.

| Policy | Correct out of 1,080 | Accuracy |
|---|---:|---:|
| Qwen | 408 | 37.8% |
| Hand-written rules alone, strict_manual | 692 | 64.1% |
| Default, strict | 698 | 64.6% |
| Extracted lexicon with fallback guesses, full | 834 | 77.2% |

The default gave 731 answers. All 349 abstentions counted as errors. It won 464 questions that Qwen missed and lost 174 that Qwen got right. It had no rule for eight tasks, including sarcasm and movie recommendations. This is a specialized program for these formats. Changes in wording can break it. Of 280 capped Qwen outputs, 170 were graded wrong. Granting all of those credit gives 578/1080. This sensitivity check cannot predict a fresh run with reasoning enabled.

See final.log for the breakdown and hashes, predictions.jsonl for the paired outputs and round1.log and round2.log for development history. In the logs v1 uses the earlier procedures, plain disables adjective knowledge, manual uses seed words and full uses extracted labels. All four use fixed guesses on unsupported tasks. The strict columns disable those guesses.

## Raw weight analysis

Run `OPENBLAS_NUM_THREADS=1 python inspect_weights.py` here with NumPy and the cached checkpoint to regenerate lexicon.json. The script memory maps BF16 tensors, checks 18 convolution kernels and six attention key projections, then compares normalized embedding rows against eight centroids from seeds.py. The classifier keeps single tokens starting with a space with cosine above 0.29 and a margin above 0.035. It saved 9,819 integer labels from 66,032 candidates. Manual labels take precedence at runtime. The adjective order itself is hand-specified. The measurements in weights.log describe weights, not activations or proof of how Qwen reasons.

On adjective ordering, the default got 32/40 versus 26/40 with manual seeds alone. That accounts for all six additional correct answers. The main advantage came from the symbolic procedures.
