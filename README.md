# PenLogic-Code

PenLogic-Code writes Python functions from a task description. It uses no neural network. It combines search over small Python expressions, retrieval of existing code, and a few word statistics. We tested it on HumanEval and MBPP and compared it with Qwen3.5-0.8B on the same held-out tasks.

**Short answer:** on held-out tasks it solved 29% of MBPP (32/109) and 14% of HumanEval (10/74). On the 85 held-out MBPP tasks where we have Qwen3.5-0.8B outputs, the two are close: Qwen 29/85, PenLogic-Code 27/85. On HumanEval it is clearly weaker; a published third-party figure puts Qwen3.5-0.8B at about 32% there.

## Results

pass@1 means the first and only answer passes all of the benchmark's hidden tests. Abstaining counts as a failure.

| | MBPP dev | MBPP held-out | HumanEval dev | HumanEval held-out |
|---|---:|---:|---:|---:|
| PenLogic-Code | 60/148 (40.5%) | **32/109 (29.4%)** | 17/90 (18.9%) | **10/74 (13.5%)** |
| abstained | 16 | 11 | 40 | 32 |
| same code, retrieval off | — | 27/109 (24.8%) | — | 8/74 (10.8%) |

The dev numbers are optimistic. We built the system while looking at dev failures, and we fitted the source-selection weights on dev. The held-out numbers are the honest ones. The system was frozen in commit `177248f` before held-out was scored once. The retrieval-off rows reuse that frozen code; they were run after scoring and changed nothing.

### Comparison with Qwen3.5-0.8B

We started a full Qwen3.5-0.8B baseline on the GPU, but stopped after 88 of the 183 held-out prompts. The GPU is shared with other work, and the project then decided not to run neural models for benchmark scores at all. The outputs we kept are graded in the same sandbox (`results/qwen-graded.jsonl`).

| Held-out tasks with a Qwen output | Qwen3.5-0.8B | PenLogic-Code | both solved | only PenLogic-Code |
|---|---:|---:|---:|---:|
| MBPP (85 of 109) | 29/85 (34.1%) | 27/85 (31.8%) | 14 | 13 |
| HumanEval (3 of 74) | 3/3 | 3/3 | 3 | 0 |

Read this with care. Generation ran shortest prompt first, so the covered tasks are the ones with the shortest prompts, which tend to be easier. The HumanEval subset is too small to mean anything. The two systems solve quite different tasks: only 14 of the MBPP tasks are solved by both.

Qwen's model card does not report HumanEval or MBPP. The only published numbers we found are third-party: 31.7% on HumanEval and 28.4% on MBPP (sanitized, all 427 tasks), using a 4-bit llama.cpp build, temperature 0.2, averaged over three runs, with the author's own harness ([Dev.to, March 2026](https://dev.to/alanwest/qwen-35-small-four-models-zero-api-cost-a-quick-benchmark-50f7)). Those settings differ from ours, so treat them as a rough guide. On that basis PenLogic-Code is about level with Qwen3.5-0.8B on MBPP and well behind it on HumanEval.

### Where the held-out solutions came from

| Source | MBPP held-out | HumanEval held-out |
|---|---:|---:|
| General search over expressions | 14 | 5 |
| Retrieved function, used as is | 13 | 4 |
| Retrieved function with one or two numbers changed ("template") | 4 | 0 |
| Function from the stdlib/site-packages index | 1 | 1 |
| **Total** | **32** | **10** |

About half of the result comes from the retrieval indexes and half from general search. With retrieval switched off, search alone solves 27 MBPP and 8 HumanEval held-out tasks, so retrieval adds 5 and 2. That is less than the table suggests, because search would have found some of the retrieved answers too. Five of the MBPP held-out solutions came from dev-split reference solutions in the corpus. For example, a dev task about decagonal numbers gave the octagonal formula after two numbers were changed. The protocol allows this, since dev data is training data for the frozen system.

## How it works

1. **Read the prompt.** `tasks.py` parses the signature and pulls input/output examples out of the docstring (`>>>` lines, `f(x) ==> y`, `For x = 1 the output should be 2`, `Input: … Output: …`). For MBPP the prompt is the task text plus the first `assert` from `test_list`. The other asserts stay hidden.
2. **Search** (`synth.py`). Bottom-up enumeration of Python expressions over about 150 building blocks: arithmetic, comparisons, string and list methods, `sorted`, `set`, `collections.Counter`, `itertools`, slicing and so on. Every candidate is run on the examples. Candidates with identical outputs are merged, keeping the cheapest. Lambda bodies are enumerated over list elements, so the search also builds maps, filters, sums, counts, `any`/`all`, `sorted(key=...)`, `max(key=...)` and joins, nested two deep. It also runs each candidate on perturbed copies of the inputs and rejects candidates whose output never changes.
3. **Word prior** (`prior.py`). A naive-Bayes table, fitted on the MBPP training splits and the dev references, estimates which operations a description asks for ("vowels" → `'aeiou'`, "sort" → `sorted`). Likely operations get cheaper in the search. Programs that miss a strongly signalled operation rank lower.
4. **Recurrences** (`recur.py`). For integer sequences it tries small linear recurrences such as Fibonacci-like rules.
5. **Retrieval** (`retrieve.py`). BM25 over three indexes: solutions from the MBPP train/validation/prompt splits plus dev references; 986 self-contained functions mined from CPython's stdlib and a local site-packages folder; and stdlib callables such as `math.gcd`. A hit is renamed to the target function. For the closest corpus hits it also tries changing one or two numeric constants. Only candidates that pass the prompt's examples, run in the sandbox, are kept.
6. **Choose.** A linear score picks one candidate across sources (`solve.WEIGHTS`, fitted on dev with `select_fit.py`). If nothing passes the examples, it abstains.

Each task gets a fixed CPU-time budget of 10 seconds for search, so results do not depend on machine load.

## What it can and cannot write

It can write one-line functions when the examples pin the behaviour down: `sorted(set(l))`, `tuple(x ^ y for x, y in zip(a, b))`, `dict(collections.Counter(...))`, `''.join(x for x in s if x not in t)`, Fibonacci-style recurrences, and closed-form formulas such as `n * (3 * n - 2)` when a similar task is in the corpus.

It cannot write programs that need several statements, state, nested loops with early exits, string parsing with many rules, or anything whose behaviour is described only in words. Most HumanEval tasks are like that, which is why it abstains on 32 of 74.

A single MBPP example rarely fixes the behaviour. Many wrong answers fit it by coincidence, for example `sorted(m)` instead of sorting rows by their sum. Yes/no tasks are the worst: any predicate that returns `True` on the one example fits.

## Reading Qwen's weights (exploratory, not in the scored system)

`embed_prior.py` reads only the token-embedding matrix of Qwen3.5-0.8B (no forward pass). Qwen ties input and output embeddings, so this is also the unembedding. For each description word it takes the cosine with the embedding of each operation's Python spelling (`" sorted"`, `" upper"`, `" %"` and so on). The matrix does carry this knowledge: "uppercase" lands nearest `capitalize` and `upper`, "average" nearest `mean` and `median`, "binary" nearest `bin`, "largest" nearest `max`, "reverse" nearest `[::-1]`. Some links are noise: "palindrome" lands nearest `factorial`.

On dev, we ranked the operations each reference solution uses. The word prior alone scores a mean ROC AUC of 0.875. The embedding table alone scores 0.581. Adding it to the word prior gives 0.883. That is a small gain, and we did not add it to the frozen system, so it does not affect any number above. The table is 1,316 words × 135 operations (`data/embed_prior.json`).

### Larger models: Qwen4-35B-A3B and Muse Glimmer 1.5 30B

`embed_gguf.py` repeats the experiment on two larger local GGUF models. It reads both the input embedding (`token_embd.weight`) and the output matrix (`output.weight`), and dequantizes only the rows it needs plus a fixed sample of 20,000 rows to estimate the shared mean. `run_gguf.sh` runs all four (CPU only).

| Matrix | Embedding table alone | Word prior + embedding |
|---|---:|---:|
| Word prior alone (no model) | — | 0.875 |
| Qwen3.5-0.8B, tied embedding | 0.581 | 0.883 |
| Qwen4-35B-A3B, input embedding | **0.633** | **0.885** |
| Qwen4-35B-A3B, output matrix | 0.626 | 0.884 |
| Muse Glimmer 1.5 30B, input embedding | 0.586 | 0.880 |
| Muse Glimmer 1.5 30B, output matrix | 0.611 | 0.883 |

The larger models give cleaner links on their own. Qwen4's input embedding is the best single table. Glimmer's output matrix is much cleaner than its input embedding: there "lowercase" goes to `lower`, "reverse" to `[::-1]` and "binary" to `bin`, while its input embedding mostly gives noise. But the gain on top of the word prior stays small, between +0.005 and +0.010 AUC, and the differences between models are within noise on 231 dev tasks. The word prior mined from about 700 solved tasks already captures most of what these tables add. None of these tables is part of the scored system.

### Inside Qwen4-35B-A3B: experts and attention heads (negative result)

`deep_qwen4.py` looks past the embeddings, still reading weights only on the CPU. (a) In each of the 41 layers it picks the 6 of 256 experts whose router most prefers Python tokens over plain English words. It runs each expert's MLP on every description word's embedding, weights the result by the router probability and reads it through `output.weight` onto the operations. (b) For the 11 full-attention layers it builds each head's OV circuit and scores heads, without task labels, on two things: whether `(`, `[` and `{` map to their own closers, and how much of a description word's output lands on Python tokens.

| Table | Alone | Word prior + table |
|---|---:|---:|
| Word prior alone | — | 0.875 |
| Code experts (246 experts) | 0.502 | 0.873 |
| Top 8 Python-output heads | 0.552 | 0.874 |
| Both | 0.527 | 0.872 |

These circuits carry no usable word-to-operation signal when read this way. The tables are at chance and slightly hurt the prior. Only 4 of 176 heads map all three openers to their own closer, which is about what chance gives (176/27 ≈ 6.5). The router scores do single out code-preferring experts (z up to 6.4; layer 36 expert 170, layer 1 expert 210). But the words that trigger them and the operations they promote look random ("polygon", "english" → `title`, `floor`). The likely reason is the method, not the model. Experts and heads act on the residual stream after earlier layers have mixed context into it, and this model also mixes four residual streams through hyper-connections. A single word's raw embedding is far from what these components see, so reading them this way misses what they compute. Notes per expert and head are in `results/deep-qwen4-notes.json`.

## Size

The run-time system needs this much code and data:

| Part | Bytes | xz -9 |
|---|---:|---:|
| Code (10 Python files, about 2,900 lines) | 94,786 | 24,072 |
| Corpus: MBPP train/validation/prompt solutions | 279,362 | 52,604 |
| Dev reference solutions (read from the benchmark files) | 126,793 | 27,936 |
| Library index: 986 functions from stdlib and site-packages | 932,839 | 153,628 |
| **Total** | **1,433,780** | **258,240** |

It needs only CPython 3.12 and its standard library at run time. The stdlib callable index is built from the installed Python, so it adds no data. The library index is the largest part and was the chosen source for 2 of the 42 held-out solutions. Dropping it would shrink the system to about 100 KB compressed.

## Contamination check

`build_index.py` checks the mined library functions against every HumanEval and MBPP task. Five share a name with a benchmark function (`unique`, `add`, `next_power_of_2`, `find`, `all_unique`); none is a copy of a benchmark solution. Ten share an eight-word phrase with a benchmark description. We removed those ten, including `next_power_of_2`, to be safe. The full list is in `data/contamination.txt`.

The MBPP train, validation and prompt splits are disjoint from the sanitized test split by task ID. By word overlap, 10 of 109 held-out MBPP tasks have a description with Jaccard similarity of at least 0.6 to some training description, and no HumanEval task does (`overlap.py`). MBPP has known near-duplicates. That is part of why retrieval works on MBPP and not on HumanEval.

## Protocol

- **Data.** HumanEval from `openai/openai_humaneval` at revision `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`. MBPP sanitized test and the full train/validation/prompt splits from `google-research-datasets/mbpp` at revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`. SHA-256 sums are in `data/SHA256SUMS`.
- **Split.** A task is dev if the SHA-256 of `"{benchmark}/{task_id}"` read as an integer (first 8 hex digits) is even. HumanEval: 90 dev, 74 held-out. MBPP: 148 dev, 109 held-out.
- **Grading.** Hidden tests run with `python3.12 -I` in a fresh temp directory under `unshare -rn` (no network), with CPU, memory and file-size limits and a 15-second timeout. All 421 reference solutions pass their own tests in this sandbox.
- **Qwen3.5-0.8B outputs.** Local checkpoint `Qwen/Qwen3.5-0.8B` at revision `2fc06364715b967f1860aea9cf38778875588b17`, bf16, transformers 5.27, on the GPU. Chat template with thinking disabled, greedy decoding, at most 512 new tokens. HumanEval prompt: "Complete the following Python function…" with the original prompt in a code block. MBPP prompt: the task text, then "Your code should pass this test:" and the same first assert our system saw. The first ```` ```python ```` block is the answer. 88 held-out prompts were generated before the run was stopped.

## Reproduce

```sh
# data (public, no login)
cd data
curl -sL -o humaneval.parquet https://huggingface.co/datasets/openai/openai_humaneval/resolve/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544/openai_humaneval/test-00000-of-00001.parquet
curl -sL -o mbpp_sanitized_test.parquet https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/sanitized/test-00000-of-00001.parquet
for s in train validation prompt; do curl -sL -o mbpp_full_$s.parquet https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/full/$s-00000-of-00001.parquet; done
sha256sum -c SHA256SUMS
cd ..
# the .jsonl files in data/ are these parquet files converted row by row (see git history)

python3.12 build_index.py                      # library index + contamination report
python3.12 run_eval.py mbpp heldout results/heldout-mbpp.jsonl --budget 10 --workers 1
python3.12 run_eval.py humaneval heldout results/heldout-humaneval.jsonl --budget 10 --workers 1
python3.12 report.py

# grade the saved Qwen outputs (no model run)
python3.12 qwen_baseline.py grade results/qwen-gen.jsonl results/qwen-graded.jsonl
```

Dev tuning: `run_eval.py BENCH dev OUT --dump` grades every candidate (dev only; the script refuses `--dump` on held-out), and `select_fit.py` fits the selection weights from those dumps.

## Files

`tasks.py` loading, splitting, example parsing · `synth.py` expression search · `solve.py` pipeline and selection · `prior.py` word prior · `retrieve.py`, `build_index.py` retrieval · `recur.py` recurrences · `checks.py` input perturbation · `sandbox.py`, `check_many.py`, `probe_run.py` sandboxed execution · `run_eval.py`, `select_fit.py`, `report.py`, `overlap.py`, `size_report.py` evaluation · `qwen_baseline.py` baseline · `embed_prior.py`, `embed_gguf.py`, `run_gguf.sh`, `deep_qwen4.py`, `run_deep.sh` weight-reading experiments · `results/` all outputs.
