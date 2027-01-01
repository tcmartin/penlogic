# Distilling Qwen3.5-0.8B's next-token predictions into byte n-gram tables

Approved by Trevor on Dec 31, 2026: run the model on training text only, keep its top-16 next-token
probabilities, and turn them into tables for the code-only byte LM. Never run on evaluation text.

## Files

| File | What it does |
|---|---|
| `prep_text.py` | cuts a slice of an enwiki training shard, tokenizes it (Qwen3.5 tokenizer), checks the tokens decode to the same bytes, writes the vocabulary as raw bytes |
| `teacher.py` | runs Qwen3.5-0.8B over 1024-token windows on the GPU in about 360 MB beside Glimmer, writes top-16 (subset index u16, prob f16) per position |
| `teacher_cpu.py` | the same on the CPU (too slow on this machine to be useful: under 1 window in 6 minutes at nice 10) |
| `run_teacher.sh` | detached launcher: waits through `jobs/gpu_run.sh --distill`, picks the largest configuration that fits, stops at a deadline; resumable by chunk |
| `src/bin/softtab.rs` | builds a side table of next-byte weights: `plain` (one-hot counts), `soft` (teacher next-byte distributions), `softcf` (soft plus the teacher's alternative tokens written into the contexts they would create) |
| `src/bin/bytes4.rs` | bytes3 plus one side table as two extra mixer inputs (env `SIDE=path`) |
| `src/bin/bytes3p.rs` | bytes3 unchanged except that table slots are read in one sorted sweep (same numbers: 1.4590) |
| `score.sh` | the update20g.sh protocol for any configuration; results in `results/` |

Data (not in git) is in `/srv/ai/projects/nonneural-lm-data/distill/`.

## How the GPU teacher fits in ~360 MB

The torch CUDA context alone is about 300 MB, and gpu_run.sh requires NEED + 1024 MB free. With the
desktop and Glimmer, free memory was 1.39-1.43 GB most of the day, so the whole model had to run in
about 60 MB of tensors:

- decoder weights stay in pinned CPU memory; each Linear's weight is copied in just before it runs (10.7 GB/s; 1 GB per window);
- the input embedding runs on the CPU; the tied output head is restricted to the 65,536 most frequent tokens of the training slice (99.85% of its tokens) and streamed in 2,048-row blocks, with top-16 and the normaliser merged across blocks;
- the gated delta rule runs in groups of 2 heads, the MLP in 128-token pieces, the causal convolution in 512-channel pieces written back in place, full attention in 256-query blocks;
- cached allocator blocks are returned after every layer; cuDNN is off.

These change only the order of floating-point work. Against a first plain run on the same 16 windows,
top-1 agreed on 96.7% of positions (mean |p1 difference| 0.006), which is bf16 noise across 24 layers.

## What ran

- Teacher: Qwen3.5-0.8B (safetensors, transformers), top-16 next-token probabilities per position.
- Text: the first 1,536 windows x 1,024 tokens (1,572,864 tokens, 6,017,607 bytes) of enwiki training shard
  more3.txt, which is already inside the 20 GB main tables. Never the fresh set, WikiText-103 validation or test.
- Throughput after warmup: 515-627 tokens/s with 2 windows per batch (438 MB on the GPU); about 250-450 tokens/s
  in the smallest configuration. Teacher time: about 45 minutes of actual running (15:33-16:17), out of about
  4 hours spent mostly waiting for GPU room. It stopped at 16:17 with a CUDA out-of-memory error when another job
  filled the GPU (Glimmer stayed healthy). Since then other agents' jobs (ImageNet feature extraction, about 33
  hours of work, and a GSM search) hold the rest of the GPU, so free memory stays at 0.5-1.2 GB and gpu_run.sh
  cannot start the teacher (it needs at least 1,386 MB free).
- Side tables: 7 hashed orders (4-24 bytes), 2^22 slots each, 32-byte slots, 939,524,096 bytes per table.

## Results (bits per byte; lower is better)

Protocol: exactly update20g.sh (bytes3 options, WikiText-103 validation as mixer warmup). "Fresh" is the whole
December-2026 Wikipedia file (1,422,847 bytes). bytes4 adds a side table as two mixer inputs; bytes4a as one.
The dev split (warmup on the first half of WikiText-103 validation, score the second half) was used to choose
between bytes4 and bytes4a; the fresh numbers for bytes4a came after that choice.

| Configuration | Side table (939.5 MB) built from | Fresh wiki |
|---|---|---:|
| baseline (bytes3, 8.83 GB tables) | none | 1.4590 |
| bytes4, no side table | none | 1.4614 |
| bytes4a, no side table | none | 1.4600 |
| bytes4, plain counts | 6.0 MB (the teacher's text) | 1.4612 |
| bytes4, plain counts | 8 MB | 1.4611 |
| bytes4, plain counts | 30 MB | 1.4598 |
| bytes4, plain counts | 120 MB | 1.4569 |
| bytes4, teacher soft targets | 6.0 MB | 1.4583 |
| bytes4, soft + alternative tokens | 6.0 MB | 1.4577 |
| bytes4a, plain counts | 6.0 MB | 1.4588 |
| bytes4a, teacher soft targets | 6.0 MB | 1.4567 |
| **bytes4a, soft + alternative tokens** | **6.0 MB** | **1.4562** |
| bytes4a, soft + alt. wiki, plus plain code and maths | 6.0 MB wiki + 124 MB code/maths | 1.4580 |
| bytes4a, plain counts | 120 MB | 1.4550 |
| **bytes4a, soft + alt. on the first 6 MB, plain counts on the other 114 MB** | **120 MB** | **1.4549** |

Same text, same table size: the teacher's soft targets beat plain counts by 0.0026-0.0035 bits per byte
(0.2%). Soft targets from 6 MB match plain counts from 30-60 MB. But plain counts from 120 MB (20x the text)
beat 6 MB of soft targets (1.4550 vs 1.4562), and swapping the plain counts of those 6 MB for soft targets
inside the 120 MB table changes almost nothing (1.4549 vs 1.4550). The teacher's labels only matter while
its text is a large share of what the side table holds; 6 MB is too little to move a 120 MB table.
The best fresh-wiki score, 1.4549, is 0.0041 below the 1.4590 baseline; most of that comes from the plain
side table and the one-input mixing, not from the teacher.

Other held-out text (never seen by the teacher or any table):

| Held-out set | baseline | side table, bytes4 | best (bytes4a, wiki soft + code/maths plain) |
|---|---:|---:|---:|
| WikiText-103 test (1.29 MB) | 1.4062 | 1.4099 (6 MB soft), 1.4115 (6 MB plain), 1.4096 (120 MB plain) | 1.4064 (bytes4a, 6 MB soft + 114 MB plain) |
| GSM8K held-out problems (0.24 MB) | 1.8299 | 1.4662 (plain wiki+code+maths) | 1.4245 |
| Python held-out packages (2.07 MB) | 1.3829 | 1.1758 (plain wiki+code+maths) | 1.1610 |
| Rust held-out crates (1.51 MB) | 0.8903 | 0.6978 (plain wiki+code+maths) | 0.6904 |

## Where the teacher helps (dev split, per-byte dumps)

Of the 751 bits the soft table saved over the plain table on the dev half, 593 were on the first letter of
a word. Inside words nothing changed. The teacher's value is its spread over plausible next words, which a
single observed continuation cannot give.

## Not done, and why

- Active selection, partly: `screen` scores a window by table loss minus teacher loss (order-2 counts plus
  the 120 MB plain side table, against the teacher's own bits). The screening pass got GPU room from 20:39
  to 21:08 and 21:38 to 21:47: 190 wiki windows, all 21 GSM8K windows and 9 Rust windows
  (`r2/scores_*.tsv`). Wiki windows range from -0.18 to 1.13 bits/byte reducible (mean 0.62), so picking
  windows matters; GSM8K (3.1) and Rust (5.8) are far less covered than wiki. The wiki pass ended with a
  second CUDA out-of-memory error when another job filled the GPU; Glimmer stayed healthy both times.
  The full round-2 teacher pass on the selected windows did not run.
- Dialogue text: none on this machine; downloading a corpus needs Trevor's approval.
- GPU table arithmetic: not useful here. Building a soft table from 6 MB takes 42 s and 120 MB of plain text
  about 12 minutes on one CPU thread; the time goes into scoring, whose mixer is sequential.
