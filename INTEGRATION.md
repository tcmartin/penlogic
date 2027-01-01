# Using gpud from an agent

```python
import sys; sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-gpu")
from gpud.client import GPU
gpu = GPU("my-agent")           # the name shows in var/jobs.jsonl
A, B = gpu.call("linalg.gram", X, Y)
```

* Needs only numpy in the caller's Python. Don't import torch or touch CUDA in the agent: that costs a
  second 300 MB context. Don't launch your own GPU job for work the service covers.
* The first call starts the service if it is down (through `gpu_run.sh 600`, which may wait for room beside
  Glimmer). Calls retry for `wait` seconds (default 120) while the service is starting, busy or restarting,
  then run the CPU fallback in `gpud.cpu` (same results) if the kernel has one; otherwise they raise
  `GPUUnavailable`. Pass `fallback=False` to get the exception instead, `wait=` to change the patience.
* `gpu.call(..., info=True)` also returns the service's metrics for the job (run time, items/s, peak memory,
  the card's free-memory minimum), and `info["device"]` says `gpu` or `cpu-fallback`.
* Send big batches: one call with 5,000 episodes is far faster than 5,000 calls (each call costs about
  1-5 ms of socket and launch overhead on this loaded CPU). Arrays go over the socket as raw bytes.
* A large input used by many calls (a weight table, a task set) can stay on the GPU:
  `w = gpu.ref("parser-w", table)` and pass `w` in place of the array. If the service restarted and lost it,
  the client re-sends it by itself.
* Control: `python -m gpud.client status | start | stop | kernels`. The service exits after 10 idle minutes.
* Results are plain numpy arrays and JSON headers. Kernels keep no state between calls: keep XᵀX, P, W and
  similar state in the agent and send it with each call.

Speedups below are from the service's own job metrics (warm, representative sizes), against the agent's
current CPU code in one process on this machine at load 30-50; `results/qualify.jsonl` has every record.
"Identical" means the same results as the agent's code (floating point: to rounding, relative error shown).

## (a) Linear algebra: continual agent, structure parser, astra's weight space

State stays in the agent; the service does the heavy products and solves.

```python
A, B = gpu.call("linalg.gram", X, Y)                  # XᵀX, XᵀY (float64); X [n, d], Y [n, k]; + row weights w
A, B = A_old + A, B_old + B                            # SuffRidge.update is exactly this sum
W = gpu.call("linalg.ridge", A, B, lam=1.0)            # SuffRidge.solve; lam=[...] for a sweep
Sw, Sb = gpu.call("linalg.scatter", X, labels, episode_ids)   # Scatter.update for many episodes at once
# nw = Σ(n_c - 1) over classes with n_c >= 2, nb = Σ C(C-1)/2 per episode, as Scatter counts them
W, e = gpu.call("linalg.adapter", Sw_total, Sb_total, nw=nw, nb=nb, r=32)      # Scatter.adapter
P, W = gpu.call("linalg.rls", P, W, X_new, Y_new)      # RLS block update; P = I/λ, W = 0 to start
S = gpu.call("linalg.kernel_ridge", Fs, Yonehot, Fq, ridge=0.15)   # [B, ns, D], [B, ns, C], [B, nq, D]
V = gpu.call("linalg.pool", table_ref, ids, offsets, scale=1/500)  # astra's encode(): pooled, L2-normalised
scores, argmax = gpu.call("hashed.score", w_ref, feats_u64, nf, bits=22, nclass=K)
w, u = gpu.call("hashed.update", w, u, feats_u64, cls, d, c, nf, bits=22)
```

Fallback: `gpud.cpu` has a numpy version of each (used automatically). Batch episodes: `linalg.scatter`
and `linalg.kernel_ridge` take thousands of episodes per call; a per-episode call costs more in overhead
than the work.

## (b) Grid programs: ARC-1/2 agent

```python
from gpud.kernels.grids import pack_tasks, unpack_predictions
res, info = gpu.call("grids.search", *pack_tasks(tasks), depth=3, max_solutions=6, info=True)
sols = unpack_predictions(info, res)      # task index -> [(cost, program, [test predictions])]
```

Same result as `arcsolve.search.search(train_in, train_out, test_in, max_depth=depth,
transforms=<the 46 ops in gpu/tdsl.py order>, max_solutions=...)` with `VALUE = {}` and without the
KEEP shape heuristic (an exhaustive search: it finds everything the CPU search finds, and more when KEEP
would have pruned). Costs match (`depth + 0.5·map changes + 1.5 LOO`). Send 100-400 tasks per call.
`grids.apply` runs one op over many grids. No CPU fallback in gpud.cpu: call the agent's own search.

## (c) Typed programs: ICL library

```python
from gpud.kernels.typed import pack
arrays, cpu_only = pack([(examples, query), ...])      # ints and lists of ints; other tasks listed in cpu_only
res, info = gpu.call("typed.search", *arrays, depth=2, info=True)
for r in info["results"]:   # {"task", "reached", "depth", "program" (first op first), "answer"}
    ...
# info["overflow"]: tasks where a value passed 2^62 in a state that would be expanded: solve those on the CPU
```

Same as `ComposeSolver(ops=<num:* and list:* of base_ops()>, fitters={}).states(xs, ys)`: whether the
targets are reached, by which program, and its value on the query. Depth 3 is exhaustive (the CPU default
beams depth 3 to 60 states, so depth-3 programs can differ from the default CPU run; they match
`beam=∞, max_states=∞`). Fitted steps (`fit:*`) and string/grid ops stay on the CPU. No CPU fallback in
gpud.cpu: call icl.compose.

## (d) Synthetic grid games: ARC-3 agent

```python
first_clear, info = gpu.call("games.rollout", grids, pos, energy, keymap, actions, palette,
                             steps=200, render=True, info=True)
# or leave actions out for uniform random play with params seed; return_state=True adds the final state
```

Same rules and results as `arc3/gpu_synth.py` `Batch.step/render/reset_where` on the same actions.

## (e) n-gram counts and BM25

```python
keys, next_byte, counts = gpu.call("text.ngram_counts", data_u8, k=6)   # exact, byte LM context hash
top_ids, top_scores = gpu.call("text.bm25", indptr, term_ids, tf, qptr, qterms, idf, topk=10)
```

## Measured speedups (GPU runs Jan 1, 13:46-14:04; `results/REPORT.md`, `results/qualify.jsonl`)

Every workload gave the same results as the agent's own CPU code (floating point: relative error shown).
"CPU-s" is the CPU reference's process time, the fair comparison; "CPU wall" is what an agent waits on this
machine at load 30-50. GPU run is the service's own measured run time (warm). The card never had less than
1,085 MB free during these runs, and no job needed an out-of-memory retry.

| kernel | workload | identical | CPU (agent's code) | GPU run | speedup: CPU-s / GPU run | CPU wall / GPU run | peak MB | card free min MB |
|---|---|---|---|---|---|---|---|---|
| typed.search | tasks 2000, depth 2 | 1999/1999 (1 overflow→CPU) | 7.53 CPU-s (40.55 s wall) | 2.559 s | 2.9x | 15.8x | 81 | 1229 |
| typed.search | tasks 300, depth 3 | 300/300 | 9.37 CPU-s (51.66 s wall) | 1.711 s | 5.5x | 30.2x | 80 | 1229 |
| typed.search | tasks 1000, depth 3 | 999/999 (1 overflow→CPU) | 33.10 CPU-s (173.62 s wall) | 6.244 s | 5.3x | 27.8x | 125 | 1165 |
| grids.search | tasks 399, depth 2, source train | 399/399 | 15.83 CPU-s (94.64 s wall) | 9.715 s | 1.6x | 9.7x | 157 | 1137 |
| grids.search | tasks 400, depth 2, source train-s0.jsonl | 400/400 | 10.47 CPU-s (60.85 s wall) | 10.315 s | 1.0x | 5.9x | 140 | 1137 |
| grids.search | tasks 60, depth 3, source train | 60/60 | 44.61 CPU-s (256.53 s wall) | 11.576 s | 3.9x | 22.2x | 161 | 1137 |
| grids.search | tasks 200, depth 3, source train-s0.jsonl | 200/200 | 78.40 CPU-s (395.81 s wall) | 49.816 s | 1.6x | 7.9x | 167 | 1135 |
| linalg.gram f64 | items 20000, note d=1792 fp64 vs agent SuffRidge.update | rel err 1.6e-15 | 3.46 CPU-s (7.41 s wall) | 0.490 s | 7.1x | 15.1x | 98 | 1135 |
| linalg.gram f32 | items 20000, note d=1792, fp32 on GPU vs fp64 CPU | rel err 7.8e-07 | 3.46 CPU-s (7.41 s wall) | 0.188 s | 18.4x | 39.3x | 125 | 1135 |
| linalg.ridge | items 1, note d=1792 vs SuffRidge.solve | rel err 3.6e-15 | 0.97 CPU-s (2.05 s wall) | 0.199 s | 4.9x | 10.3x | 81 | 1135 |
| linalg.ridge sweep | items 8, note d=1792, 8 lambdas | rel err 5.0e-15 | 7.66 CPU-s (15.47 s wall) | 1.486 s | 5.2x | 10.4x | 130 | 1135 |
| linalg.scatter | items 2000, note 2000 support sets x 10 rows, d=1792 vs Scatter.update | rel err 1.2e-14 | 410.89 CPU-s (1640.60 s wall) | 0.750 s | 547.7x | 2186.8x | 181 | 1107 |
| linalg.adapter | items 1, note d=1792 vs Scatter.adapter (|W|) | rel err 3.7e-13 | 48.73 CPU-s (98.24 s wall) | 0.478 s | 102.0x | 205.7x | 230 | 1085 |
| linalg.kernel_ridge | items 5000, note 10 support x 1792 vs kernel_ridge_predict per episode | rel err 3.9e-07 | 0.43 CPU-s (3.14 s wall) | 0.605 s | 0.7x | 5.2x | 154 | 1085 |
| linalg.rls | items 20000, note d=512, blocks of 256 (numpy reference) | rel err 1.0e-13 | 34.85 CPU-s (68.50 s wall) | 0.392 s | 89.0x | 174.9x | 41 | 1085 |
| hashed.score | items 50000, note 80 features x 80 classes, 2^22 table, numpy reference | rel err 3.7e-07 | 13.42 CPU-s (105.46 s wall) | 0.165 s | 81.3x | 639.4x | 163 | 1085 |
| text.ngram_counts | k 3 | True | 7.91 CPU-s (41.77 s wall) | 0.857 s | 9.2x | 48.7x | 163 | 1085 |
| text.ngram_counts | k 6 | True | 7.55 CPU-s (41.81 s wall) | 0.933 s | 8.1x | 44.8x | 163 | 1085 |
| text.ngram_counts | k 11 | True | 7.40 CPU-s (38.22 s wall) | 1.328 s | 5.6x | 28.8x | 163 | 1085 |
| text.ngram_counts | k 24 | True | 7.65 CPU-s (39.39 s wall) | 1.973 s | 3.9x | 20.0x | 163 | 1085 |
| text.bm25 | docs 20000, queries 500 | True |  CPU-s (62.71 s wall) | 0.163 s | n/a | 385.1x | 161 | 1085 |
| games.rollout | games 4096, steps 200 | True | 29.21 CPU-s ( s wall) | 0.695 s | 42.0x | n/a | 62 | 1230 |

How to read it:
- **Big wins (dense fp64 algebra, counting, simulation):** the continual agent's scatter statistics 548x
  (411 CPU-s to 0.75 s), its adapter 102x, RLS 89x, hashed perceptron scores 81x (against numpy; the parser's
  C core is faster than numpy, so its real gain is smaller), games 42x, BM25 far faster than a Python
  postings loop, n-gram counts 4-9x. XᵀX 7x in fp64, 18x in fp32; ridge solves about 5x.
- **Searches:** ICL typed search 3-5.5x in CPU time (16-30x in wall time); ARC grid search 1.0-3.9x in CPU
  time (6-22x in wall time). Both are limited by kernel launches from a Python thread on a loaded 4-core
  machine; they pay by freeing the CPU (the agents' searches run at 15-20% of a core under this load) and
  grow with the number of tasks per call. Send hundreds of tasks per call.
- **Not worth it:** few-shot kernel ridge (0.7x): each episode is tiny, and sending 360 MB of features over the
  socket costs more than the work. Keep it on the CPU unless the features are already on the GPU (`gpu.ref`).
- The ARC op set (46 ops) and ICL op set (38 int/list ops) are subsets of what the agents search; results are
  identical on those subsets.

History: the first GPU run (10:53) measured only typed.search; every other kernel ran out of memory inside
the cap (the cap held). Since then every kernel chunks from measured peaks with retry at half size, and each
kernel was rehearsed at full size on the CPU device with a simulated 278 MB pool before the second run
(`results/rehearsal_cpu_sim278.jsonl`, peaks 11-188 MB). The games kernel failed its first GPU attempt
(CUDA-graph capture rejected a host scalar) and passed after a fix at 14:04.
