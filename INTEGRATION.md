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

## Status of the measurements (Jan 1, 14:00)

**First GPU run (10:53, teacher paused):** only typed.search was measured: 3.5x at depth 2 (2,000 tasks) and
8.0x at depth 3 (300 tasks), identical results. Everything else hit CUDA out-of-memory inside the 286 MB cap
(the cap held: the card never went below 1.08 GB free). Cause: kernels sized chunks from rough formulas and
kept whole inputs, frontiers and outputs on the GPU, and a failed allocation failed the whole job.

**Fixed since:** every kernel now goes through `Ctx.run_chunks` (measured bytes per item, half the live
allowance, retry at half size with rollback on out-of-memory, outputs and frontiers on the host; see
README), the allocator uses expandable segments, and `qualify_all.sh` runs each workload separately and
records failures instead of stopping.

**Rehearsed without the GPU:** every kernel ran on the CPU-device build with a simulated 278 MB pool (every
tensor counted, out-of-memory raised past 278 MB, as on the card). `results/rehearsal_cpu_sim278.jsonl`:

| kernel | workload | result vs agent code | peak MB (of 278) | OOM retries |
|---|---|---|---|---|
| typed.search | 2,000 tasks d2 / 300 d3 / 1,000 d3 | identical (1 task overflow → CPU in each 2,000/1,000 set) | 66 / 65 / 112 | 0 |
| grids.search | 100 ARC training d2, 100 generated d2, 15 training d3, 30 generated d3 | identical, all | 56 / 40 / 129 / 146 | 0 |
| linalg.gram | 20k x 1792, fp64 / fp32 | 7e-16 / 3e-7 | 92 / 145 | 0 |
| linalg.ridge | d=1792, 1 λ / 8 λ | 8e-16 / 1e-15 | 49 / 99 | 0 |
| linalg.scatter | 2,000 support sets, d=1792 | 1.2e-14 | 188 | 0 |
| linalg.adapter | d=1792 | 3.9e-13 | 98 | 0 |
| linalg.kernel_ridge | 5,000 episodes | 3.9e-7 (the agent's code is float32) | 139 | 0 |
| linalg.rls | 20k rows, d=512 | 9.5e-14 | 11 | 0 |
| hashed.score | 50k rows x 80 x 80, 2^22 table | 3.7e-7 | 146 | 0 |
| games.rollout | 4,096 games x 200 steps, render | identical | 48 | 0 |
| text.ngram_counts | 8 MB, k = 3, 6, 11, 24 | identical | 157-160 | 0 |
| text.bm25 | 500 queries x 20k docs | identical scores | 99 | 0 |

The grid searches were rehearsed with fewer tasks than the GPU workloads (CPU torch is too slow for 400 tasks
at depth 3); their memory per chunk is bounded the same way, and the seen sets are counted as a fixed cost.

**Next:** one more GPU window for `tools/qualify_all.sh` (armed through `tools/auto_qualify.sh`; the
coordinator's pause script waits for it).

CPU baselines the GPU runs will be compared against (the agents' own code, one process, nice 10, under the
machine's normal load of 35-50; process time is the fair number, wall time is what an agent waits):

| workload | agent's CPU code | CPU-s | wall s |
|---|---|---|---|
| 20k rows, d=1792: XᵀX, XᵀY | continual SuffRidge.update | 3.5 | 7.4 |
| ridge solve, d=1792 (one λ / 8 λ) | SuffRidge.solve / numpy | 1.0 / 7.7 | 2.1 / 15.5 |
| scatter, 2,000 support sets x 10 words, d=1792 | continual Scatter.update | **410.9** | **1640.6** |
| scatter adapter, d=1792 | Scatter.adapter | 48.7 | 98.2 |
| few-shot kernel ridge, 5,000 episodes | kernel_ridge_predict | 0.43 | 3.1 |
| RLS, 20k rows, d=512, blocks of 256 | numpy | 34.9 | 68.5 |
| hashed perceptron scores, 50k rows x 80 feats x 80 classes | numpy (the parser's C core is faster) | 13.4 | 105.5 |
| grid search depth 2, 399 ARC training tasks | arcsolve.search, exhaustive settings | 15.8 | 94.6 |
| grid search depth 2, 400 generated tasks (gen train-s0) | arcsolve.search | 10.5 | 60.8 |
| grid search depth 3, 60 ARC training tasks | arcsolve.search | 44.6 | 256.5 |
| grid search depth 3, 200 generated tasks | arcsolve.search | 78.4 | 395.8 |
| ICL DP depth 2, 2,000 int/list tasks | icl.compose ComposeSolver.states | 7.5 | 40.6 |
| ICL DP depth 3 (exhaustive), 300 / 1,000 tasks | ComposeSolver.states, beam off | 9.4 / 33.1 | 51.7 / 173.6 |
| 4,096 games x 200 steps with 64x64 render | arc3 gpu_synth.Batch on CPU | 29.2 | 214.8 |

Expectations, to be confirmed or refuted by the run: the continual agent's scatter statistics (410 CPU-s) and
adapter (49 CPU-s) are dense fp64 products and eigensolves that the GPU should do in seconds; the grid and ICL
searches are launch-bound on a 4-core machine at load 40, so they pay only with hundreds of tasks per call;
few-shot kernel ridge is too small per episode to gain after sending 360 MB of features over the socket.
