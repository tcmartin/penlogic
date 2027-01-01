# Using gpud from an agent

```python
import sys; sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-gpu")
from gpud.client import GPU
gpu = GPU("my-agent")           # the name shows in var/jobs.jsonl
A, B = gpu.call("linalg.gram", X, Y)
```

* Needs only numpy in the caller's Python. Don't import torch or touch CUDA in the agent: that costs a
  second 300 MB context. Don't launch your own GPU job for work the service covers.
* The first call starts the service if it is down (through `gpu_run.sh 700`, which may wait for room beside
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
scores, argmax = gpu.call("hashed.score", w_ref, feats_u64, nf, bits=22, nclass=K, return_scores=True)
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

MEASUREMENTS
