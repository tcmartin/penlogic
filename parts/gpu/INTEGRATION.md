# Using gpud from an agent

**Round 2 (Jan 1, afternoon):** gpud is a standing, on-demand user service (`tools/gpud_service.sh start`:
systemd socket activation, launched through gpu_run.sh 600, restart with backoff, notifications), with a fair
per-client queue, admission control (free memory re-read before every job; queue, then refuse, never grow)
and per-client accounting (`python -m gpud.client clients`). Calls that can't be served within their timeout
run the caller's CPU path and are logged. The three heaviest consumers have adapters: see "Consumers" and
docs/PATCH-NOTES.md.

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


## Consumers: adapters and end-to-end results (round 2)

Whole jobs of each consumer's own workload, after warm-up, CPU path vs gpud path, outputs compared
(`tools/e2e.py`, records in `results/e2e.jsonl`). The machine ran at load 38-48 throughout; every process ran at
nice 10, so wall times carry a lot of scheduling noise. Process time (CPU seconds the agent spends) is the
steadier number; for the GPU path it is the client's own CPU time plus the service's run time.

| consumer | workload (theirs) | outputs | CPU path | gpud path | whole-job wall | agent CPU freed |
|---|---|---|---|---|---|---|
| ARC (grids.search) | 500 tasks from gen.make.stream("train"), depth 3 over the 46 ops | identical 500/500 | 1,691 s wall, 264.6 CPU-s | 185.7 s wall (service 176 s, client 0.9 CPU-s) | **9.1x** | 264.6 → 0.9 CPU-s |
| ICL (typed.search states) | compose_bench number/list templates, 1,744 tasks, ComposeSolver dp2 over the 38 base int/list ops | identical 1,744/1,744 | 192.3 s wall, 24.8 CPU-s | 164.4 s wall (service 17.3 s, client 4.9 CPU-s) | 1.2x | 24.8 → 4.9 CPU-s (5.1x) |
| continual (scatter, adapter) | bench.weights_stream part A (whole job) | identical (every accuracy row, gate decision, cross-domain row; stats to 1e-15) | 5,120 s wall, 1,940 CPU-s | 1,159 s wall (service 36 s GPU, 52 jobs; client 422 CPU-s) | **4.4x** | 1,940 → 422 CPU-s (4.6x) |

Notes:
- ARC: the whole job is the search; the agent's process does almost nothing while the service works.
- ICL: the service does the DP in 17 s; what's left is the solver's own CPU work after the states (fitters,
  leave-one-out, ranking), which stays on the CPU. The production solver (`compose_solver(pool=True)`) is
  not covered (mined string ops, learned costs, depth-3 beam); `GpuStates.why_not` says so and it runs on
  the CPU.
- continual: on the CPU, the adapter's eigh (about 110 s each at d=1792) and the scatter updates are most of
  the cost; what remains (422 CPU-s) is classify() per test episode and the leave-one-out mixture statistics,
  which stay on the CPU. Both continual runs ran in their own systemd scopes (same niceness), so their wall
  times compare; the ARC and ICL GPU runs ran in the session's cgroup with a smaller CPU share than their
  baselines, so those wall speedups are conservative.
- Fallbacks during these runs: 0 for all three consumers (`python -m gpud.client clients`). One other agent
  (client "penlogic-code") already used the service on its own during the window.

### Launch-bound searches: what was tried

grids.search now has a CUDA-graph path (`graph=True`): all 46 ops with their hashes and checks for a chunk
captured once and replayed (one launch per chunk instead of ~4,000), rows padded into fixed buckets, fill_enclosed
with a fixed-step flood (chunks where it hasn't converged are redone eagerly). Identical results on all four
workloads. It is not faster, so it is off by default:

| workload | eager (first-demonstration filter) | graph, 512-1,024-row chunks | graph, up to 8,192 rows | graph for inner depths only |
|---|---|---|---|---|
| 60 ARC training tasks, depth 3 | 18.3 s (11.6 s in round 1) | 31.1 s | 31.0 s | 23.8 s |
| 200 generated tasks, depth 3 | 47.0 s (49.8 s) | 60.7 s | 46.6 s | |
| 399 ARC training tasks, depth 2 | 9.7 s (round 1) | 15.0 s | 13.6 s | |

Chunk count stopped mattering (148 → 39 chunks, same time): the search is bound by GPU memory traffic in the
int64 hashing and colour-map histograms (about 300,000 grid evaluations per second ≈ 280 M cells/s with ~80
full passes each), and the graph path must evaluate every child in full where the eager path first drops
children that fail the first demonstration (3.6x fewer evaluations at the last depth). The next real gain needs
a fused kernel (one pass per op computing output, hash and histogram, e.g. in Triton), not fewer launches.

## Round 3 (Jan 1, evening)

### Fused grid kernel (`gpud/kernels/fusedgrid.py`, Triton)

One program per state reads each output grid once and produces: both 64-bit hashes (full and
demonstration-only), validity, the ARC colour-map check (presence bits for (output colour, target colour)
pairs, consistency, test rows mapping to 0-9), the CPU search's first-demonstration test, and for ICL the exact
reach and ComposeSolver._grid_score closeness (including its boolean-matmul quirk: any shared colour counts as
1). It replaces about 100 int64 tensor passes per op call. Used by grids.search by default (`fused=False` turns
it off).

Identical results: compiled kernel vs tensor path inside the service, 399 ARC training tasks x 46 ops, 0
mismatches on every field; Triton interpreter on the CPU, ARC and ICL fields, 0 mismatches; grids.search with
the kernel identical to the agent's CPU search on all four workloads (and the ARC end-to-end job 500/500).

| workload (GPU, same window) | fused | eager (round 2) | fused speedup | grid evaluations/s (fused) |
|---|---|---|---|---|
| 399 ARC training tasks, depth 2 | 5.8 s | 8.2 s | 1.42x | 108,000 |
| 400 generated tasks, depth 2 | 6.9 s | 8.6 s | 1.25x | 66,000 |
| 60 ARC training tasks, depth 3 | 12.7 s | 13.3 s | 1.04x | 142,000 |
| 200 generated tasks, depth 3 | 33.6 s | 34.2 s | 1.02x | 116,000 |

ARC end-to-end (500 generated tasks, depth 3): 99.7 s whole job (load 28), against 1,691 s for the CPU path
measured earlier at load 46; outputs identical.

**Where the time goes now** (torch profiler inside the service, 60 tasks depth 3): with the fused kernel the
GPU is busy 1.4 s of 37.6 s (77,000 kernel launches); without it 4.2 s of 58.8 s (118,000 launches). So the
search is launch- and host-bound, not bandwidth-bound: my round-2 explanation was wrong. The fused kernel cut
GPU time 3x but the wall time only a little, because the ops themselves (~20 torch launches each) and the
per-chunk host work (the last depth's per-op gathers) dominate. Next step, implemented but not yet qualified: the
graph path at every depth with the fused kernel inside it (one replay per chunk, `graph=True`; the default
path is still the qualified fused eager one). Its CPU-interpreter identity test was too slow to finish under
this load; `tools/round3b_gpu.sh` measures it against the fused eager path in the next window.

### What gpud actually needs beside the teacher (evidence for Trevor's margin decision)

Sampled every 0.5 s for 8 minutes of gpud work (results/gpu_samples.tsv), teacher paused:
- card 24,144 MB; Glimmer 21,798 MB constant; Glimmer + desktop + driver ≈ 22,475 MB (median) → 1,669 MB free
  with neither job running; driver/unattributed use varies by up to +177 MB.
- gpud per process: median 404 MB, peak 524 MB (hard cap 600: 322 context + 278 pool).
- teacher: peak 438 MB by its own 2-second samples (its self-guard is 460 MB).
- Both together: 1,669 − 438 − 524 ≈ **707 MB free** (631 MB with gpud at its cap), above gpud's 600 MB floor
  and the distill watchdog's 600 MB. Under gpu_run's rule (NEED + 1024 free), gpud needs 1,624 MB, and with the
  teacher running only ~1,230-1,310 MB is free, so the two can't take turns within one window. A margin of
  ~600 MB for these two self-guarded jobs (gpud keeps 600 MB free itself; the teacher aborts above its
  declared need) would let them run together with about 100 MB to spare above both floors; driver jitter can
  take that to ~-70 MB for moments (the distill watchdog only acts after two checks 30 s apart).
- Observed risk outside both: during a later joint test (17:25-17:27) short-lived GPU processes that were
  neither gpud nor the teacher (new PIDs every ~2 s, 400-1,024 MB each, about a second each) took free memory
  to 282 MB; gpud shrank and paused within 0.5 s (results/gpu_samples_joint.tsv). I couldn't identify them.

### ICL grid pool (item 2): profile first

Production solver `compose_solver(3, pool=True)`: 818 ops (245 grid, 310 int, 165 list, 98 str), 6 distinct
costs, beam 80 (grid beam 20), anytime budget 40 s. Profile on 40 public ARC training tasks (their grid skill,
`solve()` per task; results/… in scratch): 1,303 s in solve(), of which 659 s in states() (the DP) and 423 s in
applying ops. Op time by family: arc: (vendored ARC transforms) 78%, grid: 17%, gnp: 5%. The top nine ops are
all arc: symmetry searches (objsym8 50 s, symbest_8 39 s, objsym4 33 s, objsymrot 30 s, symbest_4 24 s,
symbest_rot 19 s, mono_rect 14 s, symbest_lr 11 s, maj3 10 s) = 54% of op time. The 46 ops gpud already
mirrors cover 14 of the 127 arc: ops and 3% of op time.

So a GPU grid DP pays only if it carries the symmetry searches (each is a search over ~169 candidate centres ×
symmetry images × cells per grid: a natural batched tensor job) and the DP bookkeeping (236 s) itself; porting
the 46 cheap ops would cover 3%. Not done this round: no ICL integration yet. Plan in docs/PATCH-NOTES.md terms:
(1) port sym_best/obj_sym/sym_about/mono_rect/maj3 as batched kernels (verified against the vendored
transforms op by op); (2) a hybrid DP in the service: GPU ops applied to whole layers with the fused kernel
giving hashes, reach and closeness, CPU ops applied by the client, merged in the DP's order with its costs, the
20-state grid beam chosen on the GPU; (3) fitting, leave-one-out and MDL stay on the CPU. Strings stay on the CPU.

## Round 4 (Jan 1, night)

**Ported ICL grid ops** (`gpud/kernels/symops.py`, kernel `grids.icl_apply`): batched sym_best
(arc:symbest_lr, symbest_4, symbest_8, symbest_rot; also the ud and rotph variants, which ICL's pool dedupes
away) and majority3 (arc:maj3). Identical to ICL's own callables (gridops.arc_ops wrappers over the vendored
transforms, including every None) on 270 grids on the CPU and on 330 grids (all inputs and outputs of the
40-task profile) on the GPU. They cover 24% of the profile's op time (102.6 s of 423 s). **But on the GPU they
are slower than ICL's CPU callables at this size**: 0.45-1.8 s of service run time against 0.23-0.91 CPU-s for
330 grids (0.42-0.58x). The candidate-centre search holds [rows, 169, 900] int64 temporaries, so a chunk takes
only ~9 grids and the job is launch-bound. To pay, it needs a lean formulation (int16 coordinates, one fused
kernel per grid over the 169 centres) and whole DP layers per call. Not ported: objsym8/4/rot (27% of op time;
needs arcsolve's objects() with its ordering) and mono_rect (3%).

**Hybrid DP: not started.** It is the piece that would let any of this reach ICL's search time, and it needs a
faithful re-implementation of ComposeSolver.states() (costs, the 20-state grid beam and the 80-state depth-3
beam, anytime budget, pre-fit route) split between GPU layers and CPU ops. I ran out of room to do it with
proper verification this round; it is the next step for a fresh agent or the ICL agent, building on
grids.icl_apply and the fused kernel's ICL mode (hash, reach, closeness).

**Graph path with the fused kernel inside: failed on the GPU** with an illegal memory access on its first
workload (it had passed only the tensor-path identity test, not the interpreter, which was too slow). It stays
off by default (`graph=False`). A sticky CUDA error poisons the context, so the service now exits with status
70 after answering, and systemd restarts it through gpu_run with backoff. The fused eager path, re-measured in
the same window after the restart: 60 training tasks depth 3 18.6 s, 200 generated depth 3 34.1 s, identical.
