# nonneural-gpu: one shared GPU service for the no-neural system

The no-neural agents do a lot of array work (sufficient statistics, program search, game simulation) on a
4-core CPU that runs at load 30-50, while the RTX 3090 beside Glimmer sits at a few per cent. Each Python
process that touches the GPU costs about 300 MB of CUDA context, and only about 1.2-2 GB is free beside
Glimmer. gpud is one persistent process with one CUDA context that takes batched jobs from every agent over a
Unix socket. No neural network runs in it: the kernels are linear algebra, grid and value programs, game rules
and counting.

## Design

```
agents (any Python with numpy)                         gpud (one process, one CUDA context)
  gpud.client.GPU.call(kernel, arrays, params)  ──►  socket ─► connection threads ─► bounded job queue
        │  retries while starting / busy / restarting                                 (backpressure:
        │  CPU fallback (gpud.cpu) if the service                                      64 jobs, 1 GB)
        │  can't be reached in time                                                      │
        │  resident inputs (Ref): re-sent if lost                                 one GPU worker thread
        ▼                                                                        (merges small queued jobs
  results + metrics (run time, items/s, occupancy,                               of the same kind: ridge)
  peak memory, free-memory minimum)                                                      │
                                                          memory governor ◄── watchdog (free memory, 2/s)
                                                          chunk sizes, pause, release  │
                                                          var/jobs.jsonl  var/events.jsonl  var/status.json
```

* **Launch.** Only through `nonneural-lm/jobs/gpu_run.sh 600 ...` (it waits until Glimmer is healthy and
  NEED_MB + 1024 MB is free, and reserves the memory for the first 120 s). `python -m gpud.client start` does
  this in the background; the client also does it by itself on the first call when the service is down.
  NEED_MB = 600 is honest: the CUDA context with cuBLAS/cuSOLVER loaded measured 322 MB on this card (read
  from nvidia-smi for the service's own pid at start), and the pool (278 MB) is capped with `torch.cuda.set_per_process_memory_fraction`.
* **Memory beside Glimmer.** The work allowance is `min(pool, held + free_on_card - 600 MB - 64 MB) × scale`,
  so the service only grows into memory that leaves 600 MB free. A watchdog reads free memory twice a second:
  below 600 MB it empties the cache and halves `scale`; if the allowance falls under 16 MB, kernels pause at
  their next chunk boundary until memory returns; `scale` recovers slowly with hysteresis. The allocator uses
  expandable segments (less fragmentation under a small cap). After 5 s idle the cache is released (only the
  context stays); after 10 min idle the process exits.
* **Chunking (every kernel).** `Ctx.run_chunks` sizes each chunk as half of (allowance − what the job already
  holds − the kernel's fixed per-chunk cost) divided by the bytes per item. The bytes per item start from the
  kernel's estimate and are then measured (peak allocated during the chunk, fixed cost taken out), growing at
  most 2× per chunk. A chunk that runs out of memory is undone (kernels with state roll it back: seen sets,
  solutions, frontier pieces, perceptron weights), the cache is released and it is retried at half the size;
  only a single item that doesn't fit fails the job. Chunk outputs and search frontiers are kept on the host,
  not the GPU. The job's `oom_retries` and `peak_mb` are in its metrics.
* **Rehearsal without a GPU window.** `python -m gpud.server --device cpu --sim-pool-mb 278` runs the same
  kernels on the CPU with every tensor's memory counted (a dispatch-mode tracker, `registry.SimCap`) and an
  out-of-memory error past 278 MB, exactly where the card's capped allocator would raise it. Every kernel was
  run this way at full workload size before the GPU run (peaks and results below).
* **Jobs.** Each request names a kernel, its params and its input arrays (raw bytes, no pickle). Kernels are
  pure functions of their inputs, so a request can be resent after a restart; state (XᵀX, RLS P, weights) stays
  with the client. Large inputs used repeatedly can be kept on the GPU by content hash (`gpu.ref`).
* **Shutdown and notification.** SIGTERM/SIGINT, an idle timeout or a `shutdown` request stop the listener; an
  in-flight job stops at its next chunk boundary and queued jobs are answered `shutdown` (the client resends
  after a restart). Every job's outcome (ok / error / oom / shutdown) goes back to its caller and into
  `var/jobs.jsonl`; start, stop, crash, pause, shrink and resume go to `var/events.jsonl`; `var/status.json`
  says ready / stopped / crashed with the reason.
* **Instrumentation.** Every job is measured in the service's normal path: run time, queue time, items and
  items/s (kernel-defined: rows, grid evaluations, value evaluations, game steps), batch occupancy, chunks,
  peak allocated memory, the card's free-memory minimum, and the governor's scale. The numbers in
  INTEGRATION.md come from these records (`results/qualify.jsonl` holds the CPU side of each comparison).

## Standing service (round 2)

* `tools/gpud_service.sh start` creates transient user units: `gpud.socket` listens on
  `/run/user/1001/nonneural-gpu/gpud.sock`; the first connection starts `gpud.service`, which runs
  `gpu_run.sh 600 … -m gpud.server` (so the launcher's wait-for-room gate and reservation apply to every start).
  gpud exits after 10 idle minutes (the context is freed) and the socket starts it again on demand.
  `Restart=on-failure` with backoff 15 s → 15 min; gpu_run giving up after 2 h (exit 75) is not a failure.
  A stop that isn't clean runs `tools/gpud_stopped.sh` (desktop notification + `var/notifications.log`).
  The units are transient (nothing written to ~/.config; gone at reboot); making them permanent is a
  one-line `systemctl --user` unit file, left for Trevor to decide.
* Fair queue: one FIFO per client; the next job comes from the waiting client with the least GPU time in the
  last minute or so (exponential decay, half-life 60 s). Per-client accounting (jobs, GPU seconds, queue wait,
  refusals) in `var/accounting.json`; clients log their CPU fallbacks to `var/fallbacks.jsonl`;
  `python -m gpud.client clients` prints both, with the fallback rate.
* Admission: before each job the card's free memory is read again; the job starts only if the allowance
  (which keeps 600 MB free) has room for its declared minimum (`min_mb`); otherwise it waits, and is refused
  at its deadline (`timeout`, default 60 s); the client then runs its CPU path. A refusal is logged and sends
  at most one notification per 10 minutes.
* Clients don't wait for a service that isn't up: they poke the socket (starting it) and run the CPU path at
  once (`wait=0` default), using the GPU from the next call on.
* Coexistence: with the distill teacher running (~440 MB), free memory is ~1.3 GB, below gpu_run's gate for
  gpud (600 + 1024 MB), so gpud doesn't start and every client runs on the CPU, logged. Once running, gpud
  never takes memory below the 600 MB floor; the teacher's own gate (460 + 1024 MB) then fails while gpud
  holds its context, until gpud's 10-minute idle exit.

## Kernels

| | kernel | what it does |
|---|---|---|
| a | `linalg.gram` | XᵀX, XᵀY (row weights optional), streamed in chunks; float64 by default |
| a | `linalg.scatter` | within/between-class scatter for many labelled episodes at once (closed form for the between part) |
| a | `linalg.ridge` | (A + λI)⁻¹B for one system, a λ sweep, or a batch; small queued ridge jobs are merged |
| a | `linalg.rls` | recursive least squares by Woodbury blocks (exactly ridge on all rows so far) |
| a | `linalg.adapter` | the continual agent's scatter adapter (two eigh + cholesky) |
| a | `linalg.kernel_ridge` | few-shot kernel ridge for thousands of episodes in one batched solve |
| a | `linalg.pool` | bag-of-rows pooling of table rows (astra's encode) |
| a | `linalg.perceptron_score`, `linalg.perceptron_epoch` | dense multi-class perceptron scoring and (mini-)batch updates |
| a | `hashed.score`, `hashed.update` | the structure parser's hashed averaged perceptron (core.c fin/score/update) |
| b | `grids.search` | breadth-first search over the ARC agent's 46 grid ops for many tasks at once, same semantics as arcsolve.search |
| b | `grids.apply` | one op on many grids |
| c | `typed.search` | the ICL DP (icl.compose states) over 38 int/list ops for many tasks at once |
| d | `games.rollout` | the ARC-3 agent's synthetic keyboard games, sync-free step captured as a CUDA graph |
| e | `text.ngram_counts` | exact (context, next byte) counts with the byte LM's context hash |
| e | `text.bm25` | BM25 top-k for many queries over a sparse document block |

The service also answers `reload` (re-import the kernel modules without giving up the GPU slot) and
`stats`. It forces cuSOLVER for linear algebra: with PyTorch's default, the first eigh went to MAGMA, took
32 s and about 1.1 GB outside the caching allocator (the card's free memory fell to 274 MB for two minutes
on Jan 1, 08:55-08:57; no other job was running then). With cuSOLVER the start and eigh at d = 64, 512 stay
inside the cap.

Agent-facing usage, CPU fallbacks and measured speedups: INTEGRATION.md.

## Files

`gpud/server.py` (service), `gpud/memory.py` (governor), `gpud/protocol.py` (framing), `gpud/registry.py`
(kernel registry, job context), `gpud/client.py` (client, start/stop/status CLI), `gpud/cpu.py` (numpy
fallbacks), `gpud/kernels/*.py`, `tests/` (each kernel against the agent's own CPU code), `tools/`
(qualification on the agents' real sizes), `results/qualify.jsonl`, `var/` (logs, status; not committed).
