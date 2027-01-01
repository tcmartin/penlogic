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

MEASUREMENTS
