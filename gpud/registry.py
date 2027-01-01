"""Kernel registry and the per-job context kernels run in."""
import time

import numpy as np
import torch

KERNELS = {}


class Kernel:
    def __init__(self, name, fn, batch_key=None, run_batch=None, doc=""):
        self.name, self.fn, self.batch_key, self.run_batch, self.doc = name, fn, batch_key, run_batch, doc


def kernel(name, batch_key=None, run_batch=None):
    """Register fn(ctx, params, *inputs) -> (header dict, [numpy arrays]).

    batch_key(params, inputs) -> hashable or None: queued jobs with the same key may be merged and run by
    run_batch(ctx, [(params, inputs), ...]) -> [(header, arrays), ...] in one GPU pass."""
    def deco(fn):
        KERNELS[name] = Kernel(name, fn, batch_key, run_batch, (fn.__doc__ or "").strip())
        return fn
    return deco


class Cancelled(Exception):
    pass


class Ctx:
    """What a kernel sees: the device, the memory governor and the job's metrics."""

    def __init__(self, device, gov, cancelled=lambda: False):
        self.device = device
        self.gov = gov
        self._cancelled = cancelled
        self.items = 0          # useful work items (kernel-defined: rows, grid-evals, programs x examples, ...)
        self.slots = 0          # batch slots processed, including padding
        self.used_slots = 0     # slots that held real work
        self.chunks = 0
        self.notes = {}
        self.t0 = time.time()

    # ---------------------------------------------------------------- memory and pacing
    def checkpoint(self):
        """Call between chunks: waits while memory is paused, raises Cancelled on shutdown."""
        self.chunks += 1
        if self._cancelled():
            raise Cancelled("service shutting down")
        if not self.gov.wait_ok(self._cancelled):
            raise Cancelled("service shutting down")

    def rows_for(self, bytes_per_row, fixed=0, resident=0, lo=1, hi=None):
        return self.gov.rows_for(bytes_per_row, fixed, resident, lo, hi)

    # ---------------------------------------------------------------- transfers
    def t(self, a, dtype=None):
        """numpy (or torch) -> tensor on the device."""
        if isinstance(a, torch.Tensor):
            x = a.to(self.device, non_blocking=True)
        else:
            x = torch.from_numpy(np.ascontiguousarray(a)).to(self.device, non_blocking=True)
        return x if dtype is None else x.to(dtype)

    @staticmethod
    def np(x):
        return x.detach().cpu().numpy()

    def occupancy(self, used, slots):
        self.used_slots += int(used)
        self.slots += int(slots)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
