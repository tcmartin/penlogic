"""Kernel registry and the per-job context kernels run in."""
import time
import weakref

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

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


OOM = torch.OutOfMemoryError


class CudaMem:
    """Allocated bytes and peaks from the CUDA caching allocator."""

    def __init__(self, device):
        self.device = device

    def used(self):
        return torch.cuda.memory_allocated(self.device)

    def reset_peak(self):
        torch.cuda.reset_peak_memory_stats(self.device)

    def peak(self):
        return torch.cuda.max_memory_allocated(self.device)

    def release(self):
        torch.cuda.empty_cache()


class NoMem:
    """Plain CPU device: nothing measured (chunk sizes come from the estimates alone)."""

    def used(self):
        return 0

    def reset_peak(self):
        pass

    def peak(self):
        return 0

    def release(self):
        pass


class SimCap(TorchDispatchMode):
    """CPU-device stand-in for the GPU's capped allocator: counts the bytes of live tensor storages created by
    torch ops and raises OutOfMemoryError past `cap`, like set_per_process_memory_fraction does on the card.
    Lets every kernel run at full workload size under the real budget without a GPU window."""

    def __init__(self, cap_bytes):
        super().__init__()
        self.cap = cap_bytes
        self.refs = {}
        self.cur = 0
        self.max = 0
        self.ooms = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor):
                self._track(t)
        if self.cur > self.cap:
            self.ooms += 1
            over = self.cur
            del out, t
            raise OOM(f"SimCap: CUDA out of memory (simulated): {over >> 20} MiB live, {self.cap >> 20} MiB allowed")
        return out

    def _track(self, t):
        try:
            st = t.untyped_storage()
            ptr, nb = st.data_ptr(), st.nbytes()
        except Exception:
            return
        if nb == 0:
            return
        if ptr in self.refs:
            self.refs[ptr][0] += 1
        else:
            self.refs[ptr] = [1, nb]
            self.cur += nb
            self.max = max(self.max, self.cur)
        weakref.finalize(t, self._release, ptr)

    def _release(self, ptr):
        r = self.refs.get(ptr)
        if r is None:
            return
        r[0] -= 1
        if r[0] <= 0:
            self.cur -= r[1]
            del self.refs[ptr]

    # the Mem interface
    def used(self):
        return self.cur

    def reset_peak(self):
        self.max = self.cur

    def peak(self):
        return self.max

    def release(self):
        import gc
        gc.collect()


class Ctx:
    """What a kernel sees: the device, the memory governor and the job's metrics."""

    def __init__(self, device, gov, cancelled=lambda: False, mem=None, sim=False):
        self.device = device
        self.gov = gov
        self.mem = mem or (CudaMem(device) if device.type == "cuda" else NoMem())
        self.sim = sim
        self.oom_retries = 0
        self.job_peak = 0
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
        return self.gov.rows_for(bytes_per_row, fixed, resident + self.mem.used(), lo, hi)

    def headroom(self):
        """Bytes one chunk may still allocate: the governor's live allowance minus what this job holds."""
        return max(0, self.gov.allowance() - self.mem.used())

    def run_chunks(self, n, body, est, fixed=0, lo=1, hi=None, safety=0.5, on_oom=None, grow=2.0):
        """Run body(s, e) over [0, n) in chunks sized from the live allowance. The bytes per item start at the
        estimate `est` and are then measured (peak allocated during a chunk / its items); a chunk that runs out
        of memory is undone by on_oom() (if given), the cache is released, and it is retried at half the size.
        body must not keep results of a chunk that raised. Returns the measured bytes per item."""
        per = float(max(1, est))
        s = 0
        last = None                 # size of the last chunk (successful or not)
        ok_size, ok_room = None, None   # the last size that fitted, and the room it had
        while s < n:
            self.checkpoint()
            room = self.headroom() * safety - fixed
            size = int(room // per) if room > 0 else 1
            if ok_size is not None and room > 0:
                # a size that just fitted still fits if the room hasn't shrunk (guards against fixed costs
                # the kernel didn't declare being counted per item, which would shrink chunks to nothing)
                size = max(size, int(ok_size * min(1.0, room / max(1.0, ok_room))))
            if last is not None:
                size = min(size, int(last * grow) + 1)
            size = max(lo, size)
            if hi is not None:
                size = min(size, hi)
            size = max(1, min(size, n - s))
            base = self.mem.used()
            self.mem.reset_peak()
            try:
                body(s, s + size)
            except OOM:
                if on_oom is not None:
                    on_oom()
                self.oom_retries += 1
                self.mem.release()
                if size <= 1:
                    raise
                per = max(per, (self.headroom() * safety) / max(1, size // 2))
                last = max(1, size // 2)
                ok_size = None
                continue
            pk = self.mem.peak() - base
            self.job_peak = max(self.job_peak, self.mem.peak())
            if pk > fixed:     # per-item bytes from the measured peak, the kernel's fixed per-chunk cost taken out
                per = max((pk - fixed) / size, 1.0)
            ok_size, ok_room = size, max(1.0, room)
            last = size
            s += size
        return per

    # ---------------------------------------------------------------- transfers
    def t(self, a, dtype=None):
        """numpy (or torch) -> tensor on the device (a real copy when memory is simulated, so it is counted)."""
        if isinstance(a, torch.Tensor):
            x = a.to(self.device, non_blocking=True)
        else:
            x = torch.from_numpy(np.ascontiguousarray(a)).to(self.device, non_blocking=True)
        if self.sim:
            x = x.clone()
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
