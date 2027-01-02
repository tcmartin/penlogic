"""Memory governor: keeps gpud inside its budget and never lets the card's free memory fall below the floor.

Three limits, all in bytes:
  pool      the most this service may hold beyond its CUDA context (the honest NEED_MB minus the context)
  floor     free memory on the card that must remain for Glimmer and others (default 600 MB)
  margin    extra slack kept above the floor when deciding how much more we may take (default 64 MB)

The work allowance at any moment is

    allowance = min(pool, reserved_by_us + free_on_card - floor - margin) * scale

so gpud grows only into memory that would still leave the floor free, and gives memory back as soon as
someone else needs it. A watchdog thread reads the card's free memory twice a second:
  free < floor                -> empty our cache, halve `scale` (down to 1/32), log a "shrink" event
  allowance < min_work        -> pause: kernels wait at their next chunk boundary until memory returns
  free > floor + 256 MB       -> scale recovers by x1.25 every 5 s (hysteresis)
Kernels ask for chunk sizes through `rows_for()` and call `checkpoint()` between chunks.
"""
import threading
import time

import torch

MB = 1 << 20


class Paused(Exception):
    pass


class Governor:
    def __init__(self, device, pool_mb, floor_mb=600, margin_mb=64, min_work_mb=16, log=None):
        self.device = device
        self.cuda = device.type == "cuda"
        self.pool = int(pool_mb * MB)
        self.floor = int(floor_mb * MB)
        self.margin = int(margin_mb * MB)
        self.min_work = int(min_work_mb * MB)
        self.scale = 1.0
        self.log = log or (lambda *a, **k: None)
        self.free = self._read_free()
        self.free_min = self.free
        self.paused = False
        self.shrinks = 0
        self._last_grow = time.time()
        self._stop = threading.Event()
        self._resume = threading.Condition()
        self.thread = None
        if self.cuda:
            total = torch.cuda.get_device_properties(device).total_memory
            # Hard cap for the caching allocator: an allocation past the pool raises OOM instead of taking memory.
            torch.cuda.set_per_process_memory_fraction(min(1.0, (self.pool + 8 * MB) / total), device)

    # ---------------------------------------------------------------- readings
    def _read_free(self):
        if not self.cuda:
            return 1 << 40
        return torch.cuda.mem_get_info(self.device)[0]

    def reserved(self):
        return torch.cuda.memory_reserved(self.device) if self.cuda else 0

    def allowance(self):
        """Bytes this service may hold right now (cache included)."""
        if not self.cuda:
            return self.pool
        room = self.reserved() + self.free - self.floor - self.margin
        return max(0, int(min(self.pool, room) * self.scale))

    def work_bytes(self, resident=0):
        """Bytes a kernel may use for one chunk's working set, beyond tensors it already holds (`resident`)."""
        return max(0, self.allowance() - resident)

    def rows_for(self, bytes_per_row, fixed=0, resident=0, lo=1, hi=None):
        """How many rows fit in one chunk: (work_bytes - fixed) / bytes_per_row, clamped to [lo, hi]."""
        avail = self.work_bytes(resident) - fixed
        rows = int(avail // max(1, bytes_per_row))
        if hi is not None:
            rows = min(rows, hi)
        return max(lo, rows)

    # ---------------------------------------------------------------- watchdog
    def start(self):
        if not self.cuda:
            return
        self.thread = threading.Thread(target=self._watch, name="gpud-watchdog", daemon=True)
        self.thread.start()

    def stop(self):
        self._stop.set()
        with self._resume:
            self._resume.notify_all()

    def _watch(self):
        while not self._stop.wait(0.5):
            try:
                self.poll()
            except Exception as e:  # a failed reading must not kill the service; treat it as low memory
                self.log("watchdog_error", error=repr(e))
                self.free = 0

    def poll(self):
        self.free = self._read_free()
        self.free_min = min(self.free_min, self.free)
        now = time.time()
        if self.free < self.floor:
            self.scale = max(1 / 32, self.scale * 0.5)
            self.shrinks += 1
            self._last_grow = now
            self.release()
            self.log("shrink", free_mb=self.free // MB, scale=self.scale, reserved_mb=self.reserved() // MB)
        elif self.free > self.floor + 256 * MB and self.scale < 1.0 and now - self._last_grow > 5:
            self.scale = min(1.0, self.scale * 1.25)
            self._last_grow = now
        want_pause = self.allowance() < self.min_work
        if want_pause != self.paused:
            self.paused = want_pause
            self.log("pause" if want_pause else "resume", free_mb=self.free // MB, scale=self.scale)
            if not want_pause:
                with self._resume:
                    self._resume.notify_all()

    def wait_ok(self, cancelled=lambda: False, timeout=None):
        """Block while paused (memory too low). Returns False if cancelled or timed out."""
        t0 = time.time()
        while self.paused and not self._stop.is_set():
            if cancelled():
                return False
            if timeout is not None and time.time() - t0 > timeout:
                return False
            with self._resume:
                self._resume.wait(0.5)
        return not cancelled()

    def release(self):
        """Give cached blocks back to the driver."""
        if self.cuda:
            torch.cuda.empty_cache()
