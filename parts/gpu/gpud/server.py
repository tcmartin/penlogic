"""gpud: one persistent process holding one CUDA context, serving batched array jobs to every agent.

Launch only through the reservation launcher (it waits for room beside Glimmer and reserves NEED_MB):

    nonneural-lm/jobs/gpu_run.sh 700 /srv/ai/venvs/pytorch/bin/python -m gpud.server

(`python -m gpud.client start` does exactly this in the background.) Stops by itself after
--idle-exit seconds without work, on SIGTERM/SIGINT, or on a "shutdown" request; in-flight jobs stop at
their next chunk boundary and queued ones are answered with status "shutdown" (clients resend them).

Requests (see protocol.py for framing): {"op": "ping" | "stats" | "kernels" | "put" | "drop" | "run" |
"shutdown", ...}. A "run" names a kernel, its params and its inputs: each input is an index into the
frame's arrays or {"ref": key} for an array stored earlier with "put" (kept on the GPU, evicted first
when memory runs low; a missing ref is answered with status "missing_ref" and the client re-sends it).
"""
import argparse
import collections
import fcntl
import json
import os
import signal
import socket
import sys
import threading
import time
import traceback

# fewer fragmentation failures under a small cap; read when the allocator starts, so before any CUDA call
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch

from . import protocol
from .memory import Governor, MB
from .registry import KERNELS, Ctx, Cancelled, SimCap

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAR = os.path.join(HERE, "var")


def own_gpu_mb():
    """This process's memory on the card as the driver sees it (context + libraries + allocations), MB."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            pid, mb = [x.strip() for x in line.split(",")]
            if int(pid) == os.getpid():
                return int(mb) - (torch.cuda.memory_reserved() >> 20)
    except Exception:
        pass
    return None


def notify(title, body):
    """Terminal notification: a line in var/notifications.log and a desktop notification (best effort)."""
    import subprocess
    os.makedirs(VAR, exist_ok=True)
    with open(os.path.join(VAR, "notifications.log"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{title}\t{body}\n")
    try:
        subprocess.run(["gdbus", "call", "--session", "--dest", "org.freedesktop.Notifications", "--object-path",
                        "/org/freedesktop/Notifications", "--method", "org.freedesktop.Notifications.Notify", "gpud", "0",
                        "", title, body, "[]", "{}", "15000"], capture_output=True, timeout=5)
    except Exception:
        pass


def default_socket():
    base = os.environ.get("XDG_RUNTIME_DIR") or VAR
    return os.path.join(base, "nonneural-gpu", "gpud.sock")


class Log:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", buffering=1)
        self.lock = threading.Lock()

    def __call__(self, kind, **kw):
        rec = {"t": round(time.time(), 3), "ev": kind}
        rec.update(kw)
        with self.lock:
            self.f.write(json.dumps(rec, default=str) + "\n")


class Job:
    __slots__ = ("id", "kernel", "params", "inputs", "client", "nbytes", "t_submit", "t_start", "done", "reply",
                 "priority", "deadline", "min_bytes")

    def __init__(self, jid, kernel, params, inputs, client, nbytes, priority=0, queue_timeout=60.0, min_mb=16):
        self.id, self.kernel, self.params, self.inputs, self.client = jid, kernel, params, inputs, client
        self.nbytes, self.priority = nbytes, priority
        self.t_submit = time.time()
        self.deadline = self.t_submit + queue_timeout     # must start by then, else the client falls back
        self.min_bytes = int(min_mb * MB)
        self.t_start = None
        self.done = threading.Event()
        self.reply = None


class JobQueue:
    """Fair queue: one FIFO per client; the next job comes from the waiting client that has used the least GPU
    time recently (exponentially decayed, half-life 60 s), higher `priority` first. Bounded by job count and by
    bytes held; `put` blocks (backpressure) up to a timeout."""

    HALF_LIFE = 60.0

    def __init__(self, max_jobs, max_bytes):
        self.max_jobs, self.max_bytes = max_jobs, max_bytes
        self.q = collections.OrderedDict()      # client -> deque of jobs
        self.n = 0
        self.bytes = 0
        self.use = {}                           # client -> (decayed GPU seconds, time of last update)
        self.cv = threading.Condition()
        self.closed = False

    def charge(self, client, seconds):
        with self.cv:
            u, t = self.use.get(client, (0.0, time.time()))
            now = time.time()
            self.use[client] = (u * 0.5 ** ((now - t) / self.HALF_LIFE) + seconds, now)

    def _usage(self, client):
        u, t = self.use.get(client, (0.0, time.time()))
        return u * 0.5 ** ((time.time() - t) / self.HALF_LIFE)

    def put(self, job, timeout):
        with self.cv:
            end = time.time() + timeout
            while not self.closed and self.n and (self.n >= self.max_jobs or self.bytes + job.nbytes > self.max_bytes):
                left = end - time.time()
                if left <= 0:
                    return False
                self.cv.wait(left)
            if self.closed:
                return False
            self.q.setdefault(job.client, collections.deque()).append(job)
            self.n += 1
            self.bytes += job.nbytes
            self.cv.notify_all()
            return True

    def get(self, timeout):
        with self.cv:
            end = time.time() + timeout
            while not self.n and not self.closed:
                left = end - time.time()
                if left <= 0:
                    return None
                self.cv.wait(left)
            if not self.n:
                return None
            client = min((c for c, d in self.q.items() if d),
                         key=lambda c: (-max(j.priority for j in self.q[c]), self._usage(c)))
            job = self.q[client].popleft()
            self.n -= 1
            self.bytes -= job.nbytes
            self.cv.notify_all()
            return job

    def take_matching(self, pred, limit):
        with self.cv:
            out = []
            for c, d in self.q.items():
                keep = collections.deque()
                while d:
                    j = d.popleft()
                    if len(out) < limit and pred(j):
                        out.append(j)
                        self.n -= 1
                        self.bytes -= j.nbytes
                    else:
                        keep.append(j)
                self.q[c] = keep
            self.cv.notify_all()
            return out

    def close(self):
        with self.cv:
            self.closed = True
            rest = [j for d in self.q.values() for j in d]
            self.q.clear()
            self.n = self.bytes = 0
            self.cv.notify_all()
            return rest

    def waiting(self):
        with self.cv:
            return {c: len(d) for c, d in self.q.items() if d}

    def __len__(self):
        return self.n


class Server:
    def __init__(self, args):
        self.args = args
        self.log = Log(os.path.join(VAR, "events.jsonl"))
        self.jobs_log = Log(os.path.join(VAR, "jobs.jsonl"))
        self.device = torch.device(args.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", 0)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False     # exact fp32 unless a job asks otherwise
        torch.backends.cudnn.allow_tf32 = False
        # cuSOLVER only: PyTorch's default heuristics can route eigh to MAGMA, whose first use took 32 s and
        # ~1.1 GB of device memory outside the caching allocator (seen Jan 1: free fell to 274 MB beside Glimmer)
        if self.device.type == "cuda":
            torch.backends.cuda.preferred_linalg_library("cusolver")
        self.stopping = threading.Event()
        self.last_activity = time.time()
        self.active = 0
        self.n_jobs = 0
        self.n_fail = 0
        self.cache = collections.OrderedDict()   # key -> tensor (resident inputs)
        self.cache_lock = threading.Lock()
        self.queue = JobQueue(args.max_jobs, args.max_queue_mb * MB)
        self.jid = 0
        self.jid_lock = threading.Lock()
        self.worker_lock = threading.Lock()
        self.acct_lock = threading.Lock()
        self.acct = {}
        self.t_start = time.time()

    # ---------------------------------------------------------------- start / stop
    def start(self):
        t0 = time.time()
        if self.device.type == "cuda":
            torch.zeros(1, device=self.device)
            a = torch.randn(64, 64, device=self.device)
            torch.linalg.solve(a @ a.T + 64 * torch.eye(64, device=self.device), a)   # load cuBLAS/cuSOLVER now
            torch.linalg.eigh(a @ a.T)
            torch.cuda.synchronize()
            self.context_mb = own_gpu_mb() or 350
        else:
            self.context_mb = 0
        pool_mb = max(32, self.args.budget_mb - max(self.context_mb, 0))
        if self.args.sim_pool_mb:        # CPU-device rehearsal of the GPU budget: same pool, allocations counted
            pool_mb = self.args.sim_pool_mb
            self.simcap = SimCap(pool_mb * MB)
        else:
            self.simcap = None
        self.gov = Governor(self.device, pool_mb, self.args.floor_mb, log=self.log)
        self.gov.start()
        from . import kernels  # noqa: F401  (registers every kernel)
        self.activated = os.environ.get("LISTEN_FDS") == "1" and os.environ.get("LISTEN_PID") == str(os.getpid())
        if self.activated:        # systemd socket activation: the listening socket is fd 3
            self.sock = socket.socket(fileno=3)
        else:
            if os.path.exists(self.args.socket):
                os.unlink(self.args.socket)
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.bind(self.args.socket)
            os.chmod(self.args.socket, 0o600)
        self.sock.listen(64)
        self.sock.settimeout(0.5)
        self.status("ready", context_mb=self.context_mb, pool_mb=pool_mb)
        self.log("start", pid=os.getpid(), device=str(self.device), socket=self.args.socket,
                 context_mb=self.context_mb, pool_mb=pool_mb, floor_mb=self.args.floor_mb,
                 budget_mb=self.args.budget_mb, startup_s=round(time.time() - t0, 2), kernels=sorted(KERNELS))
        print(f"gpud ready: pid {os.getpid()} socket {self.args.socket} context {self.context_mb} MB "
              f"pool {pool_mb} MB floor {self.args.floor_mb} MB", flush=True)

    def status(self, state, **kw):
        """State for clients and people: next to the socket (what clients read) and var/status.json."""
        rec = {"state": state, "pid": os.getpid(), "t": time.time(), "socket": self.args.socket}
        rec.update(kw)
        paths = [self.args.socket + ".status.json"]
        if self.args.socket == default_socket():
            paths.append(os.path.join(VAR, "status.json"))
        for path in paths:
            try:
                tmp = path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(rec, f)
                os.replace(tmp, path)
            except OSError:
                pass

    def shutdown(self, reason):
        if self.stopping.is_set():
            return
        self.stopping.set()
        self.log("stopping", reason=reason)
        for j in self.queue.close():
            j.reply = ({"status": "shutdown", "error": "service stopping; resend"}, [])
            j.done.set()

    # ---------------------------------------------------------------- connections
    def serve(self):
        threading.Thread(target=self.worker, name="gpud-worker", daemon=True).start()
        while not self.stopping.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                if (self.args.idle_exit and self.active == 0 and len(self.queue) == 0 and
                        time.time() - self.last_activity > self.args.idle_exit):
                    self.shutdown("idle")
                continue
            except OSError:
                break
            self.last_activity = time.time()
            threading.Thread(target=self.handle, args=(conn,), daemon=True).start()

    def handle(self, conn):
        self.active += 1
        try:
            while not self.stopping.is_set():
                try:
                    hdr, arrays = protocol.recv(conn)
                except (ConnectionError, OSError):
                    return
                self.last_activity = time.time()
                try:
                    out_h, out_a = self.dispatch(hdr, arrays)
                except Exception as e:
                    out_h, out_a = {"status": "error", "error": repr(e)}, []
                out_h.setdefault("status", "ok")
                try:
                    protocol.send(conn, out_h, out_a)
                except (ConnectionError, OSError):
                    return
                self.last_activity = time.time()
        finally:
            self.active -= 1
            conn.close()

    def dispatch(self, hdr, arrays):
        op = hdr.get("op")
        if op == "ping":
            return {"pid": os.getpid(), "device": str(self.device)}, []
        if op == "stats":
            return self.stats(), []
        if op == "kernels":
            return {"kernels": {k: v.doc.split("\n")[0] for k, v in sorted(KERNELS.items())}}, []
        if op == "put":
            return self.put(hdr, arrays)
        if op == "drop":
            with self.cache_lock:
                for k in hdr.get("keys", []):
                    self.cache.pop(k, None)
            return {}, []
        if op == "reload":
            return self.reload(), []
        if op == "shutdown":
            self.shutdown(hdr.get("reason", "requested"))
            return {}, []
        if op == "run":
            return self.run(hdr, arrays)
        return {"status": "error", "error": f"unknown op {op!r}"}, []

    def reload(self):
        """Re-import the kernel modules in place (new code without giving up the GPU slot). The worker takes
        the registry lock between jobs, so no job runs half old, half new."""
        import importlib
        from . import registry, kernels
        with self.worker_lock:
            before = dict(KERNELS)
            try:
                # the registry too (job context, chunking); keep the same KERNELS dict object everyone holds
                keep = registry.KERNELS
                importlib.reload(registry)
                registry.KERNELS = keep
                for name in list(sys.modules):
                    if name.startswith("gpud.kernels.") and sys.modules[name] is not None:
                        importlib.reload(sys.modules[name])
                importlib.reload(kernels)
            except Exception as e:
                KERNELS.clear(); KERNELS.update(before)
                self.log("reload_failed", error=repr(e))
                return {"status": "error", "error": f"reload failed, old kernels kept: {e!r}"}
        self.log("reload", kernels=sorted(KERNELS))
        return {"kernels": sorted(KERNELS)}

    def stats(self):
        g = self.gov
        return {"pid": os.getpid(), "jobs": self.n_jobs, "failed": self.n_fail, "queued": len(self.queue),
                "connections": self.active, "free_mb": g.free // MB, "free_min_mb": g.free_min // MB,
                "reserved_mb": g.reserved() // MB, "allowance_mb": g.allowance() // MB, "scale": g.scale,
                "paused": g.paused, "shrinks": g.shrinks, "context_mb": self.context_mb,
                "sim_live_mb": (self.simcap.cur >> 20) if self.simcap is not None else None,
                "allocated_mb": (torch.cuda.memory_allocated(self.device) >> 20) if self.device.type == "cuda" else None,
                "waiting": self.queue.waiting(), "clients": self.acct,
                "cache_keys": len(self.cache), "cache_mb": sum(t.numel() * t.element_size()
                                                              for t in self.cache.values()) // MB}

    def put(self, hdr, arrays):
        keys = hdr.get("keys", [])
        if len(keys) != len(arrays):
            return {"status": "error", "error": "keys and arrays differ in length"}, []
        with self.cache_lock:
            for k, a in zip(keys, arrays):
                need = a.nbytes
                while self.cache and self.cache_bytes() + need > self.gov.allowance() // 2:
                    self.cache.popitem(last=False)
                if self.cache_bytes() + need > self.gov.allowance() // 2:
                    return {"status": "error", "error": "no room to keep this array resident"}, []
                self.cache[k] = torch.from_numpy(np.array(a)).to(self.device)
        return {"stored": len(keys)}, []

    def cache_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.cache.values())

    def run(self, hdr, arrays):
        name = hdr.get("kernel")
        if name not in KERNELS:
            return {"status": "error", "error": f"unknown kernel {name!r}"}, []
        inputs, missing = [], []
        with self.cache_lock:
            for spec in hdr.get("inputs", list(range(len(arrays)))):
                if isinstance(spec, dict):
                    t = self.cache.get(spec["ref"])
                    if t is None:
                        missing.append(spec["ref"])
                    else:
                        self.cache.move_to_end(spec["ref"])
                    inputs.append(t)
                elif spec is None:
                    inputs.append(None)
                else:
                    inputs.append(arrays[int(spec)])
        if missing:
            return {"status": "missing_ref", "missing": missing}, []
        with self.jid_lock:
            self.jid += 1
            jid = self.jid
        qt = float(hdr.get("queue_timeout", 60))
        job = Job(jid, name, hdr.get("params", {}), inputs, hdr.get("client", "?"),
                  sum(a.nbytes for a in arrays), int(hdr.get("priority", 0)), queue_timeout=qt,
                  min_mb=float(hdr.get("min_mb", 16)))
        if not self.queue.put(job, timeout=qt):
            if self.queue.closed or self.stopping.is_set():
                return {"status": "shutdown", "error": "service stopping; resend"}, []
            self.account(job.client, refused=1)
            self.refusal(job, "queue full")
            return {"status": "busy", "error": "queue full; retry later"}, []
        job.done.wait()
        return job.reply

    # ---------------------------------------------------------------- the GPU worker
    def worker(self):
        while True:
            job = self.queue.get(timeout=1.0)
            if job is None:
                if self.stopping.is_set():
                    return
                if (self.device.type == "cuda" and time.time() - self.last_activity > 5 and
                        self.gov.reserved() > 0):
                    self.gov.release()   # idle: give cached memory back
                continue
            # admission: the job must start before its deadline, with room for it beside Glimmer; the card's
            # free memory is read again now (the watchdog's reading can be up to 0.5 s old)
            if self.stopping.is_set():
                job.reply = ({"status": "shutdown", "error": "service stopping; resend"}, [])
                job.done.set()
                continue
            if not self.admit(job):
                continue
            k = KERNELS[job.kernel]
            group = [job]
            if k.run_batch is not None and k.batch_key is not None:
                key = k.batch_key(job.params, job.inputs)
                if key is not None:
                    group += self.queue.take_matching(
                        lambda j: j.kernel == job.kernel and k.batch_key(j.params, j.inputs) == key,
                        int(job.params.get("max_batch", 256)) - 1)
            with self.worker_lock:
                self.execute(k, group)
            self.last_activity = time.time()

    def admit(self, job):
        g = self.gov
        while True:
            if self.device.type == "cuda":
                g.poll()
            held = torch.cuda.memory_allocated(self.device) if self.device.type == "cuda" else 0
            if g.allowance() - held >= job.min_bytes and time.time() <= job.deadline:
                return True
            if self.stopping.is_set():
                job.reply = ({"status": "shutdown", "error": "service stopping; resend"}, [])
                job.done.set()
                return False
            if time.time() > job.deadline:
                why = ("no room beside Glimmer before the deadline" if g.allowance() - held < job.min_bytes
                       else "waited in the queue past its timeout")
                job.reply = ({"status": "refused", "error": f"{why} (allowance {g.allowance() >> 20} MB, "
                              f"free on card {g.free >> 20} MB)"}, [])
                self.account(job.client, refused=1, queue_s=time.time() - job.t_submit)
                self.refusal(job, why)
                job.done.set()
                return False
            time.sleep(0.5)          # queue rather than grow

    def refusal(self, job, why):
        self.log("refused", client=job.client, kernel=job.kernel, reason=why, free_mb=self.gov.free >> 20)
        now = time.time()
        if now - getattr(self, "_last_note", 0) > 600:      # at most one desktop notification per 10 minutes
            self._last_note = now
            notify(f"gpud refused a {job.kernel} job from {job.client}", why)

    def account(self, client, **kw):
        with self.acct_lock:
            a = self.acct.setdefault(client, {"jobs": 0, "ok": 0, "gpu_s": 0.0, "queue_s": 0.0, "queue_max_s": 0.0,
                                              "refused": 0, "errors": 0, "items": 0})
            for k, v in kw.items():
                if k == "queue_s":
                    a["queue_s"] += v
                    a["queue_max_s"] = max(a["queue_max_s"], v)
                else:
                    a[k] = a.get(k, 0) + v
            path = (os.path.join(VAR, "accounting.json") if self.args.socket == default_socket()
                    else self.args.socket + ".accounting.json")
            with open(path + ".tmp", "w") as f:
                json.dump({"since": self.t_start, "pid": os.getpid(), "clients": self.acct}, f, indent=1)
            os.replace(path + ".tmp", path)

    def execute(self, k, group):
        g = self.gov
        from . import registry
        ctx = registry.Ctx(self.device, g, cancelled=self.stopping.is_set, mem=self.simcap, sim=self.simcap is not None)
        t_start = time.time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        free_before = g.free
        try:
            if not g.wait_ok(self.stopping.is_set):
                raise Cancelled("service shutting down")
            import contextlib
            with (self.simcap if self.simcap is not None else contextlib.nullcontext()):
                if self.simcap is not None:
                    self.simcap.reset_peak()
                if len(group) == 1:
                    results = [k.fn(ctx, group[0].params, *group[0].inputs)]
                else:
                    results = k.run_batch(ctx, [(j.params, j.inputs) for j in group])
                ctx.sync()
                # np.array(copy) so a CPU-device reply doesn't keep the kernel's tensor (and its memory count) alive
                results = [(h, [np.array(a.detach().cpu().numpy()) if isinstance(a, torch.Tensor) else a for a in arrs])
                           for h, arrs in results]
            status, err = "ok", None
        except Cancelled as e:
            results, status, err = None, "shutdown", str(e)
        except torch.OutOfMemoryError as e:
            results, status, err = None, "oom", str(e).split("\n")[0]
            g.release()
        except Exception as e:
            if type(e).__name__ == "Cancelled":       # the class from a reloaded registry
                results, status, err = None, "shutdown", str(e)
            else:
                results, status, err = None, "error", repr(e)
                self.log("job_error", kernel=k.name, error=repr(e), trace=traceback.format_exc()[-2000:])
                if "illegal memory access" in repr(e) or "AcceleratorError" in type(e).__name__:
                    # a sticky CUDA error poisons this context: answer, then exit non-zero so systemd restarts us
                    self.log("fatal_cuda_error", error=repr(e)[:300])
                    notify("gpud: fatal CUDA error, restarting", repr(e)[:200])
                    threading.Timer(1.0, lambda: os._exit(70)).start()
        results_ok = results is not None
        if ctx.mem.used() > (16 << 20):
            import gc
            gc.collect()           # tensors held only by reference cycles of a finished job
        t_end = time.time()
        run_s = t_end - t_start
        peak = max(ctx.job_peak, ctx.mem.peak()) // MB
        occ = ctx.used_slots / ctx.slots if ctx.slots else None
        metrics = {"oom_retries": ctx.oom_retries, "run_s": round(run_s, 6), "items": ctx.items, "items_per_s": round(ctx.items / run_s, 1) if run_s else None,
                   "occupancy": None if occ is None else round(occ, 4), "chunks": ctx.chunks, "peak_mb": peak,
                   "reserved_mb": g.reserved() // MB, "free_mb": g.free // MB, "free_min_mb": g.free_min // MB,
                   "scale": g.scale, "batched_jobs": len(group)}
        metrics.update(ctx.notes)
        for i, j in enumerate(group):
            self.n_jobs += 1
            m = dict(metrics, queue_s=round(t_start - j.t_submit, 6))
            if results is not None:
                h, arrs = results[i]
                h = dict(h)
                h["status"] = "ok"
                h["metrics"] = m
                j.reply = (h, [np.ascontiguousarray(a) for a in arrs])
            else:
                self.n_fail += 1
                j.reply = ({"status": status, "error": err, "metrics": m}, [])
            self.jobs_log("job", id=j.id, client=j.client, kernel=k.name, status=status if results is None else "ok",
                          in_mb=round(j.nbytes / MB, 3), free_before_mb=free_before // MB, **m)
            share = run_s / len(group)
            self.queue.charge(j.client, share)
            self.account(j.client, jobs=1, ok=int(results is not None), errors=int(results is None),
                         gpu_s=share, queue_s=t_start - j.t_submit, items=ctx.items // len(group))
            j.done.set()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--socket", default=default_socket())
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget-mb", type=int, default=int(os.environ.get("GPUD_BUDGET_MB", 600)),
                    help="total for this process including the CUDA context (give the same number to gpu_run.sh)")
    ap.add_argument("--floor-mb", type=int, default=600, help="never let the card's free memory fall below this")
    ap.add_argument("--idle-exit", type=float, default=600, help="exit after this many idle seconds (0 = never)")
    ap.add_argument("--max-jobs", type=int, default=64)
    ap.add_argument("--max-queue-mb", type=int, default=1024)
    ap.add_argument("--sim-pool-mb", type=int, default=0,
                    help="CPU device only: rehearse the GPU pool (e.g. 278) by counting tensor memory and raising OOM past it")
    args = ap.parse_args()
    srv = Server(args)
    os.makedirs(os.path.dirname(args.socket), mode=0o700, exist_ok=True)
    srv.lockf = open(args.socket + ".lock", "w")
    try:
        fcntl.flock(srv.lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("gpud: another instance is running (lock held); exiting", file=sys.stderr)
        sys.exit(3)
    code = 0
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda *_: srv.shutdown(f"signal"))
    try:
        srv.start()
        srv.serve()
        # let in-flight jobs reach a chunk boundary and their replies go out
        t = time.time()
        while srv.active and time.time() - t < 30:
            time.sleep(0.1)
        reason = "stopped"
    except SystemExit:
        raise
    except BaseException as e:
        code = 1
        reason = f"crashed: {e!r}"
        srv.log("crash", error=repr(e), trace=traceback.format_exc()[-4000:])
    finally:
        try:
            srv.gov.stop()
        except Exception:
            pass
        try:
            srv.sock.close()
            if not getattr(srv, "activated", False):
                os.unlink(args.socket)
        except Exception:
            pass
        srv.status("stopped" if code == 0 else "crashed", reason=reason, jobs=srv.n_jobs, failed=srv.n_fail)
        if code != 0:
            notify("gpud crashed", reason[:200])
        srv.log("exit", code=code, reason=reason, jobs=srv.n_jobs, failed=srv.n_fail)
    sys.exit(code)


if __name__ == "__main__":
    main()
