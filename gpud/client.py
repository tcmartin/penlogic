"""Client for gpud. Needs only numpy; safe to import from any agent's Python.

    from gpud.client import GPU
    gpu = GPU("continual")                       # name shows up in the service's job log
    A, B = gpu.call("linalg.gram", X, Y)         # returns the kernel's arrays (tuple, or one array)
    out, info = gpu.call("linalg.gram", X, Y, info=True)   # info: metrics, device used, retries

Behaviour:
  * If the service is not running and autostart is on (default), it is started in the background through
    nonneural-lm/jobs/gpu_run.sh (which waits for room beside Glimmer and reserves NEED_MB).
  * While it is starting, queued behind the launcher, busy, restarting or out of memory, the call retries
    with backoff up to `wait` seconds, then runs the CPU fallback (gpud.cpu, same results) if there is one,
    else raises GPUUnavailable. Every request is a pure function of its inputs, so resending is safe.
  * Large inputs used by many calls can stay on the GPU: gpu.ref("glimmer-table-4", table) returns a Ref to
    pass in place of the array; if the service restarted and lost it, the client re-uploads it by itself.
"""
import hashlib
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np

from . import protocol

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAR = os.path.join(HERE, "var")
PY = "/srv/ai/venvs/pytorch/bin/python"
GPU_RUN = "/home/trevor/Projects/Research/nonneural-lm/jobs/gpu_run.sh"
NEED_MB = int(os.environ.get("GPUD_BUDGET_MB", 600))


def default_socket():
    base = os.environ.get("XDG_RUNTIME_DIR") or VAR
    return os.path.join(base, "nonneural-gpu", "gpud.sock")


class GPUUnavailable(RuntimeError):
    pass


class KernelError(RuntimeError):
    pass


class Ref:
    def __init__(self, key, array):
        self.key, self.array = key, array


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, TypeError):
        return False


def start_service(budget_mb=NEED_MB, wait=0.0, idle_exit=600):
    """Start gpud in the background through gpu_run.sh unless it is running or already queued to start."""
    os.makedirs(VAR, exist_ok=True)
    marker = os.path.join(VAR, "launcher.pid")
    import fcntl
    with open(os.path.join(VAR, "launcher.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            pid = int(open(marker).read().split()[0])
        except (OSError, ValueError, IndexError):
            pid = None
        if pid and _alive(pid):
            started = False
        else:
            log = open(os.path.join(VAR, "service.log"), "a")
            env = dict(os.environ, PYTHONPATH=HERE, GPUD_BUDGET_MB=str(budget_mb), PYTHONUNBUFFERED="1")
            proc = subprocess.Popen([GPU_RUN, str(budget_mb), PY, "-m", "gpud.server", "--budget-mb", str(budget_mb),
                                     "--idle-exit", str(idle_exit)],
                                    cwd=HERE, env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
            with open(marker, "w") as f:
                f.write(f"{proc.pid} {time.time()}\n")
            started = True
    if wait:
        t = time.time()
        while time.time() - t < wait:
            if GPU(autostart=False).ping():
                break
            time.sleep(0.5)
    return started


class GPU:
    def __init__(self, client=None, socket_path=None, autostart=True, wait=120.0, fallback=True):
        self.client = client or os.path.basename(sys.argv[0] or "python")
        self.path = socket_path or default_socket()
        self.autostart, self.wait, self.fallback = autostart, wait, fallback
        self.sock = None
        self.last_info = None

    # ---------------------------------------------------------------- connection
    def _connect(self):
        if self.sock is None:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(self.path)
            self.sock = s
        return self.sock

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def _request(self, header, arrays=()):
        s = self._connect()
        try:
            protocol.send(s, header, arrays)
            return protocol.recv(s)
        except (OSError, ConnectionError):
            self.close()
            raise

    def ping(self):
        try:
            h, _ = self._request({"op": "ping"})
            return h.get("status") == "ok"
        except (OSError, ConnectionError, protocol.ProtocolError):
            return False

    def stats(self):
        return self._request({"op": "stats"})[0]

    def kernels(self):
        return self._request({"op": "kernels"})[0]["kernels"]

    def reload(self):
        return self._request({"op": "reload"})[0]

    def shutdown(self, reason="client request"):
        try:
            return self._request({"op": "shutdown", "reason": reason})[0]
        except (OSError, ConnectionError):
            return None

    def ref(self, key, array):
        """A resident input: stored on the GPU once (content hash in the key), re-sent if the service lost it."""
        a = np.ascontiguousarray(array)
        h = hashlib.blake2b(memoryview(a).cast("B"), digest_size=8).hexdigest()
        return Ref(f"{key}:{a.dtype.name}:{'x'.join(map(str, a.shape))}:{h}", a)

    # ---------------------------------------------------------------- calls
    def call(self, kernel, *inputs, info=False, priority=0, wait=None, fallback=None, **params):
        """Run a kernel. Inputs are numpy arrays, Refs or None (optional inputs left out)."""
        wait = self.wait if wait is None else wait
        fallback = self.fallback if fallback is None else fallback
        arrays, specs, refs = [], [], {}
        for x in inputs:
            if isinstance(x, Ref):
                specs.append({"ref": x.key})
                refs[x.key] = x
            elif x is None:
                specs.append(None)
            else:
                specs.append(len(arrays))
                arrays.append(np.ascontiguousarray(x))
        header = {"op": "run", "kernel": kernel, "params": params, "inputs": specs, "client": self.client,
                  "priority": priority}
        t0 = time.time()
        tries, started, delay, ooms = 0, False, 0.2, 0
        last_err = None
        while True:
            tries += 1
            try:
                h, out = self._request(header, arrays)
            except (FileNotFoundError, ConnectionRefusedError, ConnectionError, OSError) as e:
                last_err = f"not reachable: {e!r}"
                if self.autostart and not started:
                    start_service()
                    started = True
                h = None
            if h is not None:
                st = h.get("status")
                if st == "ok":
                    self.last_info = {"device": "gpu", "tries": tries, "wall_s": time.time() - t0,
                                      **{k: v for k, v in h.items() if k not in ("arrays",)}}
                    res = out[0] if len(out) == 1 else tuple(out)
                    return (res, self.last_info) if info else res
                if st == "missing_ref":
                    missing = h.get("missing", [])
                    ph, _ = self._request({"op": "put", "keys": missing}, [refs[k].array for k in missing])
                    if ph.get("status") != "ok":
                        last_err = ph.get("error")
                    else:
                        continue
                elif st == "oom":
                    # the job doesn't fit the service's memory right now; one retry, then the CPU fallback
                    last_err = f"oom: {h.get('error')}"
                    ooms += 1
                    if ooms >= 2:
                        break
                elif st in ("busy", "shutdown"):
                    last_err = f"{st}: {h.get('error')}"
                else:
                    raise KernelError(f"{kernel}: {h.get('error')}")
            if time.time() - t0 > wait:
                break
            time.sleep(delay)
            delay = min(delay * 1.5, 5.0)
        if fallback:
            from . import cpu
            fn = cpu.FALLBACKS.get(kernel)
            if fn is not None:
                plain = [x.array if isinstance(x, Ref) else x for x in inputs]
                t1 = time.time()
                res = fn(params, *plain)
                self.last_info = {"device": "cpu-fallback", "reason": last_err, "tries": tries,
                                  "wall_s": time.time() - t0, "cpu_s": time.time() - t1}
                return (res, self.last_info) if info else res
        raise GPUUnavailable(f"{kernel}: {last_err}")


def _main():
    import argparse
    ap = argparse.ArgumentParser(description="gpud control: start | stop | status | kernels | reload")
    ap.add_argument("cmd", choices=["start", "stop", "status", "kernels", "reload"])
    ap.add_argument("--wait", type=float, default=0)
    ap.add_argument("--budget-mb", type=int, default=NEED_MB)
    ap.add_argument("--idle-exit", type=float, default=600)
    a = ap.parse_args()
    g = GPU("ctl", autostart=False)
    if a.cmd == "start":
        print("started" if start_service(a.budget_mb, a.wait, a.idle_exit) else "already running or queued")
        if a.wait:
            print("ready" if g.ping() else "not ready yet (gpu_run.sh may be waiting for room)")
    elif a.cmd == "reload":
        print(g.reload())
    elif a.cmd == "stop":
        print(g.shutdown() or "not running")
    elif a.cmd == "status":
        print(json.dumps(g.stats(), indent=1) if g.ping() else "not running")
        try:
            print(open(os.path.join(VAR, "status.json")).read())
        except OSError:
            pass
    else:
        for k, v in g.kernels().items():
            print(f"{k:24s} {v}")


if __name__ == "__main__":
    _main()
