"""Run untrusted Python in a subprocess: isolated mode (-I), fresh temp dir,
no network (unshare -rn), CPU / memory / file-size limits and a wall timeout.
"""
import os
import resource
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

PY = "/usr/bin/python3.12"
HAVE_UNSHARE = shutil.which("unshare") is not None


def _limits(cpu):
    def f():
        os.nice(10)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
        os.setsid()
    return f


def run(code, timeout=10.0):
    """Return (passed: bool, detail: str)."""
    with tempfile.TemporaryDirectory(prefix="plc-") as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as fh:
            fh.write(code)
        cmd = [PY, "-I", path]
        if HAVE_UNSHARE:
            cmd = ["unshare", "-rn"] + cmd
        env = {"PATH": "/usr/bin:/bin", "HOME": d, "PYTHONHASHSEED": "0"}
        try:
            p = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True,
                               timeout=timeout, preexec_fn=_limits(int(timeout) + 1))
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if p.returncode == 0:
            return True, ""
        return False, (p.stderr or "")[-300:]


def run_many(codes, timeout=10.0, workers=3):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda c: run(c, timeout), codes))
