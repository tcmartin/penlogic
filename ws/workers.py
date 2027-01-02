"""Long-lived worker processes for the maths and code solvers.

Their module names clash with PenLogic's own (solve.py, grade.py), they need SymPy, and a stuck
call must be killable. Protocol: one JSON object per line each way.
"""
import atexit, json, os, select, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent
PY = os.environ.get("WS_PYTHON", sys.executable)
_W = {}


def _part_python(name):
    """A part that needs its own interpreter (parts/<name>/.venv, linked by tools/link_data.sh)."""
    def f():
        p = HERE.parent / "parts" / name / ".venv" / "bin" / "python"
        return str(p) if p.exists() else PY
    return f


PYS = {"worker_code.py": _part_python("code"), "worker_stepper.py": _part_python("math")}     # code-freeze-6's pipeline needs Python 3.10+
MEMO = {}


MEM_LIMIT = int(os.environ.get("WS_WORKER_MEM_MB", "1500")) << 20


AS_MB = {"worker_imagenet.py": 8000, "worker_qa.py": 65000, "worker_code.py": 3000}   # qa: its index server maps a large index     # torch reserves a large address space; its resident memory is ~0.5 GB


def _limit(script=None):
    """A solver that runs away (search blow-up) fails with MemoryError instead of taking the machine."""
    import resource
    lim = (AS_MB[script] << 20) if script in AS_MB else MEM_LIMIT
    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))


class Worker:
    def __init__(self, script):
        self.script = script
        self.p = None
        self.info = None

    def start(self):
        env = dict(os.environ, PYTHONHASHSEED="0", PYTHONWARNINGS="ignore")
        self.p = subprocess.Popen([PYS.get(self.script, lambda: PY)(), str(HERE / self.script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=env, preexec_fn=lambda: _limit(self.script))
        self.info = self._read(120)

    def _read(self, timeout):
        r, _, _ = select.select([self.p.stdout], [], [], timeout)
        if not r:
            raise TimeoutError(self.script)
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(self.script + " died")
        return json.loads(line)

    def call(self, method, timeout=60, **kw):
        key = json.dumps([method, kw], sort_keys=True)
        if key in MEMO:                    # the solvers are deterministic: reuse answers across requests
            return MEMO[key]
        out = self._call(method, timeout, **kw)
        if "error" not in out:
            MEMO[key] = out
        return out

    def _call(self, method, timeout=60, **kw):
        if self.p is None or self.p.poll() is not None:
            self.start()
        self.p.stdin.write(json.dumps({"method": method, **kw}) + "\n")
        self.p.stdin.flush()
        try:
            return self._read(timeout)
        except (TimeoutError, RuntimeError):
            self.stop()
            return {"error": "timeout"}

    def stop(self):
        if self.p is not None:
            self.p.kill()
            self.p.wait()
            self.p = None


def get(name):
    if name not in _W:
        _W[name] = Worker(f"worker_{name}.py")
    return _W[name]


@atexit.register
def _stop_all():
    for w in _W.values():
        w.stop()
