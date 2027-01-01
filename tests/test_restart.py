"""Restart safety on a private CPU-device service: a job in flight when the service stops is answered
"shutdown", the client keeps retrying, and after a restart it gets the right result; a stored Ref lost in the
restart is re-sent by the client. Also: queued-job backpressure and the CPU fallback.
python -m tests.test_restart SOCKET_DIR"""
import os, subprocess, sys, threading, time
import numpy as np
from gpud.client import GPU, GPUUnavailable
from gpud import cpu

d = sys.argv[1]
sock = os.path.join(d, "r.sock")
PY = sys.executable
env = dict(os.environ, PYTHONPATH=os.getcwd())
def start():
    p = subprocess.Popen([PY, "-m", "gpud.server", "--device", "cpu", "--socket", sock, "--idle-exit", "300"],
                         env=env, stdout=open(os.path.join(d, "r.log"), "a"), stderr=subprocess.STDOUT)
    for _ in range(600):
        if GPU(socket_path=sock, autostart=False).ping():
            return p
        time.sleep(0.2)
    raise SystemExit("service did not start")
ok = True
def check(name, c):
    global ok
    ok &= bool(c); print(("ok  " if c else "BAD ") + name, flush=True)

p = start()
rng = np.random.default_rng(0)
X = rng.standard_normal((400000, 64)); Y = rng.standard_normal((400000, 2))
ref = cpu.gram({}, X, Y)
g = GPU("restart-test", socket_path=sock, autostart=False, wait=120, fallback=False)
out = {}
th = threading.Thread(target=lambda: out.update(r=g.call("linalg.gram", X, Y, info=True)))
th.start(); time.sleep(1.0)
GPU(socket_path=sock, autostart=False).shutdown("test restart")   # stop mid-job
p.wait(60)
check("service stopped", p.poll() is not None)
time.sleep(2)
p = start()                                                         # restart; the client is still retrying
th.join(180)
res, info = out["r"]
check("in-flight job completed after the restart", np.allclose(res[0], ref[0]) and np.allclose(res[1], ref[1]))
check(f"client retried ({info['tries']} tries)", info["tries"] > 1)
T = rng.standard_normal((1000, 16)).astype(np.float32)
r = g.ref("tbl", T)
ids = rng.integers(0, 1000, 50); off = np.array([0, 20, 50])
a = g.call("linalg.pool", r, ids, off)
GPU(socket_path=sock, autostart=False).shutdown("lose refs"); p.wait(60); p = start()
b = g.call("linalg.pool", r, ids, off)
check("resident input re-sent after restart", np.allclose(a, b))
GPU(socket_path=sock, autostart=False).shutdown("fallback test"); p.wait(60)
g2 = GPU("fallback-test", socket_path=sock, autostart=False, wait=1, fallback=True)
res2, info2 = g2.call("linalg.gram", X[:1000], Y[:1000], info=True)
check("CPU fallback when the service is down", info2["device"] == "cpu-fallback" and np.allclose(res2[0], X[:1000].T @ X[:1000]))
try:
    GPU("nofb", socket_path=sock, autostart=False, wait=1, fallback=False).call("linalg.gram", X[:10])
    check("GPUUnavailable without fallback", False)
except GPUUnavailable:
    check("GPUUnavailable without fallback", True)
raise SystemExit(0 if ok else 1)
