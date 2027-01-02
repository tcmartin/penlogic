"""Memory governor logic with a simulated card (no GPU needed): the allowance never lets free memory fall under
the floor, pressure shrinks and pauses, and the scale recovers with hysteresis.  python -m tests.test_governor"""
import time
import torch
from gpud.memory import Governor, MB

events = []
g = Governor(torch.device("cpu"), pool_mb=400, floor_mb=600, log=lambda ev, **kw: events.append((ev, kw)))
# pretend to be a CUDA governor with a scripted card
g.cuda = True
state = {"free": 1500 * MB, "held": 0}
g._read_free = lambda: state["free"]
g.reserved = lambda: state["held"]
g.release = lambda: state.update(free=state["free"] + state["held"], held=0)
ok = True
def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("ok  " if cond else "BAD ") + name)

g.poll()
check("allowance capped by pool (400 MB)", g.allowance() == 400 * MB)
state["free"] = 900 * MB; g.poll()
check("allowance leaves the floor + margin free (900-600-64 = 236 MB)", g.allowance() == 236 * MB)
state["held"] = 200 * MB; state["free"] = 700 * MB; g.poll()
check("memory we hold counts as ours (200+700-664 = 236 MB)", g.allowance() == 236 * MB)
state["free"] = 550 * MB; state["held"] = 300 * MB; g.poll()
check("below the floor: cache released and scale halved", g.scale == 0.5 and state["held"] == 0 and any(e == "shrink" for e, _ in events))
state["free"] = 560 * MB; g.poll()
check("no room at all: paused", g.paused and any(e == "pause" for e, _ in events))
import threading
t = threading.Thread(target=lambda: g.wait_ok(timeout=3)); t.start(); time.sleep(0.3)
check("kernels wait while paused", t.is_alive())
state["free"] = 1200 * MB; g.poll(); t.join(2)
check("resume when memory returns", not g.paused and not t.is_alive())
before = g.scale
g.poll()
check("no immediate regrowth (hysteresis: 5 s)", g.scale == before)
g._last_grow = 0; state["free"] = 1500 * MB; g.poll()
check("scale then recovers slowly (x1.25)", abs(g.scale - before * 1.25) < 1e-9)
print("events", [e for e, _ in events])
raise SystemExit(0 if ok else 1)
