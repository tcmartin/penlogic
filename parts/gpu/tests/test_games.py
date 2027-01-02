"""games.rollout against the ARC-3 agent's own Batch (penlogic arc3-r4, arc3/gpu_synth.py) on the same actions.

  python -m tests.test_games SOCKET GAMES STEPS
The agent's Batch runs on the CPU in this process (its own code, torch CPU); the service runs the same games.
Final grids, positions, energy, keys and cleared flags must be identical."""
import sys, time
import numpy as np
import torch
sys.path.insert(0, "/home/trevor/Projects/Research/penlogic/arc3-r4/arc3")
import gpu_synth as GS
from gpud.client import GPU

sock, B, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(1)
grids, pos, energy, keymap, opt = GS.make_batch(B, 0)
rng = np.random.default_rng(1)
A = rng.integers(0, 4, (steps, B)).astype(np.uint8)
import os, pickle
phase = os.environ.get("PHASE", "both")
cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "cpu_ref", f"games_{B}_{steps}.pkl")
if phase in ("cpu", "both") and not os.path.exists(cache):
    ref = GS.Batch(grids, pos, energy, keymap, "cpu")
    pal = ref.palette.numpy().copy()
    t0 = time.process_time(); tw = time.time()
    for i in range(steps):
        ref.step(torch.from_numpy(A[i].astype(np.int64)))
        ref.render()
        ref.reset_where(ref.dead)
    cpu_s = time.process_time() - t0; cpu_wall = time.time() - tw
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pickle.dump({"pal": pal, "g": ref.g.numpy(), "p": ref.p.numpy(), "e": ref.e.numpy(), "keys": ref.keys.numpy(),
                 "done": ref.done.numpy(), "cpu_s": cpu_s, "cpu_wall": cpu_wall, "load1": os.getloadavg()[0]}, open(cache, "wb"))
    print(f"cpu reference: {B} games x {steps} steps in {cpu_s:.1f} CPU-s (wall {cpu_wall:.1f} s)")
if phase == "cpu":
    sys.exit(0)
R = pickle.load(open(cache, "rb"))
pal, cpu_s = R["pal"], R["cpu_s"]
g = GPU("test-games", socket_path=sock, autostart=False, wait=30, fallback=False)
g.call("games.rollout", grids, pos, energy, keymap, A[:20], pal, steps=20, render=True)   # warm-up
t0 = time.time()
(first, G2, P2, E2, K2), info = g.call("games.rollout", grids, pos, energy, keymap, A, pal, steps=steps, render=True,
                                     return_state=True, info=True)
wall = time.time() - t0
same = (np.array_equal(G2, R["g"]) and np.array_equal(P2, R["p"]) and np.array_equal(E2, R["e"])
        and np.array_equal(K2, R["keys"]) and np.array_equal(first >= 0, R["done"]))
print(f"games {B} steps {steps}: identical {same}; cleared {int((first >= 0).sum())}; agent's Batch on CPU "
      f"{B * steps / cpu_s:,.0f} game-steps/CPU-s; service {B * steps / info['metrics']['run_s']:,.0f} game-steps/s "
      f"(run {info['metrics']['run_s']:.3f} s, wall {wall:.2f} s); metrics {info['metrics']}")
from tests.record import record
m = info["metrics"]
record(kernel="games.rollout", games=B, steps=steps, identical=bool(same), cpu_process_s=round(cpu_s, 3),
       gpu_run_s=m["run_s"], gpu_wall_s=round(wall, 3), speedup_run=round(cpu_s / m["run_s"], 2),
       cpu_steps_per_s=round(B * steps / cpu_s), gpu_steps_per_s=round(B * steps / m["run_s"]), graph=m.get("graph"),
       peak_mb=m.get("peak_mb"), free_min_mb=m.get("free_min_mb"))
sys.exit(0 if same else 1)
