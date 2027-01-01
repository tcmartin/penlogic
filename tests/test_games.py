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
ref = GS.Batch(grids, pos, energy, keymap, "cpu")
pal = ref.palette.numpy().copy()
t0 = time.process_time()
for i in range(steps):
    ref.step(torch.from_numpy(A[i].astype(np.int64)))
    ref.render()
    ref.reset_where(ref.dead)
cpu_s = time.process_time() - t0
g = GPU("test-games", socket_path=sock, autostart=False, wait=30, fallback=False)
t0 = time.time()
(first, G2, P2, E2, K2), info = g.call("games.rollout", grids, pos, energy, keymap, A, pal, steps=steps, render=True,
                                     return_state=True, info=True)
wall = time.time() - t0
same = (np.array_equal(G2, ref.g.numpy()) and np.array_equal(P2, ref.p.numpy()) and np.array_equal(E2, ref.e.numpy())
        and np.array_equal(K2, ref.keys.numpy()) and np.array_equal(first >= 0, ref.done.numpy()))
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
