"""Closed-loop tests on new simulator states. Exact state feedback, no camera or hardware."""

import sys, time, math
from pathlib import Path
import numpy as np
from push_control import library, array, factor


def run(root):
    import torch

    sys.path.insert(0, str(root / "src"))
    import sim

    torch.set_num_threads(1)
    dev = torch.Generator().manual_seed(424)
    so = library()
    x = sim.reset(512, "cpu", dev).double()
    u = torch.rand((len(x), 2), generator=dev, dtype=torch.float64) * 2 - 1
    z = []
    for row, v in zip(x.tolist(), u.tolist()):
        p = array(row, 5)
        so.simulate_step(p, array(v, 2))
        z.append(list(p))
    error = np.max(np.abs(sim.step(x, u).numpy() - z))
    print("step max error", error, flush=True)
    assert error < 1e-6
    start = sim.reset(32, "cpu", torch.Generator().manual_seed(100743)).double()
    goal = array(sim.GOAL, 3)
    for mode in ["chase", "independent", "jepa"]:
        t = time.monotonic()
        s = start.clone()
        done = sim.success(s)
        weights = factor(mode == "jepa")
        plans = [array([0.0] * 10, 10) for _ in range(len(s))]
        lat = []
        for k in range(40):
            act = np.zeros((len(s), 2))
            for i, row in enumerate(s.tolist()):
                if done[i]:
                    continue
                if mode == "chase":
                    act[i] = np.clip((np.array(row[2:4]) - row[:2]) * 6, -1, 1)
                else:
                    plan = plans[i]
                    before = time.perf_counter()
                    so.plan_step(array(row, 5), goal, plan, weights, 1121 + i * 40 + k)
                    lat.append((time.perf_counter() - before) * 1000)
                    act[i] = plan[:2]
                    plans[i] = array(plan[2:] + [0.0, 0.0], 10)
            a = torch.from_numpy(act)
            for _ in range(10):
                s = sim.step(s, a)
            done |= sim.success(s)
            if k % 10 == 9:
                print(
                    mode, "step", (k + 1) * 10, "reached", int(done.sum()), flush=True
                )
            if done.all():
                break
        print(
            "result",
            mode,
            int(done.sum()),
            "of",
            len(s),
            "median and p95 wall ms",
            np.percentile(lat, [50, 95]) if lat else None,
            "seconds",
            round(time.monotonic() - t, 2),
            flush=True,
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
