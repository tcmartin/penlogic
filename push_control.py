"""Receding-horizon planning for simulation. Never sends a command to a robot."""

from pathlib import Path
import ctypes as c
import json, math
from functools import lru_cache

ROOT = Path(__file__).resolve().parent.parent
P = c.POINTER(c.c_double)


@lru_cache(1)
def library():
    so = c.CDLL(str(ROOT / "push-v1.so"))
    so.plan_step.argtypes = [P, P, P, P, c.c_uint]
    so.plan_step.restype = None
    so.simulate_step.argtypes = [P, P]
    so.simulate_step.restype = None
    return so


def array(data, n):
    if len(data) != n or not all(
        type(x) in (int, float) and math.isfinite(x) and abs(x) < 100 for x in data
    ):
        raise ValueError("invalid simulation input")
    return (c.c_double * n)(*data)


def factor(use_prior):
    if use_prior:
        return array(json.loads((ROOT / "push-prior.json").read_text()), 100)
    return array([int(i % 11 == 0) for i in range(100)], 100)


def predict(state, goal, old=None, prior=False, seed=0):
    plan = array(old if old is not None else [0.0] * 10, 10)
    if any(abs(x) > 1 for x in plan):
        raise ValueError
    library().plan_step(array(state, 5), array(goal, 3), plan, factor(prior), seed)
    return list(plan)


def compress(path):
    import numpy as np
    import struct

    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        t = json.loads(f.read(n))["operator.net.6.weight"]
        assert t["dtype"] == "F32" and t["shape"] == [20, 1024]
        f.seek(8 + n + t["data_offsets"][0])
        means = np.frombuffer(f.read(10 * 1024 * 4), dtype="<f4").reshape(10, 1024)
    # Use a covariance of output directions as a proposal prior, not a policy.
    L = np.linalg.cholesky(0.8 * np.corrcoef(means) + 0.2 * np.eye(10))
    with (ROOT / "push-prior.json").open("x") as f:
        json.dump(L.round(7).ravel().tolist(), f)


if __name__ == "__main__":
    import sys

    compress(sys.argv[1])


def target(history, task):
    if "cue" not in task:
        return task.get("goal", [0.0, 0.0, math.pi / 4]), None
    from weight_space import lesson

    cue = task["cue"]
    if not isinstance(cue, str) or not 1 <= len(cue) <= 100:
        raise ValueError
    label = lesson([*history, dict(role="user", content="Classify: " + cue)])
    goals = task["goals"]
    if not isinstance(goals, dict) or not label or label not in goals:
        raise ValueError
    return goals[label], label


def command(messages, text):
    try:
        task = json.loads(text.split(" ", 1)[1])
        if not isinstance(task, dict):
            raise ValueError
        state = task["state"]
        goal, label = target(messages[:-1], task)
        if (
            not isinstance(state, list)
            or not isinstance(goal, list)
            or task.get("prior", "independent") not in ("independent", "jepa")
        ):
            raise ValueError
        seed = task.get("seed", 0)
        if type(seed) != int or not 0 <= seed < 2**32:
            raise ValueError
        if "plan" in task and (
            not isinstance(task["plan"], list)
            or any(abs(x) > 1 for x in array(task["plan"], 10))
        ):
            raise ValueError
        current = array(state, 5)
        array(goal, 3)
        if any(
            abs(current[i]) > lim
            for i, lim in enumerate([0.94, 0.94, 0.78, 0.78, math.pi])
        ) or any(abs(x) > lim for x, lim in zip(goal, [0.78, 0.78, math.pi])):
            raise ValueError
        result = dict(simulation="T-push", goal=goal, label=label)
        if (
            math.hypot(state[2] - goal[0], state[3] - goal[1]) < 0.078125
            and abs(math.remainder(state[4] - goal[2], 2 * math.pi)) < math.pi / 9
        ):
            return json.dumps(dict(result, reached=True, steps=0))
        plan = predict(
            state, goal, task.get("plan"), prior=task.get("prior") == "jepa", seed=seed
        )
        u = array(plan[:2], 2)
        for _ in range(10):
            library().simulate_step(current, u)
        return json.dumps(
            dict(
                result,
                steps=10,
                next_seed=(seed + 1) % 2**32,
                action=list(u),
                predicted_state=list(current),
                next_plan=plan[2:] + [0.0, 0.0],
            )
        )
    except OSError:
        return "The simulation controller or local weights are missing."
    except (IndexError, KeyError, ValueError, TypeError, OverflowError, RecursionError):
        return "Use /pushsim with a JSON state [px, py, bx, by, angle] and a goal [x, y, angle], or a cue and a dictionary of goals by label."
