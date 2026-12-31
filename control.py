"""Small Gymnasium controllers selected using only episode return."""

import gymnasium as gym
import random, json
from pathlib import Path


def action(obs, w):
    return (1 if len(w) == 4 else 2) * int(
        sum(float(x) * c for x, c in zip(obs, w)) > 0
    )


def rollout(env, w, seed):
    obs, _ = env.reset(seed=seed)
    total = 0
    while True:
        obs, r, end, cut, _ = env.step(action(obs, w))
        total += r
        if end or cut:
            return total


def fit(name):
    env = gym.make(name)
    rng = random.Random(413)

    def mean(w, seeds):
        return sum(rollout(env, w, i) for i in seeds) / len(seeds)

    def candidate():
        return [
            round(rng.choice([-1, 1]) * 10 ** rng.uniform(-2, 2), 5)
            for _ in range(env.observation_space.shape[0])
        ]

    ws = [candidate() for _ in range(160)]
    best = max(ws, key=lambda w: mean(w, range(5)))
    results = [rollout(env, best, i) for i in range(2000, 2100)]
    print(
        name,
        best,
        "first candidate",
        mean(ws[0], range(2000, 2100)),
        "trained",
        sum(results) / 100,
        "min",
        min(results),
        "max",
        max(results),
        flush=True,
    )
    env.close()
    return best


if __name__ == "__main__":
    Path("controllers.json").write_text(
        json.dumps({n: fit(n) for n in ["CartPole-v1", "MountainCar-v0"]}) + "\n"
    )
