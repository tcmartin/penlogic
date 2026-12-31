from strategy import OPS, search, stacks, synthesis, program, lake
import random
from collections import Counter


def cases(domain, seed=8111, prune=False, raw=False):
    rng = random.Random(seed)
    if domain == "lake":
        from gymnasium.envs.toy_text.frozen_lake import generate_random_map

        for i in range(100):
            rows = generate_random_map(size=10, p=0.73, seed=1000 + i)
            yield lake(rows), rows
    if domain == "shelves":
        for i in range(100):
            letters = list("ABCDEF")
            rng.shuffle(letters)
            yield stacks(["".join(letters), "", ""], ["", "", "ABCDEF"]), None
    if domain == "python":

        def word():
            return "".join(rng.choices("AaBbeD-vX  ", k=rng.randint(6, 12)))

        seen = set()
        while len(seen) < 100:
            ops = tuple(rng.sample(list(OPS), 4))
            if ops in seen:
                continue
            pairs = [(word(), None) for _ in range(18)]
            values = [x for x, _ in pairs]
            for op in ops:
                new = list(map(OPS[op], values))
                if new[:4] == values[:4]:
                    break
                values = new
            else:
                if len(set(values[:4])) < 3:
                    continue
                seen.add(ops)
                pairs = list(zip([x for x, _ in pairs], values))
                if raw:
                    yield pairs
                else:
                    yield synthesis(pairs[:4], prune), pairs[4:]


def evaluate(domain, w, **opts):
    stats = Counter()
    for problem, extra in cases(domain, **opts):
        path, n = search(
            problem,
            w,
            {"lake": 45, "shelves": 150, "python": 40}[domain],
            6 if domain == "python" else 100,
        )
        stats["expanded"] += n
        if path is None:
            continue
        stats["found"] += 1
        if domain == "python":
            # Only trusted templates from OPS are compiled, never the example text.
            namespace = {}
            exec(program(path), namespace)
            if not all(namespace["transform"](x) == y for x, y in extra):
                continue
        elif domain == "lake":
            import gymnasium as gym

            env = gym.make("FrozenLake-v1", desc=extra, is_slippery=False)
            env.reset(seed=555)
            for move in path:
                _, reward, done, _, _ = env.step(move)
            assert reward == 1 and done
            env.close()
        else:
            state, expand, h = problem
            for move in path:
                state = dict(expand(state))[move]
            assert h(state) == 0
        stats["correct"] += 1
        stats["length"] += len(path)
    return dict(stats)


if __name__ == "__main__":
    for domain in ("lake", "shelves", "python"):
        for label, w in [
            ("breadth", (0, 0)),
            ("unit", (1, 0)),
            ("trained", None),
            ("greedy", (100, 0)),
        ]:
            print(domain, label, evaluate(domain, w), flush=True)
