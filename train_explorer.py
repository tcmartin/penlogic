"""Select an exploration schedule by behavioral fidelity, then simulator interaction cost."""

import json, random, sys
from pathlib import Path
from trace_school import School, follow
from workshop_eval import warehouse, equivalent


def random_machine(seed):
    rng = random.Random(seed)
    return [
        {
            a: [rng.randrange(18), rng.choice(["yes", "no"])]
            for a in ["red", "green", "blue"]
        }
        for i in range(18)
    ]


def dispatch(seed):
    # Unseen family. Orders flow through a finite buffer, then packing and shipping.
    r = random.Random(seed)
    capacity = r.randint(3, 7)
    batch = r.randint(1, 3)
    slots = [(x, y) for x in range(capacity + 1) for y in range(batch + 1)]
    graph = []
    for x, y in slots:

        def edge(i, j, msg):
            if (i, j) not in slots:
                return [slots.index((x, y)), "blocked"]
            return [slots.index((i, j)), msg]

        graph.append(
            dict(
                arrive=edge(x + 1, y, "ok"),
                pack=edge(x - 1, y + 1, "ok"),
                ship=edge(x, y - batch, "shipped"),
                discard=edge(x - 1, y, "ok"),
            )
        )
    return graph


def run(machines, policy):
    equal = steps = queries = 0
    for seed, world in machines:
        agent = School(tuple(world[0]), lambda s: follow(world, s)[1])
        graph = agent.learn(seed, **policy)
        equal += equivalent(world, graph)
        steps += agent.steps
        queries += len(agent.traces)
    return [equal, steps, queries]


def main(folder):
    train = [(s, warehouse(s, 4)) for s in range(82, 86)] + [
        (s, random_machine(s)) for s in range(7, 11)
    ]

    def policies():
        yield {}
        for w, l in [(0, 8), (12, 8), (40, 12), (80, 16), (128, 24)]:
            for d in [False, True]:
                yield dict(walks=w, length=l, directed=d)

    best = None
    for p in policies():
        result = run(train, p)
        print("fit", p, result, flush=True)
        score = result[0], -result[1]
        if best is None or score > best[0]:
            best = score, p
    policy = best[1]
    print("selected", policy, flush=True)
    (folder / "policy.json").write_text(json.dumps(policy))
    for task in [warehouse, random_machine, dispatch]:
        test = [(s, task(s)) for s in range(7603, 7615)]
        print(
            task.__name__,
            "of 12 baseline",
            run(test, {}),
            "selected",
            run(test, policy),
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
