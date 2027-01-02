"""Time matched workloads on the same host, including the initial model open."""

import time, random, os, json


def main():
    t0 = time.perf_counter()
    from weight_space import label_space, predict_labels
    from category_transfer import categories

    model = categories()
    s = label_space()
    t1 = time.perf_counter()
    term = list(s.index)
    rng = random.Random(822)
    groups = [rng.sample(term, 11) for _ in range(64)]

    def rank(x):
        return model.choose(x[0], x[1:6])

    def label(x):
        return predict_labels(
            s, [(v, str(i // 2)) for i, v in enumerate(x[:10])], x[-1]
        )

    print(
        "mode",
        type(model).__name__,
        "import + open ms",
        round((t1 - t0) * 1000, 3),
        flush=True,
    )
    for name, fn in [("five alternatives", rank), ("ten examples", label)]:
        for stage in ("first", "repeat"):
            wall = []
            cpu = []
            for row in groups:
                start = time.perf_counter_ns()
                clock = time.process_time_ns()
                fn(row)
                cpu.append((time.process_time_ns() - clock) / 1e6)
                wall.append((time.perf_counter_ns() - start) / 1e6)
            print(
                name,
                stage,
                "wall p50 p95 ms",
                *[round(sorted(wall)[i], 4) for i in [32, 60]],
                "cpu median",
                round(sorted(cpu)[32], 4),
                flush=True
            )


if __name__ == "__main__":
    main()
