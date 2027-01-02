"""Paired procedural transfer with and without reusable building blocks."""

import random
from procedures import process


def measure(prior):
    rng = random.Random(12328)
    learned = correct = refused = wrong = 0
    for _ in range(40):
        a, b = rng.randint(2, 15), rng.randint(1, 50)
        before = lambda x: a * x + b
        after = lambda x: x * x
        full = lambda x: after(before(x))

        def demos(name, f):
            return dict(
                role="user",
                content="Teach "
                + name
                + ": "
                + "; ".join(f"{x} -> {f(x)}" for x in (1, 3, 5, 8)),
            )

        turns = [demos("scale", before), demos("square", after)] if prior else []
        turns.append(demos("job", full))
        answer = process(turns)
        learned += int("combining" in answer)
        for q in (0, -7, 20):
            output = process(turns + [dict(role="user", content=f"Apply job: {q}")])
            if output == str(full(q)):
                correct += 1
            elif output.startswith("I haven't learned"):
                refused += 1
            else:
                wrong += 1
    print(
        "prior",
        prior,
        "compositions",
        learned,
        "of 40 correct",
        correct,
        "refused",
        refused,
        "wrong",
        wrong,
        "of 120",
    )


if __name__ == "__main__":
    measure(False)
    measure(True)
