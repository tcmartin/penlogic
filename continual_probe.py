"""Exercise portable learning, transfer, rejection, and recovery across clean process boundaries."""

import random, subprocess, tempfile, sys, time
from pathlib import Path


def main(bundle):
    rng = random.Random(7834)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "lessons.jsonl"

        def run(turns):
            start = time.monotonic()
            out = subprocess.run(
                [
                    sys.executable,
                    "-BS",
                    str(bundle.resolve() / "src/mini.py"),
                    "--history",
                    str(path),
                ],
                cwd=tmp,
                input="\n".join(turns) + "\n",
                text=True,
                capture_output=True,
                check=True,
                timeout=80,
            )
            lines = out.stdout.splitlines()
            assert len(lines) == len(turns), out
            return lines, round((time.monotonic() - start) * 1000, 1)

        demos = []
        probes = []
        targets = []
        for i in range(48):
            a, b = rng.choice([-7, -3, 2, 5, 9]), rng.randrange(-50, 50)
            f = lambda x: a * x + b if i < 24 else a * x * x + b
            demos.append(
                f"Teach op{i}: " + "; ".join(f"{x} -> {f(x)}" for x in (1, 3, 7))
            )
            for x in (-4, 12, 63):
                probes.append(f"Apply op{i}: {x}")
                targets.append(str(f(x)))
        print("initial", run(probes[:1])[0])
        print("learn", sum("I learned" in t for t in run(demos)[0]), len(demos))
        for phase in ("first", "after"):
            got, ms = run(probes)
            print(
                phase,
                "novel inputs",
                sum(a == b for a, b in zip(got, targets)),
                len(got),
                "wall ms",
                ms,
            )
            if phase == "first":
                before = got
                additions = [
                    f"Teach tag{i}: cat -> {i}-CAT; dog -> {i}-DOG" for i in range(32)
                ]
                print(
                    "new text procedures",
                    sum("I learned" in t for t in run(additions)[0]),
                )
                conflicts = [f"Teach op{i}: 1 -> 99999" for i in range(48)]
                print("conflicts rejected", sum("kept" in t for t in run(conflicts)[0]))
            else:
                print("retained", sum(a == b for a, b in zip(before, got)), len(got))
        print("composition", run(["Apply op0 | tag7: 11", "What about 13?"])[0])
        print(
            "text transfer",
            sum(
                t == f"{i}-RIVER"
                for i, t in enumerate(
                    run([f"Apply tag{i}: river" for i in range(32)])[0]
                )
            ),
        )
        print("stored bytes", path.stat().st_size)
        print(
            "semantic routing",
            run(
                [
                    "Learn labels: red -> tag1; blue -> tag1; piano -> tag2; trumpet -> tag2",
                    "Apply ?green: sky",
                    "Apply ?violin: sky",
                ]
            )[0],
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
