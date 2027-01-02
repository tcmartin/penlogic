"""Word exact match accepts any listed variant. Error counts use the first pronunciation."""

import json, sys, time
from pathlib import Path
from sequence_memory import Sequence


def edit(a, b):
    row = list(range(len(b) + 1))
    for x in a:
        nxt = [row[0] + 1]
        for j, y in enumerate(b):
            nxt.append(min(row[j] + (x != y), 1 + row[j + 1], 1 + nxt[-1]))
        row = nxt
    return row[-1]


def bare(labels):
    return [x.rstrip("012") for x in labels]


def main(folder, part):
    cases = json.loads((folder / "reading" / (part + ".json")).read_text())
    model = Sequence(folder / "speech.pls")
    for local in ([False] if "--stress" in sys.argv else [True, False]):
        t = time.monotonic()
        hits = plain = errors = total = 0
        for i, (x, answers) in enumerate(cases):
            p = model.predict(x, local, single_stress="--stress" in sys.argv)
            hits += p in answers
            plain += bare(p) in list(map(bare, answers))
            errors += edit(bare(p), bare(answers[0]))
            total += len(answers[0])
            if (i + 1) % 3000 == 0:
                print("processed", i + 1, flush=True)
        print(
            part,
            (
                "character only"
                if local
                else ("stress" if "--stress" in sys.argv else "context")
            ),
            "exact",
            hits,
            "unstressed",
            plain,
            "of",
            len(cases),
            "phone errors",
            errors,
            "of",
            total,
            "seconds",
            round(time.monotonic() - t, 2),
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
