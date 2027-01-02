"""Measure interference through user-visible chat, history replay and older named tasks."""

from procedures import save, load
import tempfile, random
from pathlib import Path
import chat, json


def main():
    rng = random.Random(1888)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "lesson"
        history = []

        def ask(text):
            msg = dict(role="user", content=text)
            return chat.respond(history + [msg])[0]

        probes = []
        for i in range(100):
            labels = ["amber", "blue", "white"]
            rng.shuffle(labels)
            data = [
                [[i2 * 10 + j, j], label]
                for i2, label in enumerate(labels)
                for j in [0, 1, 2]
            ]
            text = "/study skill" + str(i) + " " + json.dumps(data)
            ack = ask(text)
            if not ack.startswith("Stored"):
                raise RuntimeError(ack)
            save(path, text, ack)
            history.append(dict(role="user", content=text))
            for j, label in enumerate(labels):
                q = f"/predict skill{i} [{10*j+3},1]"
                probes.append((q, label, ask(q)))
        history = load(path)
        after = [ask(q) for q, label, pred in probes]
        print(
            "tasks",
            len(history),
            "queries",
            len(probes),
            "initial hits",
            sum(y == p for q, y, p in probes),
            "unchanged",
            sum(p == a for (_, _, p), a in zip(probes, after)),
            "journal bytes",
            path.stat().st_size,
        )


if __name__ == "__main__":
    main()
