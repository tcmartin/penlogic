"""Build a new, named, immutable skill. Installing never changes an existing name."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, json, os, re, subprocess


def root():
    return Path(
        os.environ.get(
            "PENLOGIC_SKILLS", Path(__file__).resolve().parent.parent / "learner-v1"
        )
    )


def destination(name, kind):
    if not re.fullmatch("[a-z0-9_-]{1,40}", name):
        raise ValueError("invalid skill name")
    path = root() / (
        name + ".pls" if kind == "sequence" else "machines/" + name + ".json"
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    return path


def read(name, source, epochs=6):
    from sequence_memory import Sequence

    path = destination(name, "sequence")
    with TemporaryDirectory(dir=path.parent) as folder:
        base = Path(folder)
        trainer = base / "fit"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                str(Path(__file__).with_name("sequence_fit.cpp")),
                "-o",
                str(trainer),
            ],
            check=True,
            timeout=150,
        )
        with source.open(encoding="utf8") as f:
            for i, line in enumerate(f):
                fields = line.split()
                if (
                    i >= 500000
                    or len(fields) < 2
                    or not fields[0].isascii()
                    or not 1 <= len(fields[0]) <= 64
                    or any(c in fields[0] for c in "^$")
                    or len(fields) > 129
                ):
                    raise ValueError(f"bad training row {i+1}")
        tmp = base / "new.pls"
        subprocess.run(
            [str(trainer), str(source), str(tmp), str(epochs)], check=True, timeout=1800
        )
        Sequence(tmp).buf.close()
        os.link(tmp, path)
    return path


def practice(name, actions, observe, limit=50000, seed=304):
    from sparse_school import AdaptiveSchool
    from trace_school import save

    path = destination(name, "machine")
    learner = AdaptiveSchool(actions, observe, limit)
    model = learner.learn(seed)
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "new.json"
        save(model, tmp)
        os.link(tmp, path)
    return dict(
        model=str(path),
        states=len(model),
        experiments=learner.calls,
        actions=learner.steps,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument(
        "source",
        type=Path,
        help="Each line contains one input string and whitespace-separated output tokens.",
    )
    parser.add_argument("--epochs", type=int, choices=range(1, 21), default=6)
    args = parser.parse_args()
    print("installed", read(args.name, args.source, args.epochs))
