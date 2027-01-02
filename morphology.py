"""Use the same sequence learner on a second domain. Group the split by base form."""

from pathlib import Path
import hashlib, re, sys, zipfile
from learn_local import read, root
from sequence_memory import Sequence


def main(archive):
    with zipfile.ZipFile(archive) as z:
        pairs = {}
        for pos in ["verb", "noun", "adj"]:
            for line in z.read("wordnet/" + pos + ".exc").decode().splitlines():
                x, y, *_ = line.split()
                if x != y and re.fullmatch("[a-z]+", x + y):
                    pairs.setdefault(x, y)
    held = {
        x: y
        for x, y in pairs.items()
        if hashlib.sha256(("lemma " + y).encode()).digest()[0] < 48
    }
    source = root() / "lemma-train.txt"
    with source.open("x") as f:
        for x, y in pairs.items():
            if x not in held:
                print(x, *y, file=f)
    before = (root() / "speech.pls").read_bytes()
    model = Sequence(read("lemma", source))
    correct = sum("".join(model.predict(x)) == y for x, y in held.items())
    baseline = sum(
        re.sub(r"(ing|ed|es|s|er|est)$", "", x) == y for x, y in held.items()
    )
    print(
        "trained",
        len(pairs) - len(held),
        "suffix rule",
        baseline,
        "learned",
        correct,
        "of",
        len(held),
        "speech intact",
        before == (root() / "speech.pls").read_bytes(),
    )


if __name__ == "__main__":
    main(sys.argv[1])
