"""Invent labels at runtime. Test on different terms, then add classes without changing older examples."""

from weight_space import selector, predict_labels

groups = [
    "violin trumpet piano guitar flute cello drums",
    "red yellow blue green purple orange pink",
    "car bus truck bicycle taxi train motorcycle",
    "cat dog horse sheep cow pig goat",
    "doctor nurse surgeon dentist physician pharmacist therapist",
    "rain snow storm thunder wind lightning hail",
    "copper gold silver steel iron aluminum zinc",
    "sister mother brother father aunt uncle cousin",
]
if __name__ == "__main__":
    model = selector()
    examples = []
    tests = []
    previous = []
    for i, group in enumerate(groups):
        tokens = group.split()
        label = "id" + str((i * 7 + 3) % 13)
        examples.extend((w, label) for w in tokens[:2])
        tests.extend((w, label) for w in tokens[2:])
        if i == 0:
            continue
        hits = [predict_labels(model, examples, x) == y for x, y in tests]
        losses = sum(a and not b for a, b in zip(previous, hits))
        print(
            len(examples),
            "examples",
            sum(hits),
            "of",
            len(tests),
            "previous hits lost",
            losses,
            "unseen words",
            sum(w not in model.index for w, _ in tests),
            flush=True,
        )
        assert all(predict_labels(model, examples, x) == y for x, y in examples)
        previous = hits
