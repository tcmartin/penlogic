from events import reason, teach
from reason import story


def location(v):
    return f"Nora went to the lab. Nora {v} to the library. Where is Nora?"


def movement():
    feedback = {}
    for label, verbs in [
        ("library", "rushed rode sailed hurried"),
        ("lab", "wrote nodded shouted objected"),
    ]:
        for v in verbs.split():
            k, op = teach(location(v), label, feedback)
            feedback[k] = op
    for label, verbs in [
        (
            "library",
            "wandered marched returned came headed flew raced dashed climbed crawled stormed sped",
        ),
        (
            "lab",
            "responded replied appealed reported called signaled yelled whispered talked gestured emailed",
        ),
    ]:
        tests = verbs.split()
        print(label, len(tests))
        for name, models, fb in [
            ("grammar", None, {}),
            ("seeds", (), {}),
            ("Qwen4", ("Qwen4",), {}),
            ("Muse", ("Muse",), {}),
            ("both", ("Qwen4", "Muse"), {}),
            ("both+feedback", ("Qwen4", "Muse"), feedback),
        ]:
            failed = [
                v
                for v in tests
                if (
                    story(location(v))
                    if models is None
                    else reason(location(v), fb, models)[0]
                )
                != label
            ]
            print(name, len(tests) - len(failed), "errors", failed)
    for direction, verbs in [
        (
            "to",
            "gave handed passed sold lent delivered donated mailed shipped sent tossed transferred",
        ),
        (
            "from",
            "took got received borrowed accepted bought acquired collected grabbed caught",
        ),
    ]:
        pairs = []
        for v in verbs.split():
            sender, receiver = ("Nora", "Kai") if direction == "to" else ("Kai", "Nora")
            s = f"Nora moved to the lab. Kai moved to the lab. {sender} got the key. Nora {v} the key {direction} Kai. {sender} went to the park. {receiver} went to the library. "
            pairs.append((s + "Where is the key?", "library"))
            pairs.append((s + f"What is {sender} carrying?", "nothing"))
        print(
            direction,
            len(pairs),
            sum(story(q) == y for q, y in pairs),
            sum(reason(q)[0] == y for q, y in pairs),
        )


if __name__ == "__main__":
    movement()
