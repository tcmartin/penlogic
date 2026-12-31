"""Three to five operations per question. Hand-authored outside the training templates."""

import random, json
from collections import Counter
from unittest.mock import patch
import chat, combine
from train_td import train
from td_ops import policy


def cases():
    r = random.Random(22101)
    for _ in range(20):
        n = r.randint(10, 90)
        name = r.choice(
            [
                "Simone",
                "Artemis",
                "Francesca",
                "Tobias",
                "Imogen",
                "Abraham",
                "Nolan",
                "Ravi",
            ]
        )
        nums = r.sample(range(2, 20), 6)
        loc = r.choice(["attic", "barn", "school", "studio", "warehouse", "bedroom"])
        vowels = sum(c in "aeiou" for c in name.lower())
        mem = [dict(role="user", content="My name is " + name + ".")]
        tool = [dict(role="tool", content=json.dumps({"price": n, "scores": nums}))]
        story = [dict(role="user", content=f"Kai moved to the {loc}.")]
        yield "memory", mem, "Start with my name, then tally its vowels, then triple the count, then add 17", vowels * 3 + 17
        yield "memory", mem, "Use my name; reverse the spelling; put that in caps; count letters; square that number", len(
            name
        ) ** 2
        yield "memory", mem, "Take my name, then count its consonants, then multiply by 4, then subtract 1", (
            len(name) - vowels
        ) * 4 - 1
        yield "tool", tool, "Use the price; increase it by 6; double the new amount; total the digits", sum(
            map(int, str((n + 6) * 2))
        )
        yield "tool", tool, "Begin with the scores, then select the largest, then add 7, then calculate its square", (
            max(nums) + 7
        ) ** 2
        yield "tool", tool, "Take the scores; put them in reverse order; get the first entry; multiply by 9; add 2", nums[
            -1
        ] * 9 + 2
        yield "story", story, "Where is Kai? Then calculate the length, then square it, then subtract 2", len(
            loc
        ) ** 2 - 2
        yield "story", story, "Start with where Kai is; write that backwards; give its vowels count; double the result", 2 * sum(
            c in "aeiou" for c in loc
        )
        yield "story", story, "Where is Kai? Then use all caps, then reverse the text, then show it in lowercase", loc[
            ::-1
        ]
        yield "number", [], f"Use {n}, then subtract 6, then multiply by 7, then tell me the sum of the digits", sum(
            map(int, str((n - 6) * 7))
        )
        yield "number", [], f"Start with {n}; double the amount; add 5; multiply by 3; subtract 4; square the answer", (
            (2 * n + 5) * 3 - 4
        ) ** 2
        yield "number", [], f"Begin with {n}, then take its square, then add 1, then report the parity of the result", (
            "even" if n % 2 else "odd"
        )
        yield "list", [], f"Start with {nums}; take the lowest entry; boost it by 9; double the answer", (
            min(nums) + 9
        ) * 2
        yield "list", [], f"Use {nums}, then flip the order, then choose the last item, then square that", nums[
            0
        ] ** 2
        yield "list", [], f"Start with {nums}; total the numbers; add 12; triple it", (
            sum(nums) + 12
        ) * 3
        yield "literal", [], f'Use "{name}", then turn it backwards, then count the letters, then add 21', len(
            name
        ) + 21


def evaluate():
    tables = {
        "immediate": train(0, 0),
        "td0": train(0.93, 0),
        "traces": policy(),
        "expanded": policy(),
    }
    totals = {}
    for key in ["original", "chat"] + list(tables):
        counts = Counter()
        for source, history, text, expected in cases():
            messages = history + [dict(role="user", content=text)]
            if key in tables:
                out, trace = combine.plan(
                    text,
                    chat.replay(history),
                    messages,
                    {},
                    tables[key],
                    key == "expanded",
                )
                reply = str(out) if out is not None else ""
            else:
                if key == "original":
                    with patch("combine.respond", return_value=None):
                        reply = chat.respond(messages)[0]
                else:
                    reply = chat.respond(messages)[0]
                if reply.startswith("I can't"):
                    reply = ""
                reply = reply.strip().rstrip(".")
            good = reply == str(expected)
            counts.update(
                n=1, exact=good, wrong=bool(reply) and not good, refused=not reply
            )
            counts[source] += good
        totals[key] = dict(counts)
        print(key, dict(counts), flush=True)
    return totals


if __name__ == "__main__":
    evaluate()
