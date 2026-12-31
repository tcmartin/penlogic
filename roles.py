"""Induce questions over an ordered log of (giver, item, recipient) triples."""

from itertools import permutations

from pathlib import Path
import re, sys, json

GIVE = {
    "gave",
    "handed",
    "passed",
    "sold",
    "lent",
    "delivered",
    "donated",
    "mailed",
    "shipped",
    "sent",
    "tossed",
    "transferred",
}
GET = {
    "took",
    "got",
    "received",
    "borrowed",
    "accepted",
    "bought",
    "acquired",
    "collected",
    "grabbed",
    "caught",
}
PATTERN = re.compile(r"^(\w+) (\w+) (?:the |a )?(\w+) (from|to) (\w+)\.?$", re.I)


def transfer(line):
    m = PATTERN.fullmatch(line.strip())
    if m:
        agent, verb, obj, prep, other = m.groups()
        if prep.lower() == "from" and verb.lower() in GET:
            return other, obj, agent
        if prep.lower() == "to" and verb.lower() in GIVE:
            return agent, obj, other


def parse_query(events, question):
    entities = {name for triple in events for name in triple}
    words = re.findall(r"\w+", question)
    return " ".join("_" if w in entities else w.lower() for w in words), [
        w for w in words if w in entities
    ]


def query(events, args, rule):
    for triple in reversed(events):
        if all(triple[k] == arg for k, arg in zip(rule, args)):
            return triple[rule[-1]]


class RoleLearner:
    def __init__(self):
        self.options = {}

    def update(self, events, question, label):
        key, args = parse_query(events, question)
        if len(args) > 2:
            return
        scores = self.options.setdefault(
            key, dict.fromkeys(permutations(range(3), len(args) + 1), 0)
        )
        for rule in scores:
            scores[rule] += int(query(events, args, rule) == label)

    def rules(self):
        out = {}
        for key, scores in self.options.items():
            winners = [r for r, v in scores.items() if v == max(scores.values())]
            if len(winners) == 1:
                out[key] = winners[0]
        return out


def lookup(events, question, rules):
    key, args = parse_query(events, question)
    if key in rules:
        return query(events, args, rules[key])


def train(root):
    from language_eval import rows

    model = RoleLearner()
    for i, (lines, q, y) in enumerate(rows(root, 5, "train")):
        if i == 64:
            break
        events = [e for s in lines if (e := transfer(s))]
        model.update(events, q, y)
        if i + 1 in (2, 4, 8, 16, 32, 64):
            print(i + 1, "observations", len(model.rules()), "unique interpretations")
    return model.rules()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rules = train(root)
    print(rules)
    Path("roles.json").write_text(json.dumps(rules, indent=1) + "\n")
