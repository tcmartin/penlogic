"""Probe the language model with equivalent rewrites and unseen movement verbs."""

import re, json, sys
from pathlib import Path
from collections import defaultdict
from stories import parse, answer
from language_eval import rows, UNSEEN


def canonical(line):
    # Restore a fronted prepositional phrase to the end of its clause.
    match = re.fullmatch(r"((?:to|into|in|at) [^,]+),\s*(.+?)[.]?", line.strip(), re.I)
    return f"{match[2]} {match[1].lower()}." if match else line


def frame(line):
    # Keep function words and the number of arguments. Ignore entity names.
    _, _, verb, args = parse(line)
    tail = line.lower().partition(" " + verb + " ")[2]
    return len(args), tuple(
        w for w in tail.split() if w in ("to", "into", "up", "down", "the", "back")
    )


def infer(root, rules):
    observed = defaultdict(set)
    for t in [1, 7, 8]:
        for lines, _, _ in rows(root, t, "train"):
            for line in lines:
                verb = parse(line)[2]
                if verb in rules:
                    observed[frame(line)].add(rules[verb])
    return {k: next(iter(v)) for k, v in observed.items() if len(v) == 1}


def adapt(lines, q, rules, frames):
    local = rules.copy()
    for line in lines:
        verb = parse(line)[2]
        if verb not in local and frame(line) in frames:
            local[verb] = frames[frame(line)]
    return answer(lines, q, local)


def probe(root):
    rules = json.loads(Path(__file__).with_name("verbs.json").read_text())
    frames = infer(root, rules)
    cached = json.loads(Path(__file__).with_name("frames.json").read_text())
    assert frames == {(n, tuple(w)): op for n, w, op in cached}
    print("task n renamed unseen_verbs adapted fronted_destination canonicalized")
    for task in UNSEEN:
        totals = [0] * 6
        for lines, q, y in rows(root, task, "test"):
            words = sorted(
                {
                    w
                    for line in lines
                    for w in parse(line)[1]
                    if w not in ("he", "she", "they")
                }
            )
            aliases = dict(
                zip(
                    words,
                    [
                        "Nora",
                        "Inez",
                        "Omar",
                        "Kai",
                        "Luca",
                        "Tess",
                        "Pia",
                        "Drew",
                        "Wes",
                        "Uma",
                    ],
                )
            )

            def rename(s):
                return re.sub(r"\b\w+\b", lambda m: aliases.get(m[0].lower(), m[0]), s)

            renamed = [rename(s) for s in lines]
            question = rename(q)
            synonyms = {
                "went": "walked",
                "journeyed": "hiked",
                "moved": "ran",
                "travelled": "drove",
            }
            changed = [
                re.sub(
                    r"\b(went|journeyed|moved|travelled)\b", lambda m: synonyms[m[0]], s
                )
                for s in renamed
            ]
            fronted = [
                re.sub(
                    r"^(.*) (walked|hiked|ran|drove)( back)? to the (\w+)(.*)$",
                    r"To the \4, \1 \2\3\5",
                    s,
                )
                for s in changed
            ]
            for i, v in enumerate(
                [
                    True,
                    answer(renamed, question, rules) == y,
                    answer(changed, question, rules) == y,
                    adapt(changed, question, rules, frames) == y,
                    adapt(fronted, question, rules, frames) == y,
                    adapt(list(map(canonical, fronted)), question, rules, frames) == y,
                ]
            ):
                totals[i] += v
        print(task, *totals)


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
