"""Bounded, offline chat interfaces for grid induction, endgames and choice ranking."""

from functools import lru_cache
from pathlib import Path
import json, os


@lru_cache(1)
def values():
    data = json.loads(Path(__file__).with_name("endgames.json").read_text())
    return {tuple(tuple(map(tuple, g)) for g in groups): v for groups, v in data}


@lru_cache(1)
def knowledge(path):
    from knowledge import Ranker

    return Ranker(Path(path))


def request(name, arg):
    obj = json.loads(arg)
    if not isinstance(obj, dict):
        raise ValueError
    if name == "/boxes":
        from chains import Board, chooser

        h, w = obj.get("size", [3, 3])
        if not all(type(n) == int and 1 <= n <= 6 for n in (h, w)):
            raise ValueError
        b = Board(h, w)
        edges = obj.get("open")
        if (
            not isinstance(edges, list)
            or not 1 <= len(edges) <= 12
            or not all(type(i) == int and 0 <= i < b.n for i in edges)
            or len(edges) != len(set(edges))
        ):
            raise ValueError
        s = sum(1 << i for i in edges)
        e = chooser(b, values(), 3)(s, list(b.moves(s)))
        return f"Play edge {e.bit_length()-1}. Immediate boxes gained: {b.gain(s,e)}."
    if name == "/grid":
        from compose_grid import solve_task

        def validate(g):
            if (
                not isinstance(g, list)
                or not 1 <= len(g) <= 30
                or not all(
                    isinstance(row, list)
                    and 1 <= len(row) <= 30
                    and len(row) == len(g[0])
                    and all(type(x) == int and 0 <= x <= 9 for x in row)
                    for row in g
                )
            ):
                raise ValueError
            return g

        examples = obj.get("examples")
        if not isinstance(examples, list) or not 1 <= len(examples) <= 8:
            raise ValueError
        demos = [(validate(x), validate(y)) for x, y in examples]
        prediction, rule = solve_task(demos, [validate(obj.get("query"))])[0]
        return json.dumps({"prediction": prediction, "rule": rule})
    if name == "/choice":
        path = os.environ.get("PENLOGIC_PRACTICE")
        if not path or not Path(path).is_file():
            return "Set PENLOGIC_PRACTICE to the local practice.jsonl file."
        q = obj.get("question")
        options = obj.get("choices")
        if (
            not isinstance(options, list)
            or len(options) != 4
            or not all(isinstance(t, str) and 0 < len(t) <= 4000 for t in [q] + options)
        ):
            raise ValueError
        pred, _ = knowledge(path).predict([(q, options)])
        return "My guess is " + options[pred[0]] + "."
