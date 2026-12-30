"""Split the learned operators before search."""

from induction import propose, residual_search


def fragmented(demos, templates, depth):
    extras = list(
        dict.fromkeys(
            (part,) for program in propose(templates, demos) for part in program
        )
    )
    answer, _ = residual_search(demos, depth, extras)
    if answer:
        return answer
    for op, default in [(">=", "x"), ("<=", "x"), (">=", "()")]:
        acted = [(x, y) for x, y in demos if y != (x if default == "x" else ())]
        if len(acted) < 3:
            continue
        threshold = (min if op == ">=" else max)(len(x) for x, y in acted)
        subset = [
            (x, y)
            for x, y in demos
            if (len(x) >= threshold if op == ">=" else len(x) <= threshold)
        ]
        if len(subset) == len(demos):
            continue
        branch, _ = residual_search(subset, depth, extras)
        if branch:
            return (f"({' + '.join(branch)} if len(x){op}{threshold} else {default})",)
    return None
