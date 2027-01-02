"""End-to-end test of learned cues and changing simulator goals, with fresh resets."""

from pathlib import Path
import json, sys, math, os
from push_control import target, array, library, factor
import chat


def main(root, reset_seed):
    import torch

    sys.path.insert(0, str(root / "src"))
    import sim

    torch.set_num_threads(1)
    examples = [
        "red -> Q",
        "blue -> Q",
        "piano -> L",
        "trumpet -> L",
        "horse -> V",
        "dog -> V",
    ]
    history = [dict(role="user", content="Learn labels: " + "; ".join(examples))]
    goals = {"Q": [-0.18, 0.0, 0.785], "L": [0.15, -0.12, -0.6], "V": [0.0, 0.18, 1.4]}
    trials = [
        (c, t)
        for c, group in zip(
            goals,
            [
                "green purple pink yellow",
                "violin flute guitar drums",
                "pig goat cat sheep",
            ],
        )
        for t in group.split()
    ]
    trials *= 2
    s = sim.reset(
        len(trials), "cpu", torch.Generator().manual_seed(reset_seed)
    ).double()
    plans = [[0.0] * 10 for _ in trials]
    intended = torch.tensor(
        [[0.0, 0.0, *goals[c]] for c, t in trials], dtype=torch.float64
    )
    correct = torch.zeros(len(s), dtype=torch.bool)
    done = correct.clone()
    selected = torch.zeros_like(intended)
    active = done.clone()
    for tick in range(40):
        moves = torch.zeros((len(s), 2), dtype=s.dtype)
        for i, (label, cue) in enumerate(trials):
            if done[i]:
                continue
            task = dict(
                seed=1000 * i + tick,
                cue=cue,
                goals=goals,
                state=s[i].tolist(),
                plan=plans[i],
            )
            answer = chat.respond(
                history + [dict(role="user", content="/pushsim " + json.dumps(task))]
            )[0]
            if answer.startswith("Use /pushsim"):
                continue
            out = json.loads(answer)
            correct[i] = out["label"] == label
            active[i] = True
            selected[i, 2:] = torch.tensor(out["goal"], dtype=s.dtype)
            if not out["steps"]:
                done[i] = True
                continue
            plans[i] = out["next_plan"]
            moves[i] = torch.tensor(out["action"], dtype=s.dtype)
        for _ in range(10):
            s = sim.step(s, moves)
        done |= sim.state_success(s, selected) & active
        if (tick + 1) % 10 == 0:
            print(
                "steps",
                10 * (tick + 1),
                "selected goals reached",
                int(done.sum()),
                flush=True,
            )
    print(
        "cue correct",
        int(correct.sum()),
        "selected reached",
        int(done.sum()),
        "intended reached",
        int((done & correct).sum()),
        "of",
        len(trials),
        flush=True,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]) if len(sys.argv) > 2 else 58341)
