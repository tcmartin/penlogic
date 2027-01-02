"""Fresh synthetic states. One split per seed, independent of the first visual comparison."""

from collections import Counter
import numpy as np
import sys, time
from pathlib import Path
from jepa_sensor import encode
from hybrid_vision import views, classify_views


def main(root):
    start = time.monotonic()
    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(root / "src"))
    import sim

    counts = [Counter(), Counter()]
    chosen = [Counter(), Counter()]
    for seed in [673, 814, 911, 1242]:
        torch.manual_seed(seed)
        state = (torch.rand(120, 5) * 2 - 1) * torch.tensor(
            [0.88, 0.88, 0.63, 0.63, 3.141593]
        )
        frames = []
        for batch in state.split(15):
            rgb = (sim.render(batch, res=112) * 255).round() / 255
            frames.append(rgb)
        z = np.vstack([encode(x) for x in frames])
        reps = views(torch.cat(frames).numpy(), z)
        for j in [0, 1]:
            a = 2 * j
            labels = (state[:, a] > 0).long() + 2 * (state[:, a + 1] > 0).long()
            winner, answers = classify_views(reps, np.eye(4)[labels[:24].numpy()])
            chosen[j][winner] += 1
            for k, v in answers.items():
                counts[j][k] += int((v.argmax(1) == labels[24:].numpy()).sum())
            counts[j]["hybrid"] += int(
                (answers[winner].argmax(1) == labels[24:].numpy()).sum()
            )
            print(seed, j, winner, flush=True)
    for j in [0, 1]:
        print(
            ["pusher", "block"][j],
            dict(counts[j]),
            "of 384 selected",
            dict(chosen[j]),
            flush=True,
        )
    print("wall seconds", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
