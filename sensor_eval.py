"""Compare fixed visual encoders on new simulator renders. No saved benchmark episodes."""

import sys, time
from pathlib import Path
import numpy as np
from jepa_sensor import encode
from jepa_patch import normalize, predict, basis


def main(root):
    start = time.monotonic()
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(root / "src"))
    import sim, model

    torch.set_num_threads(1)
    torch.manual_seed(1937)
    n = 256
    data = load_file(str(root / "weights/model.safetensors"), device="cpu")
    original = model.Encoder().eval()
    original.load_state_dict(
        {k[8:]: v for k, v in data.items() if k.startswith("encoder.")}
    )
    with torch.inference_mode():
        state = (torch.rand(n, 5) * 2 - 1) * torch.tensor(
            [0.88, 0.88, 0.63, 0.63, 3.141593]
        )
        x = torch.cat([sim.render(batch, res=112) for batch in state.split(16)])

        def full(z):
            return original((z - data["img_mean"]) / data["img_std"]).numpy()

        full(x[:4])
        encode(x[:4])
        feats = {}
        for key, compute in [("original", full), ("compact", encode)]:
            begin = time.monotonic()
            feats[key] = np.vstack([compute(batch) for batch in x.split(16)])
            print(
                key,
                "CPU FP32, batch 16, scenes/s",
                round(n / (time.monotonic() - begin), 2),
                flush=True,
            )
        print(
            "mean encoder cosine",
            float(
                (normalize(feats["original"]) * normalize(feats["compact"]))
                .sum(1)
                .mean()
            ),
            flush=True,
        )
        small = torch.nn.functional.avg_pool2d(x, 8).numpy()
    feats["RGB pixels"] = small.reshape(n, -1)
    feats["patch"] = small.mean(1).reshape(n, -1) @ basis()[0].T
    feats["RGB 4x4"] = torch.nn.functional.avg_pool2d(x, 28).numpy().reshape(n, -1)
    # Each classifier gets 32 calibration examples, then predicts a quadrant from the image.
    for key, f in feats.items():
        y = normalize(f - f[:32].mean(0))
        gram = y @ y.T
        counts = []
        for offset in [0, 2]:
            labels = (state[:, offset] > 0).long() + 2 * (
                state[:, offset + 1] > 0
            ).long()
            p = predict(gram, 32, np.eye(4)[labels[:32].numpy()])
            counts.append(int((p.argmax(1) == labels[32:].numpy()).sum()))
        print(key, "pusher, block quadrant", counts, "of", n - 32, flush=True)
    print(
        "wall seconds including imports", round(time.monotonic() - start, 2), flush=True
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
