"""Make the synthetic shape pictures used by the workspace tests (fixed seed, exact ground truth).

    python3 ws/make_assets.py      writes ws/assets/shapes_NN.jpg and ws/assets/shapes.json
"""
import json, random
from pathlib import Path
from PIL import Image, ImageDraw

OUT = Path(__file__).parent / "assets"
PALETTE = {"red": (220, 30, 30), "green": (40, 160, 60), "blue": (30, 70, 210), "yellow": (240, 210, 30),
           "orange": (245, 140, 20), "purple": (130, 50, 170), "black": (20, 20, 20)}
KINDS = ("circle", "square", "triangle")


def draw(rng, n):
    W = 200
    im = Image.new("RGB", (W, W), (255, 255, 255))
    d = ImageDraw.Draw(im)
    boxes, shapes = [], []
    while len(shapes) < n:
        s = rng.randint(18, 56)
        x, y = rng.randint(4, W - s - 4), rng.randint(4, W - s - 4)
        if any(x < bx + bs + 6 and bx < x + s + 6 and y < by + bs + 6 and by < y + s + 6 for bx, by, bs in boxes):
            continue
        colour = rng.choice(list(PALETTE))
        kind = rng.choice(KINDS)
        c = PALETTE[colour]
        if kind == "circle":
            d.ellipse([x, y, x + s, y + s], fill=c)
        elif kind == "square":
            d.rectangle([x, y, x + s, y + s], fill=c)
        else:
            d.polygon([(x, y + s), (x + s, y + s), (x + s // 2, y)], fill=c)
        boxes.append((x, y, s))
        shapes.append({"colour": colour, "shape": kind, "size": s})
    return im, shapes


def main():
    OUT.mkdir(exist_ok=True)
    rng = random.Random(20261231)
    truth = {}
    for i in range(24):
        while True:
            im, shapes = draw(rng, rng.randint(2, 7))
            sizes = sorted(s["size"] for s in shapes)
            if sizes[-1] - sizes[-2] >= 6:      # the biggest shape is clearly the biggest
                break
        name = f"shapes_{i:02d}.jpg"
        im.save(OUT / name, quality=88)
        truth[name] = shapes
    (OUT / "shapes.json").write_text(json.dumps(truth, indent=1))


if __name__ == "__main__":
    main()
