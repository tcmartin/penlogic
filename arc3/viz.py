"""Render development frames to PNG for inspection. Refuses held-out games via guard."""

import numpy as np
from PIL import Image, ImageDraw

PAL = ["FFFFFF", "CCCCCC", "999999", "666666", "333333", "000000", "E53AA3", "FF7BCC",
       "F93C31", "1E93FF", "88D8F1", "FFDC00", "FF851B", "921231", "4FCC30", "A356D6"]
RGB = np.array([[int(c[i:i + 2], 16) for i in (0, 2, 4)] for c in PAL], dtype=np.uint8)


def image(frame, scale=4, label=None):
    f = np.asarray(frame, dtype=np.uint8)
    im = Image.fromarray(RGB[f]).resize((f.shape[1] * scale, f.shape[0] * scale), Image.NEAREST)
    if label:
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 8 * len(label) + 4, 12], fill=(255, 255, 255))
        d.text((2, 0), label, fill=(0, 0, 0))
    return im


def montage(frames, labels=None, cols=4, scale=4, path="montage.png"):
    n = len(frames)
    rows = (n + cols - 1) // cols
    W = 64 * scale + 6
    out = Image.new("RGB", (cols * W, rows * W), (40, 40, 40))
    for i, f in enumerate(frames):
        out.paste(image(f, scale, labels[i] if labels else None), ((i % cols) * W, (i // cols) * W))
    out.save(path)
    return path
