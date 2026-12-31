"""Optional offline perception. No file or network fetching from chat messages."""

from functools import lru_cache
import base64, io, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
NAMES = (
    "tench",
    "English springer",
    "cassette player",
    "chain saw",
    "church",
    "French horn",
    "garbage truck",
    "gas pump",
    "golf ball",
    "parachute",
)


@lru_cache(2)
def load(name):
    with np.load(ROOT / (name + ".npz"), allow_pickle=False) as data:
        return dict(data)


def photo(raw):
    from PIL import Image
    from photo_features import describe
    from fit_photo import scores

    with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as image:
        if image.width * image.height > 12000000 or max(image.size) > 20 * min(
            image.size
        ):
            raise ValueError("Image is too large")
    m = load("photo")
    s = scores(describe(io.BytesIO(raw)).astype("f"), m)
    first, second = s.argsort()[-2:][::-1]
    return NAMES[first], bool(s[first] - s[second] >= m["cutoff"])


@lru_cache(1)
def filters():
    # Triangular mel filters followed by a cosine basis over frequency.
    edges = 700 * np.expm1(np.linspace(np.log1p(30 / 700), np.log1p(4000 / 700), 42))
    hz = np.linspace(0, 4000, 129)
    bank = np.array(
        [
            np.maximum(0, np.minimum((hz - l) / (c - l), (r - hz) / (r - c)))
            for l, c, r in zip(edges, edges[1:], edges[2:])
        ]
    )
    return bank.T, np.cos(
        np.pi * (np.arange(40)[:, None] + 0.5) * np.arange(1, 21) / 40
    )


def audio_features(raw):
    with wave.open(io.BytesIO(raw)) as w:
        sr = w.getframerate()
        if (
            w.getsampwidth() != 2
            or w.getnchannels() != 1
            or not 8000 <= sr <= 48000
            or not 0.06 <= w.getnframes() / sr <= 3
        ):
            raise ValueError("Use one short 16-bit mono PCM digit")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
    if sr != 8000:
        x = np.interp(np.arange(0, len(x), sr / 8000), np.arange(len(x)), x)
    if len(x) < 400 or x.std() < 2:
        raise ValueError("No audible digit")
    x = np.diff(x, prepend=0) + 0.03 * np.r_[0, x[:-1]]
    windows = np.lib.stride_tricks.sliding_window_view(x, 200)[::80] * np.hanning(200)
    energy = (windows**2).sum(1)
    voiced = np.flatnonzero(energy > energy.max() * 0.002)
    windows = windows[max(0, voiced[0] - 3) : voiced[-1] + 4]
    bank, cos = filters()
    if len(windows) < 2:
        raise ValueError("Digit too short")
    power = abs(np.fft.rfft(windows, 256)) ** 2
    m = np.log(power @ bank + 1.0)
    coeff = m @ cos
    n = len(coeff)
    profile = (
        np.cos(np.pi * (np.arange(n)[:, None] + 0.5) * np.arange(8) / n).T @ coeff / n
    )
    return np.r_[
        profile.ravel(), coeff.std(0), np.diff(coeff, axis=0).std(0), n
    ].astype("f")


def spoken(raw):
    m = load("spoken")
    x = (audio_features(raw) - m["mean"]) / m["sd"]
    s = x @ m["w"]
    best, runner = s.argsort()[-2:][::-1]
    return int(best), bool(s[best] - s[runner] >= m["cutoff"])


def read_part(part):
    if part["type"] == "image_url":
        url = part["image_url"]
        if isinstance(url, dict):
            url = url["url"]
        header, _, data = url.partition(",")
        if header not in ("data:image/jpeg;base64", "data:image/png;base64"):
            raise ValueError("Expected an inline JPEG or PNG")
        fn = photo
    else:
        data = part["input_audio"]["data"]
        fn = spoken
    if len(data) > 1800000:
        raise ValueError("Media exceeds request limit")
    return fn(base64.b64decode(data, validate=True))
