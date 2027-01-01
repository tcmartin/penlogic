"""Vision as a producer of values: class name (photo.npz ridge classifier, Imagenette classes) and
image facts (objects with colour, shape and area, from colour segmentation)."""
import io, re
from functools import lru_cache
from flow import Fail
from ws.core import op

IMG = r"(?:picture|image|photo|photograph|pic)"
COLOURS = {"red": (215, 35, 35), "green": (45, 160, 65), "blue": (35, 75, 205), "yellow": (240, 210, 35),
           "orange": (245, 140, 25), "purple": (130, 50, 170), "black": (20, 20, 20), "brown": (120, 70, 30),
           "pink": (240, 130, 180), "grey": (128, 128, 128)}
SHAPE_WORDS = {"circle": "circle", "circles": "circle", "square": "square", "squares": "square",
               "triangle": "triangle", "triangles": "triangle"}


def image(ws):
    v = ws.inputs.get("image")
    if v is None:
        raise Fail("no image")
    return v


NAMES = ["tench", "English springer", "cassette player", "chain saw", "church", "French horn",
         "garbage truck", "gas pump", "golf ball", "parachute"]


@lru_cache(1)
def _km():
    import numpy as np
    from pathlib import Path
    with np.load(Path(__file__).resolve().parent.parent / "photo_km.npz") as d:
        return {k: d[k] for k in d.files}


def km_features(raw):
    """Single-layer k-means features (nonneural-visual/understand/kmeans_features.py, encode())."""
    import numpy as np
    from photo_features import load
    m = _km()
    x = load(io.BytesIO(raw), 96)
    P, n = 6, (96 - 6) // 2 + 1
    idx = np.arange(n) * 2
    p = np.stack([x[i:i + P, j:j + P].ravel() for i in idx for j in idx]).astype(np.float32)
    p = p - p.mean(1, keepdims=True)
    p = p / np.sqrt(p.var(1, keepdims=True) + 0.01)
    z = (p - m["mean"]) @ m["W"]
    C = m["C"]
    d = np.sqrt(np.maximum((z ** 2).sum(1, keepdims=True) - 2 * z @ C.T + (C ** 2).sum(1), 0))
    f = np.maximum(d.mean(1, keepdims=True) - d, 0).reshape(n, n, -1)
    h = n // 2
    pools = [f.sum((0, 1))] + [f[a, b].sum((0, 1)) for a in (slice(0, h), slice(h, n)) for b in (slice(0, h), slice(h, n))]
    return np.sqrt(np.concatenate(pools))


# calibrated on the ImageNet classifier's own dev split (25,000 images, ws/calib_imagenet.py): a top-1 softmax
# probability >= 0.5 is right 92.2% of the time (9.9% of images); >= 0.7 96.6% (4.5%); >= 0.3 81.8% (20.4%)
IMAGENET_STATE = 0.5
IMAGENETTE_IN_IMAGENET = {"tench": 0, "English springer": 217, "cassette player": 482, "chain saw": 491, "church": 497,
                          "French horn": 566, "garbage truck": 569, "gas pump": 571, "golf ball": 574, "parachute": 701}


@lru_cache(64)
def _classify(raw):
    """The photo's label. With the ImageNet classifier on (WS_ON=imagenet, nonneural-visual imagenet-freeze-1):
    the Imagenette label is stated when it is among ImageNet's top 5 (242 of 300 calibration photos, 99.2% right;
    requiring Imagenette's own confidence too gave 226, all right, but lost 16 right labels); an ImageNet label outside the ten classes is stated
    when its probability is at least IMAGENET_STATE (right 92% of the time on ImageNet dev); otherwise the label
    is refused (Fail), not stated with a caveat."""
    from ws.settings import on
    lab, conf = _classify_nette(raw)
    if not on("imagenet"):
        return lab, conf
    import base64
    from ws import workers
    r = workers.get("imagenet").call("classify", timeout=120, b64=base64.b64encode(raw).decode())
    top = r.get("top")
    if not top:
        return lab, conf
    idx = [t[0] for t in top]
    mine = IMAGENETTE_IN_IMAGENET[lab]
    if mine in idx:                                  # in ImageNet's top 5: 242 of 300 calibration photos, 99.2% right
        return lab, True
    inv = {v: k for k, v in IMAGENETTE_IN_IMAGENET.items()}
    if idx[0] in inv:                                # ImageNet's top 1 is another of the ten: right 34 of 34 times
        return inv[idx[0]], True
    if idx[0] not in IMAGENETTE_IN_IMAGENET.values() and top[0][2] >= IMAGENET_STATE:
        return top[0][1].split(",")[0].strip(), True
    raise Fail("the photo's label is too uncertain to state")


@lru_cache(64)
def _classify_nette(raw):
    """Imagenette class: k-means classifier (79.9% val) if built, else the hand-feature one (70%)."""
    try:
        m = _km()
    except (FileNotFoundError, ImportError):
        import senses
        return senses.photo(raw)
    s = ((km_features(raw) - m["mu"]) / m["sd"]) @ m["w"]
    a, b = s.argsort()[-2:][::-1]
    return NAMES[a], bool(s[a] - s[b] >= m["cutoff"])


@lru_cache(64)
def synthetic(raw):
    """A drawn shape picture (mostly white background), not a photo: 0.81-0.95 white on the shape pictures,
    at most 0.51 on Imagenette photos."""
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    return float((a.min(-1) > 225).mean()) >= 0.75


@lru_cache(64)
def _objects(raw):
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    a = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(int)
    mx, mn = a.max(-1), a.min(-1)
    mask = ((mx - mn) > 70) | (mx < 90)
    mask = ndimage.binary_opening(mask, iterations=1)
    lab, n = ndimage.label(mask)
    objs = []
    names = list(COLOURS)
    pal = np.array([COLOURS[c] for c in names])
    for i in range(1, n + 1):
        m = lab == i
        area = int(m.sum())
        if area < 40:
            continue
        core = ndimage.binary_erosion(m, iterations=2)
        px = a[core] if core.sum() > 10 else a[m]
        mean = px.mean(0)
        colour = names[int(((pal - mean) ** 2).sum(1).argmin())]
        ys, xs = np.nonzero(m)
        h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        fill = area / (h * w)
        shape = "square" if fill > 0.83 else ("circle" if fill > 0.66 else "triangle")   # set on fresh images (seed 777)
        objs.append({"colour": colour, "shape": shape, "area": area, "bbox": (int(xs.min()), int(ys.min()), int(w), int(h))})
    return tuple(tuple(sorted(o.items())) for o in objs)


def objects(ws):
    return [dict(o) for o in _objects(image(ws).raw)]


def filt(objs, phrase):
    low = phrase.lower()
    cs = [c for c in COLOURS if re.search(r"\b" + c + r"\b", low)]
    ss = [SHAPE_WORDS[w] for w in re.findall(r"\b(?:circles?|squares?|triangles?)\b", low)]
    if cs:
        objs = [o for o in objs if o["colour"] in cs]
    if ss:
        objs = [o for o in objs if o["shape"] in ss]
    return objs


CLASSIFY_WORDS = set("what whats s is are this that the a an of in on shown show shows showing depicted picture image photo photograph "
                     "pic label class name object thing kind type category it its called classify identify tell me which ten classes "
                     "one here see you can do does look at there contains contain these those".split())


@op("vision.classify", ins=("image",), out="word",
    cues="class label name object thing photo picture image pic shows shown show classify depicted what")
def classify(ws, phrase):
    low = phrase.lower()
    if re.search(r"\b(?:how many|count|colou?rs?|shapes?|squares?|circles?|triangles?|objects|things|biggest|largest|letters?|vowels?|cells?|grid|"
                 r"apply|run|use|write|function|program|code|multiply|add|subtract|reverse|spell|times)\b", low):
        return None
    if not re.search(IMG + r"|\b(?:label|class|classify|object|thing)\b", low):
        return None
    if set(re.findall(r"[a-z]+", low)) - CLASSIFY_WORDS:
        return None                     # the phrase says more than "what is in the image"
    ws.stats["photo_label"] = ws.stats.get("photo_label", 0) + 1
    try:
        label, confident = _classify(image(ws).raw)
    except Fail:
        if re.search(IMG, phrase, re.I) and not synthetic(image(ws).raw):
            ws.photo_refused = True                  # the phrase names the photo: nothing may read it another way
        raise
    ws.trace.append(("vision", "classify", f"{label} ({'confident' if confident else 'uncertain'})"))
    return label


@op("vision.count", ins=("image",), out="number",
    cues="many count number shapes objects things items circles squares triangles picture image photo red green blue yellow orange purple black")
def count(ws, phrase):
    low = phrase.lower()
    if not re.search(r"\b(?:how many|count|number of)\b", low) or re.search(r"\b(?:letters?|vowels?|cells?)\b", low):
        return None
    if not re.match(r"(?:(?:what is|what's|tell me|give me|find|work out) )?(?:the )?(?:total )?(?:how many|count|number of)\b", low):
        return None                     # "the gcd of 18 and the number of shapes": the count is only part of the phrase
    if re.search(r"\bdifferent colou?rs\b|\bcolou?rs\b", low):
        return len({o["colour"] for o in objects(ws)})
    if not re.search(r"\b(?:shapes?|objects?|things?|items?|circles?|squares?|triangles?)\b", low):
        return None
    return len(filt(objects(ws), low))


@op("vision.biggest_colour", ins=("image",), out="word",
    cues="colour color biggest largest big shape object thing picture image")
def biggest_colour(ws, phrase):
    low = phrase.lower()
    if not re.search(r"colou?r", low) or not re.search(r"\b(?:biggest|largest|big|large)\b", low):
        return None
    objs = filt(objects(ws), re.sub(r"colou?r", "", low)) or objects(ws)
    if not objs:
        raise Fail("no objects")
    return max(objs, key=lambda o: o["area"])["colour"]


@op("vision.main_colour", ins=("image",), out="word",
    cues="colour color most common appears main dominant picture image")
def main_colour(ws, phrase):
    low = phrase.lower()
    if not re.search(r"colou?r", low) or not re.search(r"\b(?:most|main|dominant|common)\b", low):
        return None
    from collections import Counter
    c = Counter(o["colour"] for o in objects(ws))
    if not c:
        raise Fail("no objects")
    (a, n), *rest = c.most_common()
    if rest and rest[0][1] == n:
        raise Fail("tie")
    return a
