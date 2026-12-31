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


@lru_cache(64)
def _classify(raw):
    import senses
    return senses.photo(raw)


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
        shape = "square" if fill > 0.9 else ("circle" if fill > 0.66 else "triangle")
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


@op("vision.classify", ins=("image",), out="word",
    cues="class label name object thing photo picture image pic shows shown show classify depicted what")
def classify(ws, phrase):
    low = phrase.lower()
    if re.search(r"\b(?:how many|count|colou?rs?|shapes?|squares?|circles?|triangles?|objects|things|biggest|largest|letters?|vowels?|cells?|grid|"
                 r"apply|run|use|write|function|program|code|multiply|add|subtract|reverse|spell|times)\b", low):
        return None
    if not re.search(IMG + r"|\b(?:label|class|classify|object|thing)\b", low):
        return None
    label, confident = _classify(image(ws).raw)
    ws.trace.append(("vision", "classify", f"{label} ({'confident' if confident else 'uncertain'})"))
    return label


@op("vision.count", ins=("image",), out="number",
    cues="many count number shapes objects things items circles squares triangles picture image photo red green blue yellow orange purple black")
def count(ws, phrase):
    low = phrase.lower()
    if not re.search(r"\b(?:how many|count|number of)\b", low) or re.search(r"\b(?:letters?|vowels?|cells?)\b", low):
        return None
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
