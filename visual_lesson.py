"""One-turn visual lessons. Only images explicitly attached to the current request are used."""

import base64, binascii, io, re, threading

LOCK = threading.Lock()


def thumbnail(part):
    from PIL import Image, ImageOps

    url = part["image_url"]
    if isinstance(url, dict):
        url = url["url"]
    if not isinstance(url, str) or len(url) > 1800000:
        raise ValueError
    mime, _, payload = url.partition(",")
    if mime not in ("data:image/png;base64", "data:image/jpeg;base64"):
        raise ValueError
    raw = base64.b64decode(payload, validate=True)
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG"]) as im:
            if im.width * im.height > 4000000 or max(im.size) > 20 * min(im.size):
                raise ValueError
            return (
                ImageOps.exif_transpose(im)
                .convert("RGB")
                .resize((112, 112), Image.Resampling.BILINEAR)
            )
    except Image.DecompressionBombError as e:
        raise ValueError from e


def classify(images, labels, mode):
    import numpy as np
    from jepa_patch import patches, normalize, predict, dct

    if mode == "classify":
        x = patches(images)
        x = normalize(np.hstack([x, normalize(x @ dct().T)]))
    else:
        rgb = (
            np.stack([np.asarray(im, dtype="f") for im in images]).transpose(0, 3, 1, 2)
            / 255
        )
        x = None
        if mode in ("hybrid", "jepa"):
            from jepa_sensor import encode

            with LOCK:
                x = encode(rgb)
            if mode == "jepa":
                x = normalize(x - x[:-1].mean(0))
    names = sorted(set(labels))
    y = np.array([[a == b for b in names] for a in labels], dtype=float)
    if mode in ("hybrid", "spatial"):
        from hybrid_vision import classify_views, views

        winner, outputs = classify_views(views(rgb, x), y)
        scores = outputs[winner][0]
    else:
        scores = predict(x @ x.T, len(labels), y)[0]
    order = np.argsort(-scores)
    if not np.isfinite(scores).all() or scores[order[0]] - scores[order[1]] < 1.0e-5:
        return "I can't distinguish these examples."
    answer = "My best guess is " + names[order[0]] + "."
    if mode in ("hybrid", "spatial"):
        method = {
            "moments": "the distribution of colors",
            "RGB": "a 14 by 14 color grid",
            "coarse": "a 4 by 4 color grid",
            "JEPA": "the JEPA encoder",
        }[winner]
        answer += " I used " + method + "."
    return answer


def handle(parts):
    if not isinstance(parts, list):
        return
    note = " ".join(
        p["text"].strip()
        for p in parts
        if isinstance(p, dict)
        and p.get("type") == "text"
        and isinstance(p.get("text"), str)
    )
    m = re.fullmatch(r"(?i)(classify|spatial|hybrid|jepa) images:\s*(.*)", note)
    if not m:
        return
    mode = m[1].lower()
    labels = [v.strip() for v in m[2].split(",")]
    photos = [p for p in parts if isinstance(p, dict) and p.get("type") == "image_url"]
    if not (
        2 <= len(labels) <= 32
        and len(set(labels)) >= 2
        and len(photos) == len(labels) + 1
        and all(re.fullmatch(r"[\w -]{1,50}", t) for t in labels)
    ):
        return "Give 2 to 32 comma-separated labels with at least two classes. Attach one image per label and the unlabeled image last."
    if mode in ("hybrid", "spatial") and any(labels.count(t) < 2 for t in labels):
        return "Feature selection needs at least two images per label."
    try:
        images = [thumbnail(p) for p in photos]
    except ImportError:
        return "Image lessons require Pillow and NumPy."
    except (KeyError, ValueError, TypeError, OSError, binascii.Error):
        return "Use small inline PNG or JPEG images."
    try:
        return classify(images, labels, mode)
    except ImportError:
        return (
            "JEPA mode requires CPU PyTorch, NumPy and Pillow."
            if mode in ("jepa", "hybrid")
            else "Image lessons require Pillow and NumPy."
        )
    except (KeyError, ValueError, RuntimeError, OSError):
        return "The local visual model could not process these images."
