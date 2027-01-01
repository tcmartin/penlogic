"""Collect both classifiers' outputs on Imagenette validation photos (30 per class, file indices 300-329 in
sorted order) to calibrate when a photo label is stated, fused, or refused. Writes ws/results/calib_vision.jsonl."""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from ws.cases import photo, CLASSES  # noqa: E402
from ws.mods import vision  # noqa: E402
from ws import workers  # noqa: E402

out = open(HERE / "results" / "calib_vision.jsonl", "w")
for cls in CLASSES:
    for k in range(300, 330):
        path, lab = photo(cls, k)
        raw = open(path, "rb").read()
        l10, conf = vision._classify_nette(raw)
        r = workers.get("imagenet").call("classify", timeout=120, path=path)
        out.write(json.dumps({"path": path, "truth": lab, "nette": l10, "nette_conf": conf,
                              "inet": r.get("top"), "margin": r.get("margin")}) + "\n")
        out.flush()
print("done")
