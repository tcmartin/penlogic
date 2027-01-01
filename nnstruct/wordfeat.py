"""Word features read from model weights: nearest neighbours from penlogic's weight tables.

cluster(w) -> (nearest neighbour, basin) or None. The basin follows nearest-neighbour
pointers until they loop and names the loop by its smallest word, so words whose
neighbour chains meet share a basin (a coarse cluster)."""
import json
import os

NB = "/home/trevor/Projects/Research/penlogic/weights/neighbors.json"
_C = [None]
_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "clusters.json")


def _build():
    d = json.load(open(NB))
    top = {w: (v[0][0] if v else w) for w, v in d.items()}
    basin = {}
    for w in top:
        seen, x = [], w
        while x in top and x not in seen and x not in basin:
            seen.append(x)
            x = top[x]
        if x in basin:
            b = basin[x]
        elif x in seen:
            b = min(seen[seen.index(x):])
        else:
            b = x
        for y in seen:
            basin[y] = b
    return {w: [top[w], basin[w]] for w in top}


def table():
    if _C[0] is None:
        if os.path.exists(_CACHE):
            _C[0] = json.load(open(_CACHE))
        else:
            _C[0] = _build()
            os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
            json.dump(_C[0], open(_CACHE, "w"))
    return _C[0]


def cluster(w):
    return table().get(w)


def neighbours(w, k=10):
    d = json.load(open(NB))
    return d.get(w, [])[:k]
