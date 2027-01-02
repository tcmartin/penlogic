"""Does a concept-similarity child order (from model input embeddings) find depth-2 programs sooner?
Counts transform applications before the first verified program, for development tasks that the
search solves at depth 2. Compares: default order, and children sorted by similarity to the parent's concept."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arcsolve import search
from arcsolve.g import G
from arc_eval import DATA, is_holdout

CONCEPT = [("rot", "rotate"), ("flip", "flip"), ("T", "transpose"), ("antiT", "transpose"), ("crop", "crop"),
           ("compress", "compress"), ("rm_bg", "remove"), ("rm_sep", "remove"), ("up", "scale"), ("down", "scale"),
           ("tile", "tile"), ("mirror", "mirror"), ("top", "half"), ("bottom", "half"), ("left", "half"), ("right", "half"),
           ("grav", "gravity"), ("fill_enclosed", "enclosed"), ("fill_", "fill"), ("outline", "outline"), ("bbox", "rectangle"),
           ("sym", "symmetry"), ("keep", "keep"), ("rm_c", "remove"), ("denoise", "noise"), ("ray", "ray"), ("kron", "tile"),
           ("most", "count"), ("least", "count"), ("p_and", "intersection"), ("p_or", "union"), ("p_xor", "difference"),
           ("p_", "overlay"), ("pp_", "panel"), ("border", "border"), ("inner", "inside"), ("colorbar", "count"),
           ("conn", "connect"), ("swap", "color"), ("uniq", "remove"), ("sort", "sort"), ("in_c", "inside"),
           ("sq", "square"), ("bands", "band"), ("shear", "shear"), ("top2", "keep"), ("top1", "keep"), ("rooms", "room"),
           ("sample", "sample"), ("pad", "pad"), ("lpath", "line"), ("empty_rect", "rectangle"), ("hist", "histogram"),
           ("mono_rect", "rectangle"), ("pick_big", "largest"), ("pick_small", "smallest"), ("pick_", "object"),
           ("most1", "count")]


def concept(name):
    best = None
    for pre, w in CONCEPT:
        if name.startswith(pre) and (best is None or len(pre) > len(best[0])):
            best = (pre, w)
    return best[1] if best else None


def main(simfile, runs):
    S = json.load(open(simfile))
    widx = {w: i for i, w in enumerate(S["words"])}
    sim = S["sim"]
    def child_order(last, TF):
        a = concept(last)
        if a not in widx:
            return TF
        return sorted(TF, key=lambda t: -(sim[widx[a]][widx[concept(t[0])]] if concept(t[0]) in widx else -1))
    tasks = set()
    for run in runs:
        for r in json.load(open(run))["rows"]:
            m = r["method"].replace("norm:", "")
            if m.startswith("search:") and m.count(">") == 1 and all(b for a, b in r["res"]) and not is_holdout(r["id"]):
                tasks.add((r["set"].replace("new", ""), r["id"]))
    res = []
    for s, tid in sorted(tasks):
        d = json.load(open(DATA[s] / f"{tid}.json"))
        tin = [G(e["input"]) for e in d["train"]]
        tout = [G(e["output"]) for e in d["train"]]
        qs = [G(e["input"]) for e in d["test"]]
        row = [tid]
        for mode in ("default", "concept"):
            search.CHILD_ORDER = child_order if mode == "concept" else None
            search.STATS.pop("first", None)
            search.search(tin, tout, qs, budget=60, max_depth=2, max_solutions=1)
            row.append(search.STATS.get("first"))
        res.append(row)
        print(*row, flush=True)
    ok = [r for r in res if r[1] and r[2]]
    import statistics
    print("tasks", len(ok), "median nodes default", statistics.median(r[1] for r in ok),
          "concept", statistics.median(r[2] for r in ok),
          "concept faster on", sum(r[2] < r[1] for r in ok), "slower on", sum(r[2] > r[1] for r in ok))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
