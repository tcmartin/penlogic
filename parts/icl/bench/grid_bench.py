"""ARC-style cell-rule tasks from our own generator (never reads /srv/ai/sealed), whole families held out.

Each task: 3 demonstration pairs and 1 test pair; the answer must be the exact output grid.
Baselines: copy the input (identity). Library: icl.grids.fit_cellwise with leave-one-pair-out confidence.

  python -m bench.grid_bench [n_per_family]
"""
import os, sys, json, random, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import grids as GR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rand_grid(rng, H, W, n_obj=4, colors=None, density=None):
    G = np.zeros((H, W), int)
    colors = colors or rng.sample(range(1, 10), 3)
    if density is not None:
        m = np.random.default_rng(rng.randint(0, 10 ** 9)).random((H, W)) < density
        G[m] = np.random.default_rng(rng.randint(0, 10 ** 9)).choice(colors, m.sum())
        return G
    for _ in range(n_obj):
        h, w = rng.randint(1, 3), rng.randint(1, 3)
        i, j = rng.randint(0, H - h), rng.randint(0, W - w)
        G[i:i + h, j:j + w] = rng.choice(colors)
    return G


def make(fam, rng):
    H, W = rng.randint(6, 11), rng.randint(6, 11)
    X = rng.randint(1, 9)
    if fam == "color_map":
        a, b = rng.sample(range(1, 10), 2)
        cols = [a, rng.choice([c for c in range(1, 10) if c not in (a, b)])]
        f = lambda G: np.where(G == a, b, G)
        gen = lambda: rand_grid(rng, H, W, 5, cols)
    elif fam == "border":
        f = lambda G: np.where(GR.features(G)[0]["border"] == 1, X, G)
        gen = lambda: rand_grid(rng, H, W, 3)
    elif fam == "checker_bg":
        f = lambda G: np.where((G == 0) & ((np.indices(G.shape).sum(0) % 2) == 0), X, G)
        gen = lambda: rand_grid(rng, H, W, 3)
    elif fam == "ray_right":
        def f(G):
            F, bg = GR.features(G)
            return np.where((G == 0) & (F["ray_l"] > 0), F["ray_l"], G)
        gen = lambda: rand_grid(rng, H, W, density=0.06)
    elif fam == "grow_same":
        def f(G):
            F, _ = GR.features(G)
            return np.where((G == 0) & (F["n_fg8"] >= 2), X, G)
        gen = lambda: rand_grid(rng, H, W, density=0.15)
    # ---- held-out families
    elif fam == "enclosed_fill":
        def gen():
            G = np.zeros((H, W), int)
            c = rng.randint(1, 9)
            for _ in range(rng.randint(1, 2)):
                h, w = rng.randint(3, 5), rng.randint(3, 5)
                i, j = rng.randint(0, H - h), rng.randint(0, W - w)
                G[i, j:j + w] = c; G[i + h - 1, j:j + w] = c; G[i:i + h, j] = c; G[i:i + h, j + w - 1] = c
            return G
        f = lambda G: np.where(GR.features(G)[0]["enclosed"] == 1, X, G)
    elif fam == "mirror_lr":
        f = lambda G: G[:, ::-1]
        gen = lambda: rand_grid(rng, H, W, 4)
    elif fam == "remove_isolated":
        def f(G):
            F, _ = GR.features(G)
            return np.where((G != 0) & (F["n_fg8"] == 0), 0, G)
        gen = lambda: rand_grid(rng, H, W, density=0.12)
    elif fam == "ray_down":
        def f(G):
            F, _ = GR.features(G)
            return np.where((G == 0) & (F["ray_u"] > 0), F["ray_u"], G)
        gen = lambda: rand_grid(rng, H, W, density=0.06)
    elif fam == "size_recolor":
        Y = rng.choice([c for c in range(1, 10) if c != X])
        def f(G):
            F, _ = GR.features(G)
            return np.where(G != 0, np.where(F["obj_size"] == 1, X, Y), G)
        gen = lambda: rand_grid(rng, H, W, density=0.12, colors=[rng.randint(1, 9)])
    elif fam == "cross_lines":
        def f(G):
            F, _ = GR.features(G)
            return np.where((G == 0) & ((F["row_color"] > 0) | (F["col_color"] > 0)), np.maximum(F["row_color"], F["col_color"]), G)
        def gen():
            G = np.zeros((H, W), int)
            c = rng.randint(1, 9)
            for _ in range(rng.randint(1, 2)):
                G[rng.randrange(H), rng.randrange(W)] = c
            return G
    elif fam == "outline":
        # background cells next to an object get colour X
        def f(G):
            F, _ = GR.features(G)
            return np.where((G == 0) & (F["n_fg8"] >= 1), X, G)
        gen = lambda: rand_grid(rng, H, W, 2)
    # ---- "blind" families, written after icl/grids.py's feature set was frozen (not built from its features)
    elif fam == "diag_ray":
        def f(G):
            O = G.copy()
            for i in range(G.shape[0]):
                for j in range(G.shape[1]):
                    if G[i, j]:
                        a, b = i + 1, j + 1
                        while a < G.shape[0] and b < G.shape[1] and G[a, b] == 0:
                            O[a, b] = G[i, j]; a += 1; b += 1
            return O
        gen = lambda: rand_grid(rng, H, W, density=0.04)
    elif fam == "largest_object":
        def f(G):
            lab, sizes = GR._components(G, 0)
            fg = [(sizes[k], k) for k in range(len(sizes)) if G[lab == k][0] != 0]
            if not fg:
                return G
            big = max(fg)[1]
            return np.where(lab == big, X, G)
        gen = lambda: rand_grid(rng, H, W, 4, colors=[rng.randint(1, 9)])
    elif fam == "fill_between":
        def f(G):
            O = G.copy()
            for i in range(G.shape[0]):
                js = [j for j in range(G.shape[1]) if G[i, j]]
                for a, b in zip(js, js[1:]):
                    if G[i, a] == G[i, b]:
                        O[i, a + 1:b] = np.where(O[i, a + 1:b] == 0, X, O[i, a + 1:b])
            return O
        gen = lambda: rand_grid(rng, H, W, density=0.08, colors=[rng.randint(1, 9)])
    elif fam == "shift_right":
        f = lambda G: np.c_[np.zeros((G.shape[0], 1), int), G[:, :-1]]
        gen = lambda: rand_grid(rng, H, W, 4)
    elif fam == "corner_mark":
        # background cells whose up and left neighbours are both coloured
        def f(G):
            P = np.pad(G, 1)
            up, left = P[:-2, 1:-1], P[1:-1, :-2]
            return np.where((G == 0) & (up > 0) & (left > 0), X, G)
        gen = lambda: rand_grid(rng, H, W, density=0.3)
    elif fam == "two_color_swap":
        a, b = rng.sample(range(1, 10), 2)
        f = lambda G: np.where(G == a, b, np.where(G == b, a, G))
        gen = lambda: rand_grid(rng, H, W, 5, [a, b, rng.choice([c for c in range(1, 10) if c not in (a, b)])])
    # ---- "blind 2" families, written after the round-2 feature set (diagonals, between, object rank) was frozen
    elif fam == "color_ray_down":
        c1, c2 = rng.sample(range(1, 10), 2)
        def f(G):
            O = G.copy()
            for j in range(G.shape[1]):
                col = None
                for i in range(G.shape[0]):
                    if G[i, j] == c1:
                        col = c1
                    elif G[i, j] != 0:
                        col = None
                    elif col is not None:
                        O[i, j] = col
            return O
        gen = lambda: rand_grid(rng, H, W, density=0.06, colors=[c1, c2])
    elif fam == "interior_fill":
        def gen():
            G = np.zeros((H, W), int)
            for _ in range(2):
                h, w = rng.randint(3, 5), rng.randint(3, 5)
                i, j = rng.randint(0, H - h), rng.randint(0, W - w)
                G[i:i + h, j:j + w] = rng.randint(1, 9)
            return G
        def f(G):
            P = np.pad(G, 1)
            inner = (G != 0) & (P[:-2, 1:-1] == G) & (P[2:, 1:-1] == G) & (P[1:-1, :-2] == G) & (P[1:-1, 2:] == G)
            return np.where(inner, X, G)
    elif fam == "row_count_fill":
        def f(G):
            O = G.copy()
            for i in range(G.shape[0]):
                if (G[i] != 0).sum() >= 2:
                    O[i] = np.where(G[i] == 0, X, G[i])
            return O
        gen = lambda: rand_grid(rng, H, W, density=0.1, colors=[rng.randint(1, 9)])
    elif fam == "voronoi_fill":
        def f(G):
            pts = np.argwhere(G != 0)
            if len(pts) == 0:
                return G
            I, J = np.indices(G.shape)
            d = np.abs(I[..., None] - pts[:, 0]) + np.abs(J[..., None] - pts[:, 1])
            return G[pts[d.argmin(-1), 0], pts[d.argmin(-1), 1]]
        gen = lambda: rand_grid(rng, H, W, density=0.03)
    elif fam == "rotate90":
        N = rng.randint(5, 9)
        f = lambda G: np.rot90(G, -1)
        gen = lambda: rand_grid(rng, N, N, 4)
    elif fam == "thicken_right":
        f = lambda G: np.where((G == 0) & (np.c_[np.zeros((G.shape[0], 1), int), G[:, :-1]] != 0), np.c_[np.zeros((G.shape[0], 1), int), G[:, :-1]], G)
        gen = lambda: rand_grid(rng, H, W, density=0.1)
    else:
        raise KeyError(fam)
    pairs = []
    for _ in range(4):
        for _ in range(50):
            g = gen()
            o = f(g)
            if not np.array_equal(g, o):
                break
        pairs.append((g, o))
    return pairs[:3], pairs[3]


TUNE = ["color_map", "border", "checker_bg", "ray_right", "grow_same"]
HELD = ["enclosed_fill", "mirror_lr", "remove_isolated", "ray_down", "size_recolor", "cross_lines", "outline"]
BLIND = ["diag_ray", "largest_object", "fill_between", "shift_right", "corner_mark", "two_color_swap"]
BLIND2 = ["color_ray_down", "interior_fill", "row_count_fill", "voronoi_fill", "rotate90", "thicken_right"]


def run(n=40, seed=0):
    rng = random.Random(seed)
    rows = []
    t0 = time.time()
    for split, fams in (("tune", TUNE), ("held", HELD), ("blind", BLIND), ("blind2", BLIND2)):
        for fam in fams:
            for _ in range(n):
                train, (ti, to) = make(fam, rng)
                f, info = GR.fit_cellwise(train)
                p = f(ti) if f is not None else None
                ok = None if p is None else bool(np.array_equal(p, to))
                h, t = info["loo"]
                rows.append({"split": split, "family": fam, "ok": ok, "conf": (h + 1) / (t + 2) if f is not None else 0.0,
                             "identity_ok": bool(np.array_equal(ti, to)), "loo": [h, t]})
            print(split, fam, f"{time.time() - t0:.0f}s", flush=True)
    out = os.path.join(ROOT, "results", os.environ.get("GRID_OUT", "grid_rows.jsonl"))
    with open(out, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    import bench.analyze as A
    tune = [(r["ok"], r["conf"]) for r in rows if r["split"] == "tune"]
    t = A.pick_threshold(tune)
    for sp in ("tune", "held", "blind", "blind2"):
        print(sp, "threshold", round(t, 2), A.fmt(A.stats([(r["ok"], r["conf"]) for r in rows if r["split"] == sp], t)),
              "| no threshold", A.fmt(A.stats([(r["ok"], 1.0) for r in rows if r["split"] == sp], 0.0)))
    from collections import defaultdict
    fam = defaultdict(list)
    for r in rows:
        fam[(r["split"], r["family"])].append(r)
    for k, rr in sorted(fam.items()):
        print(f"  {k[0]:4s} {k[1]:16s}", A.fmt(A.stats([(r["ok"], r["conf"]) for r in rr], t)))


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
