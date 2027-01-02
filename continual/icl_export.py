"""Consolidating the icl agent's exported ridge fits into permanent weights (for its round 7).

icl-freeze-6 (API v1.6) provides it: icl.api.fit_representation(examples) -> (RepMap, info); RepMap.export() ->
{"feature_ids", "weights", "xtx", "xty", "lambda", "ops"} (grid tasks with learned features only). Both that
form and the one below are read. Caveat from the icl agent: these linear fits rarely succeed alone (~3% of
held-out grid tasks), so pooled clusters go live only through the replay gate.
Expected export, one JSON line per fitted request (the format proposed in INTEGRATION.md; adjust here if the
icl agent's differs):
    {"route": "grid"|"list"|"int"|"list_int", "feature_ids": [...], "lam": 1.0,
     "XtX": [[...]], "XtY": [[...]], "n": rows, "loo": [hits, trials], "domain": "...", "id": "..."}

Fits are grouped by (route, feature_ids). Within a group, requests whose maps agree are pooled by adding XtX and
XtY (exact: the pooled map is the ridge fit on all their rows together). Agreement test without raw rows: the
pooled map must stay close to each member's own map, relative to the member map's norm (AGREE_TOL). A pooled
group with >= 2 members is a permanent weight matrix; `as_clusters()` returns it in continual.repweights' cluster
format (with `episodes` empty: leave-one-episode-out needs raw rows, so these clusters are gated only by the replay
gate at wake).
"""
import json

import numpy as np

AGREE_TOL = 0.15


def load(path):
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def pool(fits):
    groups = {}
    for r in fits:
        # icl-freeze-6's RepMap.export() uses xtx / xty / lambda (and grid only, route implied)
        route = r.get("route", "grid")
        key = (route, tuple(r["feature_ids"]))
        A = np.asarray(r.get("XtX", r.get("xtx")), float)
        B = np.asarray(r.get("XtY", r.get("xty")), float)
        if B.ndim == 1:
            B = B[:, None]
        lam = float(r.get("lam", r.get("lambda", 1.0)))
        W = np.linalg.solve(A + lam * np.eye(len(A)), B)
        placed = False
        for g in groups.setdefault(key, []):
            A2, B2 = g["A"] + A, g["B"] + B
            W2 = np.linalg.solve(A2 + lam * np.eye(len(A2)), B2)
            if all(np.linalg.norm(W2 - Wm) <= AGREE_TOL * max(1e-9, np.linalg.norm(Wm)) for Wm in g["Ws"] + [W]):
                g["A"], g["B"] = A2, B2
                g["Ws"].append(W)
                g["ids"].append(r.get("id"))
                placed = True
                break
        if not placed:
            groups[key].append({"route": route, "feature_ids": list(key[1]), "lam": lam, "A": A, "B": B,
                                "Ws": [W], "ids": [r.get("id")]})
    return [g for gs in groups.values() for g in gs]


def as_clusters(groups, min_members=2):
    return [{"route": g["route"], "A": g["A"], "B": g["B"], "episodes": [], "n": len(g["ids"]),
             "feature_ids": g["feature_ids"]} for g in groups if len(g["ids"]) >= min_members]
