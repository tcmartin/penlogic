"""Round 6: thresholds calibrated by family, with leave-one-family-out cross-validation over the earlier blind
rounds (2-5, all dev now). Utility: right = +1, wrong = -2, refusal = 0.

One threshold per route / fitter kind ("group"): the program search by kind of its best candidate (a known op,
a composition, or the fitter it ends in), the word solver by kind, the sequence route, and the representation
fit alone; plus the representation fit's veto level and agreement bonus.

Provenance: a fitter or operation pool developed against a family is not scored on that family while tuning
(PROV below); those tasks are dropped from the tuning data of every fold.

  python -m bench.calibrate results/dev6_rows.jsonl
"""
import json, os, sys, math, itertools, collections

PROV = {  # (round, family) -> program-part prefixes built after looking at that family's failures
    (2, "count_objects_to_grid"): ["fit:count_render"], (2, "symmetry_completion"): ["grid:repair_"], (2, "mod_k"): ["fit:modk"],
    (2, "collatz_step"): ["gram:"], (2, "plus_own_reverse"): ["gram:"], (2, "sort_digits_desc"): ["gram:"],
    (2, "count_occurrences"): ["std:collections"], (2, "run_length_encode"): ["std:itertools.groupby"],
    (2, "keep_greater_than_first"): ["std:filter("], (2, "reverse_plus_index"): ["std:enumerate"], (2, "country_capital"): ["rel:capital"],
    (2, "alternating_multiply_add"): ["search7u", "known_affine"], (2, "add_own_digit_sum"): ["search7u"], (2, "primes_affine"): ["known_affine"],
    (3, "swap_adjacent_pairs"): ["mit:"], (3, "trim_then_reverse"): ["mit:", "re:"], (3, "rotate_digits_left"): ["intfmt:"],
    (3, "write_in_binary"): ["intfmt:"], (3, "num_divisors"): ["intfmt:"], (3, "letter_cipher"): ["fit:cipher"],
    (3, "denoise_then_crop"): ["ndi:"], (3, "size_to_color"): ["ndi:"],
    (4, "synonym"): ["fit:wordnet", "wordnet"], (4, "kind_to_category"): ["fit:wordnet", "wordnet"],
    (4, "noun_to_adjective"): ["fit:wordnet", "wordnet"], (4, "part_to_whole"): ["fit:wordnet", "wordnet"],
}
GRID = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]


def fam(r):
    return (r["round"], r["family"].split("/")[-1])


def comp_group(f):
    parts = [p.strip() for p in f["program"].split(" . ")]
    fits = [p for p in parts if p.startswith("fit:")]
    if fits:
        return fits[0]
    return "compose" if len(parts) >= 2 else "recognize"


def decide(rec, P):
    """(outcome, program used) under parameters P; outcome True right, False wrong, None refused."""
    if rec.get("kind") == "sequence":
        return (rec["ok"] if rec.get("conf", 0) >= P["seq"] else None), rec.get("program", "")
    cands = rec.get("cands") or []
    best = max(cands, key=lambda f: f["loo_conf"] - f["cost"]) if cands else None
    rep = rec.get("rep") or {}
    out, prog = None, ""
    if best is not None:
        conf = best["loo_conf"]; g = comp_group(best); prog = best["program"]
        if rep.get("ok") is not None or rep.get("conf", 0) > 0:
            if best.get("agree_rep"):
                conf = min(0.99, max(conf, rep.get("conf", 0)) + P["bonus"])
        answered = conf >= P.get(g, 0.5)
        if answered and not best.get("agree_rep") and rep.get("ok") is not None and rep.get("conf", 0) >= P["veto"]:
            answered = False
        comp = (conf, best["ok"] if answered else None)
    else:
        comp = (0.0, None)
    w = rec.get("word")
    if w and w.get("ok") is not None and (best is None or w["conf"] >= comp[0]):
        return (w["ok"] if w["conf"] >= P.get("word:" + str(w["kind"]), 0.0) else None), str(w.get("method", ""))
    if comp[1] is not None:
        return comp[1], prog
    if rep.get("ok") is not None and rep.get("conf", 0) >= P.get("rep:" + str(rep.get("route")), 1.01):
        return rep["ok"], "rep:" + str(rep.get("route"))
    return None, prog


def provenance_hit(rec, prog):
    pre = PROV.get(fam(rec), [])
    return any(p.strip().startswith(tuple(pre)) for p in prog.split(" . ")) if pre else False


def utility(rows, P, drop_prov=True):
    u = r = w = 0
    for rec in rows:
        o, prog = decide(rec, P)
        if drop_prov and provenance_hit(rec, prog):
            continue
        r += o is True; w += o is False
    return r - 2 * w, r, w


def groups(rows):
    G = {"seq", "veto", "bonus"}
    for rec in rows:
        for f in rec.get("cands") or []:
            G.add(comp_group(f))
        if rec.get("word"):
            G.add("word:" + str(rec["word"]["kind"]))
        if rec.get("rep", {}).get("route"):
            G.add("rep:" + rec["rep"]["route"])
    return sorted(G)


def default_params(G):
    P = {g: 0.5 for g in G}
    P.update(seq=0.6, veto=0.3, bonus=0.15)
    for g in G:
        if g.startswith("word:"):
            P[g] = 0.43 if g == "word:learn" else 0.0
        if g.startswith("rep:"):
            P[g] = 0.6
    return P


def fit(rows, G, passes=2):
    P = default_params(G)
    for _ in range(passes):
        for g in G:
            vals = [0.0, 0.05, 0.15, 0.3] if g == "bonus" else GRID
            P[g] = max(vals, key=lambda v: (utility(rows, {**P, g: v})[0], -abs(v - P[g])))
    return P


def main(path):
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if "timeout" not in r and "error" not in r]
    G = groups(rows)
    fams = sorted({fam(r) for r in rows})
    # leave-one-family-out: parameters fitted without the family, applied to it
    tot = collections.Counter()
    by_skill = collections.defaultdict(collections.Counter)
    base = default_params(G)
    for F in fams:
        train = [r for r in rows if fam(r) != F]; test = [r for r in rows if fam(r) == F]
        P = fit(train, G, passes=1)
        for rec in test:
            for lab, PP in (("lofo", P), ("default", base)):
                o, prog = decide(rec, PP)
                prov = provenance_hit(rec, prog)
                key = lab + ("_prov" if prov else "")
                tot[(key, o)] += 1
                by_skill[(lab, rec["skill"])][o] += 1
    n = len(rows)
    print(f"{n} dev tasks, {len(fams)} families, groups: {G}")
    for lab in ("default", "lofo"):
        rr = tot[(lab, True)] + tot[(lab + "_prov", True)]; ww = tot[(lab, False)] + tot[(lab + "_prov", False)]
        r0 = tot[(lab, True)]; w0 = tot[(lab, False)]; n0 = sum(v for k, v in tot.items() if k[0] == lab)
        print(f"  {lab:8s} all n={n}: right {100 * rr / n:5.1f}% wrong {100 * ww / n:5.1f}% weighted {100 * (rr - 2 * ww) / n:6.1f}"
              f" | excluding provenance tasks n={n0}: weighted {100 * (r0 - 2 * w0) / max(n0, 1):6.1f}")
        for sk in ("grids", "lists", "words", "numbers", "sequences"):
            c = by_skill[(lab, sk)]; m = sum(c.values())
            if m:
                print(f"      {sk:10s} n={m:3d} right {100 * c[True] / m:5.1f} wrong {100 * c[False] / m:5.1f} weighted {100 * (c[True] - 2 * c[False]) / m:6.1f}")
    P = fit(rows, G, passes=2)
    json.dump(P, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "thresholds_r6.json"), "w"), indent=1)
    print("final thresholds (fitted on all dev families):", json.dumps(P))
    return P


if __name__ == "__main__":
    main(sys.argv[1])
