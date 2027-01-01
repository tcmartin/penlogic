"""Measure one piece with and without it, on the cases where it fired.

    python3 ws/ablate.py FULLTAG PIECE   (reads ws/results/ablate/FULLTAG-*.jsonl, reruns with WS_OFF=PIECE)

The system is deterministic, so a case in which a piece never fired (its counter in the case's stats is
zero) gets the same answer without it; only the cases where it fired are rerun. Prints pass/wrong/refused
with and without the piece on those cases, per split, and writes ws/results/ablate/FULLTAG-minus-PIECE.jsonl.
"""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).parent
TRIGGER = {"board": ("board_hits",), "soft": ("soft",), "chart": ("chart_read", "chart_clause", "chart_span"),
           "settle": ("settle",), "icl": ("icl_calls",), "vote": ("icl_calls",), "ground": ("ground",), "iclfirst": ("icl_calls",), "consume": ("consume_reject",), "spot": ("spot",), "gridread": ("gridread",), "facts": ("facts",), "qa": ("qa",), "structure": ("structure", "paraphrase_try"), "knowledge": ("knowledge",),
           "learned_templates": ("chart_read", "chart_clause")}


def main():
    full, piece = sys.argv[1], sys.argv[2]
    if piece == "iclfirst":            # opt-in piece: the rerun switches it ON ("without" column = with it)
        os.environ["WS_ON"] = piece
    else:
        os.environ["WS_OFF"] = ",".join(sorted(set(os.environ.get("WS_OFF", "").split(",")) - {""} | {piece}))
    sys.path.insert(0, str(HERE.parent))
    from ws import cases
    from ws.eval import grade, run_case
    from ws.core import Router
    router = Router.load()
    out, tot = [], {"with": [0, 0, 0], "without": [0, 0, 0]}
    idx = {"pass": 0, "wrong": 1, "refuse": 2}
    for f in sorted((HERE / "results" / "ablate").glob(f"{full}-*.jsonl")):
        split = f.stem[len(full) + 1:]
        if "minus" in split:
            continue
        cs = {c.id: c for c in cases.split(split)}
        for l in f.read_text().splitlines():
            r = json.loads(l)
            c = cs[r["id"]]
            if piece == "imagenet":
                if c.image is None:                  # the photo classifier can only matter where there is a photo
                    continue
            elif not any(r.get("stats", {}).get(k, 0) for k in TRIGGER[piece]):
                continue
            text, w, dt = run_case(c, router)
            g = grade(c, text)
            if split != "regress":
                tot["with"][idx[r["grade"]]] += 1
                tot["without"][idx[g]] += 1
            out.append({"split": split, "id": r["id"], "with": r["grade"], "without": g, "answer_without": text[:200]})
            print(split, r["id"], r["grade"], "->", g, flush=True)
    (HERE / "results" / "ablate" / f"{full}-minus-{piece}.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
    print(json.dumps({"piece": piece, "fired_in": len(out), **tot}))


if __name__ == "__main__":
    main()
