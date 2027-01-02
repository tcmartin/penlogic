"""Measure a component pin against the current one, one at a time (round ten).

    python3 ws/pin_trial.py BASETAG NAME VAR=VALUE [VAR=VALUE ...]

Reruns, with the environment overrides given (e.g. WS_ICL_DIR=ws/ext/icl5), only the development and pool cases in
which the component ran in BASETAG's results (the system is deterministic, so the others cannot change), with the
arbiter on, and prints right/wrong/refused and the weighted utility (+1/-2/0) before and after, for development and
for the calibration pool separately. Writes ws/results/ablate/BASETAG-pin-NAME.jsonl. Prints no case text.
"""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).parent
TRIGGER = {"icl": ("icl_calls", "code_icl"), "code": ("code_search", "code_icl", "setup", "icl_calls"),
           "arc": ("arc", "gridread", "grid_setup"), "structure": ("structure", "paraphrase_try"),
           "maths": ("math_strict", "math_guess", "math_expr"), "framereader": ("paraphrase_try", "settle")}
POOL = {"heldout6", "wsblind7", "wsblind8", "wsblind9"}


def main():
    base, name = sys.argv[1], sys.argv[2]
    for kv in sys.argv[3:]:
        k, v = kv.split("=", 1)
        os.environ[k] = str((HERE.parent / v).resolve()) if v.startswith("ws/") else v
    sys.path.insert(0, str(HERE.parent))
    from ws import cases
    from ws.eval import grade, run_case
    from ws.core import Router
    router = Router.load()
    out, tot = [], {"dev": {"before": [0, 0, 0], "after": [0, 0, 0]}, "pool": {"before": [0, 0, 0], "after": [0, 0, 0]}}
    idx = {"pass": 0, "wrong": 1, "refuse": 2}
    for f in sorted((HERE / "results" / "ablate").glob(f"{base}-*.jsonl")):
        split = f.stem[len(base) + 1:]
        if "minus" in split or "pin-" in split or split == "regress":
            continue
        cs = {c.id: c for c in cases.split(split)}
        part = "pool" if split in POOL else "dev"
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if not any(r.get("stats", {}).get(k, 0) for k in TRIGGER[name.split("-")[0].rstrip("0123456789")]):
                continue
            c = cs[r["id"]]
            text, w, dt = run_case(c, router)
            g = grade(c, text)
            tot[part]["before"][idx[r["grade"]]] += 1
            tot[part]["after"][idx[g]] += 1
            out.append({"split": split, "id": r["id"], "before": r["grade"], "after": g})
    (HERE / "results" / "ablate" / f"{base}-pin-{name}.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
    u = lambda t: t[0] - 2 * t[1]
    res = {"pin": name, "cases": len(out)}
    for part in ("dev", "pool"):
        b, a = tot[part]["before"], tot[part]["after"]
        res[part] = {"before": b, "after": a, "utility_change": u(a) - u(b)}
    print(json.dumps(res))


if __name__ == "__main__":
    main()
