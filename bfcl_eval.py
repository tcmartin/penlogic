"""Score tool calls on BFCL v4 single-turn categories with BFCL's AST rules.

Split: non-live questions go to dev or held-out by a hash of their id. Live
categories are a separate generalization test. Predictions are lists of
{"name": ..., "arguments": {...}} dicts; an empty list means "answer in text".
"""

import hashlib, json, re, sys
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent.parent / "bfcl-data"
NONLIVE = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
LIVE = ["live_simple", "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance", "live_relevance"]


def load(cat):
    qs = [json.loads(l) for l in (DATA / f"BFCL_v4_{cat}.json").open()]
    p = DATA / "possible_answer" / f"BFCL_v4_{cat}.json"
    ans = {r["id"]: r["ground_truth"] for r in map(json.loads, p.open())} if p.exists() else {}
    return [(q, ans.get(q["id"])) for q in qs]


def part(qid):
    return "dev" if int(hashlib.sha256(qid.encode()).hexdigest(), 16) % 2 == 0 else "heldout"


def items(split):
    cats = LIVE if split == "live" else NONLIVE
    for cat in cats:
        for q, a in load(cat):
            if split == "live" or part(q["id"]) == split:
                yield cat, q, a


def std(s):
    return re.sub(r"[ ,./\-_*^]", "", s).lower()


def value_ok(v, options, ptype):
    for o in options:
        if o == "":
            continue
        if isinstance(o, str) and isinstance(v, str) and std(o) == std(v):
            return True
        if isinstance(o, bool) or isinstance(v, bool):
            if o is v:
                return True
            continue
        if isinstance(o, (int, float)) and isinstance(v, (int, float)):
            if ptype == "integer" and isinstance(v, float):
                continue
            if float(o) == float(v):
                return True
        if isinstance(o, list) and isinstance(v, list) and len(o) == len(v):
            if all(value_ok(a, [b], None) for a, b in zip(v, o)):
                return True
        if isinstance(o, dict) and isinstance(v, dict):
            if set(v) <= set(o) and all(value_ok(v[k], o[k] if isinstance(o[k], list) else [o[k]], None) for k in v) and all("" in (o[k] if isinstance(o[k], list) else [o[k]]) for k in set(o) - set(v)):
                return True
    return False


def call_ok(call, truth, funcs):
    (name, params), = truth.items()
    if call["name"] != name:
        return False
    spec = next((f for f in funcs if f["name"] == name), None)
    props = spec["parameters"].get("properties", {}) if spec else {}
    required = spec["parameters"].get("required", []) if spec else []
    args = call.get("arguments", {})
    if any(k not in params for k in args):
        return False
    if any(r not in args for r in required):
        return False
    for k, options in params.items():
        if k not in args:
            if "" not in options:
                return False
            continue
        if not value_ok(args[k], options, props.get(k, {}).get("type")):
            return False
    return True


def correct(cat, calls, truth, funcs):
    if cat in ("irrelevance", "live_irrelevance"):
        return not calls
    if cat == "live_relevance":
        return bool(calls)
    if len(calls) != len(truth):
        return False
    left = list(truth)
    for c in calls:
        hit = next((t for t in left if call_ok(c, t, funcs)), None)
        if hit is None:
            return False
        left.remove(hit)
    return True


def run(predict, split, show=0):
    per, wrong = Counter(), []
    for cat, q, a in items(split):
        try:
            calls = predict(q["question"], q["function"])
        except Exception as e:
            calls = [{"name": "__error__", "arguments": {"error": repr(e)[:200]}}]
        ok = correct(cat, calls, a, q["function"])
        per[cat, "n"] += 1
        per[cat, "ok"] += ok
        if not ok:
            wrong.append((cat, q, a, calls))
    cats = sorted({c for c, _ in per}, key=lambda c: (NONLIVE + LIVE).index(c))
    for c in cats:
        print(f"{c:26}{per[c, 'ok']:5}/{per[c, 'n']:<5}{per[c, 'ok'] / per[c, 'n']:.3f}")
    n, ok = sum(per[c, "n"] for c in cats), sum(per[c, "ok"] for c in cats)
    print(f"{'overall':26}{ok:5}/{n:<5}{ok / n:.3f}   category mean {sum(per[c, 'ok'] / per[c, 'n'] for c in cats) / len(cats):.3f}")
    for cat, q, a, calls in wrong[:show]:
        print("\n--", cat, q["id"], q["question"][-1][-1]["content"][:300])
        print("   funcs", [f["name"] for f in q["function"]])
        print("   want", json.dumps(a)[:400])
        print("   got ", json.dumps(calls)[:400])
    return per


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    from tools import predict
    run(predict, sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
