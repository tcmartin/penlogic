"""Signature -> operation routing table, learned from traces (ws/collect_sigs.py).

Key: the clause's main frame (event, predicate, sorted role set). Value: the operations that read clauses
with that key in questions answered right. Reports how many refused clauses share a key seen in
right answers (the clauses such a table could route) and how consistent each key's operation is.

    python3 ws/sigroute.py   -> ws/sigroute_table.json and a summary
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent


def key(s, level="pred"):
    if not s:
        return None
    if level == "pred":
        return f"{s.get('event')}|{s.get('pred')}|{','.join(s.get('roles', []))}"
    return f"{s.get('event')}|{','.join(s.get('roles', []))}"


def main():
    rows = [json.loads(l) for l in open(HERE / "results" / "sig_traces.jsonl")]
    for level in ("pred", "event"):
        table = defaultdict(Counter)
        for r in rows:
            k = key(r["sig"], level)
            if k and r["grade"] == "pass" and r["op"] != "refused":
                for o in ([r["op"]] if r["op"] != "flow" else []) + r.get("inner", []) or ["flow"]:
                    table[k][o] += 1
        refused = [r for r in rows if r["op"] == "refused"]
        covered = [r for r in refused if key(r["sig"], level) in table]
        pure = sum(1 for c in table.values() if len(c) == 1)
        print(f"{level}: {len(table)} keys from right answers ({pure} with one operation); "
              f"{len(refused)} refused clauses, {len(covered)} share a key with a right answer")
        for r in covered[:8]:
            print("   ", r["clause"][:70], "->", table[key(r["sig"], level)].most_common(2))
        if level == "pred":
            (HERE / "sigroute_table.json").write_text(json.dumps({k: dict(v) for k, v in table.items()}, indent=0))


if __name__ == "__main__":
    main()
