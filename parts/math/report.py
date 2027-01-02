"""Build the comparison tables from saved solver results and saved Qwen completions.

Both are graded here with the same checker in grade.py.
"""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data_split import load
from grade import extract_gsm_answer, gsm_correct, last_boxed, math_equal


def read(path):
    if not os.path.exists(path):
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in open(path))}


def main():
    out = []
    for bench in ("math500", "gsm8k"):
        qwen = read(os.path.join(HERE, "qwen_outputs", bench + ".jsonl"))
        for split in ("dev", "heldout"):
            items = load(bench, split)
            sol = read(os.path.join(HERE, "results", "%s_%s.jsonl" % (bench, split)))
            groups = defaultdict(list)
            for x in items:
                r = sol.get(x["id"], {})
                pred = r.get("pred")
                if bench == "math500":
                    s_ok = pred is not None and math_equal(pred, x["answer"])
                else:
                    s_ok = pred is not None and gsm_correct(pred, x["answer"])
                q = qwen.get(x["id"])
                q_ok = None
                if q is not None:
                    if bench == "math500":
                        q_ok = math_equal(last_boxed(q["completion"]), x["answer"])
                    else:
                        q_ok = gsm_correct(extract_gsm_answer(q["completion"]), x["answer"])
                row = (pred is not None, s_ok, q_ok, q["capped"] if q else None)
                groups["ALL"].append(row)
                if bench == "math500":
                    groups[x["subject"]].append(row)
            out.append("\n%s %s" % (bench.upper(), split))
            out.append("%-24s %4s | %8s %7s %9s | %6s %7s %7s" % (
                "group", "n", "answered", "correct", "precision", "qwen n", "correct", "capped"))
            for g in sorted(groups, key=lambda k: (k == "ALL", k)):
                rs = groups[g]
                a = sum(r[0] for r in rs)
                c = sum(r[1] for r in rs)
                qr = [r for r in rs if r[2] is not None]
                qc = sum(r[2] for r in qr)
                cap = sum(bool(r[3]) for r in qr)
                both = [r for r in qr]
                out.append("%-24s %4d | %8d %6.1f%% %9s | %6d %6s %7d" % (
                    g, len(rs), a, 100 * c / len(rs), ("%.0f%%" % (100 * c / a)) if a else "-",
                    len(qr), ("%.1f%%" % (100 * qc / len(qr))) if qr else "-", cap))
            # head-to-head on items both have, using solver answers
            rs = [r for r in groups["ALL"] if r[2] is not None]
            if rs:
                sa = [r for r in rs if r[0]]
                out.append("on the %d items Qwen ran: solver %d correct, Qwen %d correct; "
                           "on the %d items the solver answered, Qwen got %d right and the solver %d" % (
                               len(rs), sum(r[1] for r in rs), sum(r[2] for r in rs),
                               len(sa), sum(r[2] for r in sa), sum(r[1] for r in sa)))
    print("\n".join(out))


if __name__ == "__main__":
    main()
