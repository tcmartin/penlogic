"""Markdown tables of results/qualify.jsonl (latest record per workload).  python tools/report.py"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
recs = [json.loads(l) for l in open(os.path.join(ROOT, "results", "qualify.jsonl"))]
latest = {}
for r in recs:
    key = (r["kernel"], r.get("source"), r.get("tasks") or r.get("items") or r.get("games") or r.get("k"), r.get("depth"),
           r.get("steps"), r.get("docs"))
    latest[key] = r


def f(x, nd=2):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


print("| kernel | workload | identical | CPU (agent's code) | GPU run | speedup: CPU-s / GPU run | CPU wall / GPU run | peak MB | card free min MB |")
print("|---|---|---|---|---|---|---|---|---|")
failed = [r for r in latest.values() if r.get("failed")]
latest = {k: r for k, r in latest.items() if not r.get("failed")}
for k, r in latest.items():
    wl = []
    for name in ("tasks", "items", "games", "steps", "depth", "source", "k", "docs", "queries", "note"):
        if r.get(name) is not None:
            v = r[name]
            wl.append(f"{name} {os.path.basename(str(v))}" if name == "source" else f"{name} {v}")
    ident = r.get("identical")
    if r.get("rel_err") is not None:
        ident = f"rel err {r['rel_err']:.1e}"
    elif isinstance(ident, int) and not isinstance(ident, bool):
        ident = f"{ident}/{ident + (r.get('different') or 0)}" + (f" ({r['overflow']} overflow→CPU)" if r.get("overflow") else "")
    cpu = f"{f(r.get('cpu_process_s'))} CPU-s ({f(r.get('cpu_wall_s'))} s wall)"
    if r.get("cpu_process_s") and r.get("gpu_run_s"):
        sp = r["cpu_process_s"] / r["gpu_run_s"]
        spw = (r["cpu_wall_s"] / r["gpu_run_s"]) if r.get("cpu_wall_s") else None
    else:
        sp, spw = None, (r["cpu_wall_s"] / r["gpu_run_s"]) if r.get("cpu_wall_s") and r.get("gpu_run_s") else None
    print(f"| {r['kernel']} | {', '.join(wl)} | {ident} | {cpu} | {f(r.get('gpu_run_s'), 3)} s | "
          f"{(f(sp, 1) + 'x') if sp else 'n/a'} | {(f(spw, 1) + 'x') if spw else 'n/a'} | "
          f"{f(r.get('peak_mb'))} | {f(r.get('free_min_mb'))} |")

if failed:
    print("\nFailed workloads:\n")
    for r in failed:
        print(f"- {r['kernel']} ({r.get('note', '')}): {r['failed']}")
log = os.path.join(ROOT, "results", "qualify_all.log")
if os.path.exists(log):
    bad = [l.strip() for l in open(log) if l.startswith("== exit") and not l.startswith("== exit 0")]
    if bad:
        print("\nScripts that exited with an error (see results/qualify_all.log):\n")
        for l in bad:
            print("- " + l[3:])
