"""Memory evidence for the gpu_run margin: per-process card use sampled every 0.5 s during gpud's GPU window
(results/gpu_samples.tsv), plus the teacher's own peak reports. Prints the measured peaks and the card's free
memory if gpud and the teacher ran together (they can't under the current rule, so this sums measured peaks).

  python tools/mem_evidence.py [GPUD_PID]
"""
import json, sys, glob
S = "/home/trevor/Projects/Research/nonneural-gpu/results/gpu_samples.tsv"
GLIMMER = 335854
rows = []
for line in open(S):
    t, fu, apps = (line.rstrip("\\n").rstrip("\n").split("\t") + [""])[:3]
    free, used = map(int, fu.split(","))
    procs = {int(a.split(",")[0]): int(a.split(",")[1]) for a in apps.split(";") if a}
    rows.append((float(t), free, used, procs))
gpud = int(sys.argv[1]) if len(sys.argv) > 1 else json.load(open("/run/user/1001/nonneural-gpu/gpud.sock.status.json"))["pid"]
total = rows[0][1] + rows[0][2]
g = [p.get(gpud, 0) for _, _, _, p in rows]
others = [used - p.get(gpud, 0) for _, _, used, p in rows]
gl = [p.get(GLIMMER, 0) for _, _, _, p in rows]
teacher_peaks = []
for f in glob.glob("/srv/ai/projects/nonneural-lm-data/distill/r2/teacher.log"):
    for l in open(f):
        if l.startswith("{") and "nvsmi_peak_mb" in l:
            teacher_peaks.append(json.loads(l)["nvsmi_peak_mb"])
tp = max(teacher_peaks) if teacher_peaks else None
res = {"samples": len(rows), "seconds": round(rows[-1][0] - rows[0][0]), "card_total_mb": total,
       "gpud_peak_mb": max(g), "gpud_median_mb": sorted(g)[len(g) // 2], "glimmer_min_max_mb": [min(gl), max(gl)],
       "everything_but_gpud_max_mb": max(others), "card_free_min_mb": min(r[1] for r in rows),
       "teacher_peak_mb (its own reports)": tp}
if tp:
    joint_used = max(others) + tp + max(g)
    res["joint_estimate_used_mb"] = joint_used
    res["joint_estimate_free_mb"] = total - joint_used
print(json.dumps(res, indent=1))
