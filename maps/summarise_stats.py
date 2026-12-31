"""Turn stats_<model>.json into a compact by-depth table (markdown) for the maps."""
import json, re, sys, numpy as np
model = sys.argv[1]
rows = json.load(open(f"stats_{model}.json"))
def stage(n):
    n = re.sub(r"\.(weight|bias)$", "", n)
    m = re.match(r"(encoder|decoder)\.(down_blocks|up_blocks|mid_block)\.?(\d+)?", n)
    if m: return f"{m.group(1)}.{m.group(2)}{'.' + m.group(3) if m.group(3) else ''}"
    m = re.match(r"v\.blk\.(\d+)\.", n)
    if m: return f"blk {int(m.group(1)) // 10 * 10:02d}-{int(m.group(1)) // 10 * 10 + 9:02d}"
    return n.rsplit(".", 1)[0] if n.count(".") > 1 else n
groups = {}
for r in rows:
    if "erank" in r:
        groups.setdefault(stage(r["name"]), []).append(r)
print("| stage | matrices | RMS weight (median) | effective rank / size (median) | rank for 90% / size (median) | top direction share (max) |")
print("|---|---|---|---|---|---|")
for k, g in groups.items():
    print(f"| {k} | {len(g)} | {np.median([x['rms'] for x in g]):.4f} | {np.median([x['erank'] / x['dim'] for x in g]):.2f} | "
          f"{np.median([x['rank90'] / x['dim'] for x in g]):.2f} | {max(x['top_share'] for x in g):.3f} |")
norms = [r for r in rows if r["name"].endswith(("norm1.weight", "norm2.weight", "ln1.weight", "ln2.weight", "norm.weight"))]
if norms:
    print(f"\nNorm scales: median {np.median([r['mean'] for r in norms]):.3f}, range {min(r['mean'] for r in norms):.3f}-{max(r['mean'] for r in norms):.3f} (mean of each scale vector).")
