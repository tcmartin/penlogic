import glob, json, sys
from gpud.client import GPU
from gpud.kernels.grids import pack_tasks
n, depth = int(sys.argv[1]), int(sys.argv[2])
tasks = [json.load(open(f)) for f in sorted(glob.glob('/home/trevor/Projects/Research/penlogic/arc-data/data/training/*.json'))[:n]]
g = GPU('profile', autostart=False, wait=60, timeout=600)
for fused in (True, False):
    h = g.call('grids.profile', *pack_tasks(tasks), depth=depth, fused=fused, info=True)[1]
    print(json.dumps({k: h[k] for k in ("wall_s", "gpu_busy_s", "kernel_launches", "solutions")}), "fused", fused)
    for row in h["top_gpu"][:8]:
        print("   ", row)
