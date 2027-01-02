"""Cut new 17-frame 256 px training clips (same recipe as video/ltx_pairs.py) at random times inside the training
part (first 70%) of the three source videos. Saves $D/v25_new_vid.npy and v25_new_clips.json. Run with the 'cool'
env python (imageio_ffmpeg)."""
import sys, json, numpy as np
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-visual/video")
from ltx_pairs import clip, VIDEOS
D = "/srv/ai/projects/nonneural-visual/ltx25"
rng = np.random.default_rng(5); plan = {"rec": 30, "screen": 9, "cat": 9}; out, info = [], []
for name, n in plan.items():
    path, dur, _ = VIDEOS[name]
    for t in rng.uniform(1, 0.7 * dur - 3, n):
        c = clip(path, float(t))
        if c is not None: out.append(c); info.append([name, round(float(t), 2)])
    print(name, len(out), flush=True)
np.save(f"{D}/v25_new_vid.npy", np.stack(out)); json.dump(info, open(f"{D}/v25_new_clips.json", "w"))
