"""Where do two scorers differ? Per-byte bits dumps (float32, one per eval byte) of the same eval text,
broken down by the kind of byte and where it sits in a word.
  analyze_dump.py <eval.txt> <a.f32> <b.f32> [names]"""
import sys, numpy as np
t = np.frombuffer(open(sys.argv[1], 'rb').read(), dtype=np.uint8)
a = np.fromfile(sys.argv[2], dtype=np.float32); b = np.fromfile(sys.argv[3], dtype=np.float32)
n = min(len(t), len(a), len(b)); t, a, b = t[:n], a[:n], b[:n]
prev = np.concatenate([[10], t[:-1]])
isal = lambda x: ((x >= 65) & (x <= 90)) | ((x >= 97) & (x <= 122)) | (x >= 128)
cls = {
  'word start (after space)': isal(t) & (prev == 32),
  'inside word': isal(t) & isal(prev),
  'digit': (t >= 48) & (t <= 57),
  'space': t == 32,
  'punctuation': ~isal(t) & ~((t >= 48) & (t <= 57)) & (t != 32) & (t != 10),
  'newline': t == 10,
  'capital letter': (t >= 65) & (t <= 90),
}
# position inside the word (1st, 2nd, 3rd+ letter)
pos = np.zeros(n, dtype=int)
for i in range(1, n):
    pos[i] = pos[i - 1] + 1 if isal(t[i]) else 0
for k in (1, 2, 3):
    cls[f'letter #{k}{"+" if k == 3 else ""} of word'] = (pos == k) if k < 3 else (pos >= 3)
print(f"{'class':28s} {'bytes':>8s} {'A bpb':>7s} {'B bpb':>7s} {'B-A total bits':>15s}")
for k, m in cls.items():
    if m.sum() == 0: continue
    print(f"{k:28s} {m.sum():8d} {a[m].mean():7.4f} {b[m].mean():7.4f} {(b[m]-a[m]).sum():15.0f}")
print(f"{'all':28s} {n:8d} {a.mean():7.4f} {b.mean():7.4f} {(b-a).sum():15.0f}")
d = b - a
print('bytes where B is better by >1 bit:', (d < -1).sum(), ' worse by >1 bit:', (d > 1).sum())
