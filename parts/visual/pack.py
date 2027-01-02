"""Pack number tables into printable strings, in the style of the 365-byte pen controller:
each number is rounded to one of 64 (6-bit) or 91 levels and stored as one ASCII character,
with one scale per table column. Used to write self-contained .py files whose size we report."""
import numpy as np

A64 = "".join(chr(c) for c in range(35, 35 + 64) if chr(c) != "\\") + chr(99)   # '#'..'b' minus backslash, plus 'c'
assert len(A64) == 64 and len(set(A64)) == 64 and '"' not in A64

def pack(W, axis_scale=0):
    """W (rows, cols) -> (string, per-column scale list). Values map to 0..63 around 31.5."""
    W = np.asarray(W, np.float64)
    s = np.abs(W).max(axis_scale, keepdims=True) / 31.5 + 1e-12
    q = np.clip(np.round(W / s + 31.5), 0, 63).astype(int)
    return "".join(A64[v] for v in q.ravel()), s.ravel()

def unpack(txt, shape, scale, axis_scale=0):
    lut = {c: i for i, c in enumerate(A64)}
    q = np.array([lut[c] for c in txt], np.float64).reshape(shape) - 31.5
    return q * (scale[None, :] if axis_scale == 0 else scale[:, None])

def pack_scales(s):
    """Scales as a short decimal string (3 significant digits each)."""
    return ",".join(f"{v:.3g}" for v in s)
