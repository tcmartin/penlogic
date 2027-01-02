"""ctypes bridge to core.c and a hashed weight table that can be saved compactly."""
import array
import ctypes
import os
import subprocess
import zipfile

try:
    import numpy as np
except ImportError:      # inference works without numpy (training needs it)
    np = None

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(HERE, "_core.so")


def _build():
    src = os.path.join(HERE, "core.c")
    if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(src):
        tmp = _SO + ".%d.tmp" % os.getpid()
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", tmp, src])
        os.replace(tmp, _SO)   # atomic: running processes keep the old file


_build()
lib = ctypes.CDLL(_SO)
P = ctypes.c_void_p
lib.tagger_pass.restype = ctypes.c_long
lib.tagger_pass.argtypes = [P, P, P, ctypes.c_uint64, ctypes.c_int, P, ctypes.c_int, P, P, ctypes.c_int, P, P, P,
                            ctypes.c_int, P]
lib.parser_pass.restype = ctypes.c_long
lib.parser_pass.argtypes = [P, P, P, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, P, P, P, P, P, ctypes.c_int,
                            P, P, P, P, ctypes.c_float, ctypes.c_uint]
lib.parser_beam_pass.restype = ctypes.c_long
lib.parser_beam_pass.argtypes = [P, P, P, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, P, P, P, P, P, ctypes.c_int,
                                 P, P, P, P, ctypes.c_int]
lib.set_fset.restype = None
lib.set_fset.argtypes = [ctypes.c_int]
lib.parser_joint_pass.restype = ctypes.c_long
lib.parser_joint_pass.argtypes = [P, P, P, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, P, P, P, P, P, P, P,
                                  ctypes.c_int, P, P, P, P, P, ctypes.c_int]
lib.tagger_top3.restype = ctypes.c_long
lib.tagger_top3.argtypes = [P, ctypes.c_uint64, ctypes.c_int, P, ctypes.c_int, P, ctypes.c_int, P, ctypes.c_int, P,
                            ctypes.c_float]
lib.set_alt_out.restype = None
lib.set_alt_out.argtypes = [P, P]
lib.set_margin_out.restype = None
lib.set_margin_out.argtypes = [P]
lib.scatter_f16.restype = None
lib.scatter_f16.argtypes = [P, P, ctypes.c_long, P]
lib.average.restype = None
lib.average.argtypes = [P, P, ctypes.c_longlong, ctypes.c_long, P]


def ptr(a):
    if a is None:
        return None
    if isinstance(a, array.array):
        return a.buffer_info()[0]
    return a.ctypes.data


def zeros(typecode, n):
    return array.array(typecode, bytes(array.array(typecode).itemsize * n))


def _read_npy(data):
    """(dtype descr, shape, raw bytes) from .npy file contents."""
    assert data[:6] == b"\x93NUMPY"
    major = data[6]
    if major == 1:
        hl = int.from_bytes(data[8:10], "little"); start = 10
    else:
        hl = int.from_bytes(data[8:12], "little"); start = 12
    import ast
    hdr = ast.literal_eval(data[start:start + hl].decode("latin-1"))
    return hdr["descr"], hdr["shape"], data[start + hl:]


class WTable:
    """Inference-only weights in an array('f'), loaded without numpy."""

    def __init__(self, bits, nclass):
        self.bits, self.nclass, self.mask = bits, nclass, (1 << bits) - 1
        self.w = zeros("f", (1 << bits) + nclass)


def load_weights(path):
    """Dense float32 weight table from a saved .npz, as array('f') (no numpy)."""
    z = zipfile.ZipFile(path)
    vals = {}
    for name in z.namelist():
        d, shape, raw = _read_npy(z.read(name))
        vals[name[:-4]] = (d, shape, raw)
    bits = int.from_bytes(vals["bits"][2][:8], "little", signed=True)
    nclass = int.from_bytes(vals["nclass"][2][:8], "little", signed=True)
    assert vals["idx"][0] == "<u4" and vals["val"][0] == "<f2"
    t = WTable(bits, nclass)
    idx = array.array("I", vals["idx"][2]); val = array.array("H", vals["val"][2])
    lib.scatter_f16(ptr(idx), ptr(val), len(idx), ptr(t.w))
    return t


class Table:
    """Hashed weight table: feature hash -> row of nclass floats starting at fin(h) & mask."""

    def __init__(self, bits, nclass, train=True):
        self.bits, self.nclass = bits, nclass
        self.mask = (1 << bits) - 1
        n = (1 << bits) + nclass
        self.w = np.zeros(n, np.float32)
        self.u = np.zeros(n, np.float64) if train else None
        self.c = np.ones(1, np.int64)

    def averaged(self):
        out = np.empty_like(self.w)
        lib.average(ptr(self.w), ptr(self.u), int(self.c[0]), len(self.w), ptr(out))
        return out

    @staticmethod
    def save_weights(path, w, bits, nclass, **meta):
        """Store nonzero weights only, as float16 with uint32 indices."""
        nz = np.flatnonzero(np.abs(w) > 1e-3).astype(np.uint32)
        np.savez_compressed(path, idx=nz, val=w[nz].astype(np.float16), bits=bits, nclass=nclass,
                            **{k: np.array(v) for k, v in meta.items()})

    @classmethod
    def load(cls, path):
        return load_weights(path), None
