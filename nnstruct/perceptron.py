"""ctypes bridge to core.c and a hashed weight table that can be saved compactly."""
import ctypes
import os
import subprocess

import numpy as np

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
lib.average.restype = None
lib.average.argtypes = [P, P, ctypes.c_longlong, ctypes.c_long, P]


def ptr(a):
    return None if a is None else a.ctypes.data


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
        z = np.load(path, allow_pickle=False)
        t = cls(int(z["bits"]), int(z["nclass"]), train=False)
        t.w[z["idx"]] = z["val"].astype(np.float32)
        return t, z
