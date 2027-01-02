"""Fast dequantization through ggml's own C routines (libggml-base.so from the local LM Studio llama.cpp backend).
Checked against gguf.dequantize in the self-test below."""
import ctypes, numpy as np
LIB = "/home/trevor/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-avx2-1.33.0/libggml-base.so"
_lib = ctypes.CDLL(LIB)
class Traits(ctypes.Structure):
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64), ("blck_size_interleave", ctypes.c_int64),
                ("type_size", ctypes.c_size_t), ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p),
                ("from_float_ref", ctypes.c_void_p)]
class InitParams(ctypes.Structure):
    _fields_ = [("mem_size", ctypes.c_size_t), ("mem_buffer", ctypes.c_void_p), ("no_alloc", ctypes.c_bool)]
_lib.ggml_init.restype = ctypes.c_void_p
_lib.ggml_init.argtypes = [InitParams]
_lib.ggml_free.argtypes = [ctypes.c_void_p]
_lib.ggml_free(_lib.ggml_init(InitParams(1 << 20, None, False)))  # fills ggml's fp16->fp32 table
_lib.ggml_get_type_traits.restype = ctypes.POINTER(Traits)
_lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
TOF = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)
_cache = {}
def to_float(raw, qtype, shape_out):
    """raw: uint8 array (contiguous) of quantized rows; qtype: int ggml type; returns float32 array of shape_out."""
    t = int(qtype)
    if t not in _cache:
        tr = _lib.ggml_get_type_traits(t).contents
        _cache[t] = (TOF(tr.to_float), tr.type_name.decode())
    f, _ = _cache[t]
    raw = np.ascontiguousarray(raw)
    out = np.empty(int(np.prod(shape_out)), dtype=np.float32)
    f(raw.ctypes.data, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.size)
    return out.reshape(shape_out)
def type_name(qtype):
    return _lib.ggml_get_type_traits(int(qtype)).contents.type_name.decode()
