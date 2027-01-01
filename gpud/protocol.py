"""Wire format between agents and gpud: one frame per message over a Unix stream socket.

    frame   = b"GPUD" | u32 header_len | u64 payload_len | header (JSON, utf-8) | payload
    header  = {..., "arrays": [{"dtype": "float64", "shape": [n, d]}, ...]}
    payload = the arrays' raw C-order bytes, one after another

Arrays travel as raw bytes (no pickle), so a message costs one copy each way. Only numeric numpy
dtypes are accepted; nothing in a frame is ever executed.
"""
import json
import struct

import numpy as np

MAGIC = b"GPUD"
_HDR = struct.Struct("<4sIQ")
MAX_HEADER = 1 << 20
MAX_PAYLOAD = 8 << 30
DTYPES = {"bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
          "float16", "float32", "float64"}


class ProtocolError(Exception):
    pass


def _recv_exact(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed the connection")
        got += k
    return buf


def send(sock, header, arrays=()):
    arrays = [np.ascontiguousarray(a) for a in arrays]
    meta = []
    for a in arrays:
        if a.dtype.name not in DTYPES:
            raise ProtocolError(f"unsupported dtype {a.dtype}")
        meta.append({"dtype": a.dtype.name, "shape": list(a.shape)})
    h = dict(header)
    h["arrays"] = meta
    hb = json.dumps(h, separators=(",", ":")).encode()
    total = sum(a.nbytes for a in arrays)
    sock.sendall(_HDR.pack(MAGIC, len(hb), total) + hb)
    for a in arrays:
        if a.nbytes:
            sock.sendall(memoryview(a).cast("B"))


def recv(sock):
    magic, hl, pl = _HDR.unpack(bytes(_recv_exact(sock, _HDR.size)))
    if magic != MAGIC:
        raise ProtocolError("bad magic")
    if hl > MAX_HEADER or pl > MAX_PAYLOAD:
        raise ProtocolError("frame too large")
    header = json.loads(bytes(_recv_exact(sock, hl)).decode())
    payload = _recv_exact(sock, pl) if pl else bytearray()
    arrays, off = [], 0
    for m in header.get("arrays", []):
        if m["dtype"] not in DTYPES:
            raise ProtocolError(f"unsupported dtype {m['dtype']}")
        dt = np.dtype(m["dtype"])
        shape = tuple(int(s) for s in m["shape"])
        n = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        if off + n > len(payload):
            raise ProtocolError("payload shorter than declared arrays")
        arrays.append(np.frombuffer(payload, dtype=dt, count=n // dt.itemsize if dt.itemsize else 0,
                                    offset=off).reshape(shape))
        off += n
    if off != len(payload):
        raise ProtocolError("payload longer than declared arrays")
    return header, arrays
