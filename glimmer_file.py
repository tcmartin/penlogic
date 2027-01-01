"""Read GGUF v3 directories without allocating objects for half a million merge strings."""

import struct
from pathlib import Path
import numpy as np
import gguf


def directory(path):
    with open(path, "rb") as f:

        def number(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(number("Q")).decode("utf-8", "replace")

        def field(kind, keep=False):
            if kind == 8:
                return string()
            if kind == 9:
                item, count = number("I"), number("Q")
                if item == 8:
                    if keep:
                        return [string() for _ in range(count)]
                    for _ in range(count):
                        f.seek(number("Q"), 1)
                    return
                f.seek(count * struct.calcsize("<" + "BbHhIif?xxQqd"[item]), 1)
                return
            return number("BbHhIif?xxQqd"[kind])

        if f.read(8) != b"GGUF\x03\0\0\0":
            raise ValueError("Expected GGUF v3")
        n, meta = number("Q"), number("Q")
        align = 32
        for _ in range(meta):
            key = string()
            value = field(number("I"), key == "tokenizer.ggml.tokens")
            if key == "tokenizer.ggml.tokens":
                tokens = value
            if key == "general.alignment":
                align = value
        tensors = {}
        for _ in range(n):
            name = string()
            shape = [number("Q") for _ in range(number("I"))]
            kind, offset = gguf.GGMLQuantizationType(number("I")), number("Q")
            tensors[name] = (shape, kind, offset)
        base = (f.tell() + align - 1) // align * align
        return tokens, {k: (s, t, o + base) for k, (s, t, o) in tensors.items()}


def read(path, info, idx=slice(None)):
    (width, n), kind, start = info
    block, size = gguf.GGML_QUANT_SIZES[kind]
    assert width % block == 0
    data = np.memmap(
        path, dtype=np.uint8, mode="r", offset=start, shape=(n, width // block * size)
    )
    return gguf.dequantize(data[idx], kind).reshape(-1, width).astype("f")


if __name__ == "__main__":
    import sys

    tokens, tensors = directory(sys.argv[1])
    print(len(tokens), tokens[300:312], len(tensors))
    for name, info in tensors.items():
        if name.startswith(("output", "token_embd", "blk.0.", "blk.1.")):
            print(name, *info)
