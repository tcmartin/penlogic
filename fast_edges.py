"""Build shortlists in fixed memory and rerank them against the full fitted metric."""

import ctypes as c, sys, json, time
from pathlib import Path
import numpy as np
from weight_space import WIDTHS, ROOT


def main(folder, codes, lib):
    start = time.monotonic()
    names = json.loads((ROOT / "terms.json").read_text())
    n = len(names)
    k = 96
    folder.mkdir()
    assert k < n < 65536 and names == json.loads(
        codes.with_name("terms.json").read_text()
    )
    raw = np.fromfile(codes, dtype="u1").reshape(n, 128)
    x = np.stack([raw & 15, raw >> 4], axis=-1).astype("i2").reshape(n, 256) * 2 - 15
    assert x.flags.c_contiguous
    so = c.CDLL(str(lib.resolve()))
    I, V = c.c_int, c.c_void_p
    so.shortlist.argtypes = [V, I, I, I, I, V]
    so.add_view.argtypes = [V, I, I, I, I, I, V, V, c.c_float]
    so.shortlist.restype = so.add_view.restype = None
    weights = json.loads((ROOT / "wide/metric.json").read_text())
    tables = []
    for j, d in enumerate((*WIDTHS, 6656, 6656)):
        path = ROOT / str(j) if j < 5 else ROOT / "wide" / str(j - 5)
        tables.append(np.memmap(path, mode="r", dtype="i1", shape=(n, d)))
    for lo in range(0, n, 2048):
        end = min(n, lo + 2048)
        ids = np.empty((end - lo, k), dtype="u2")
        z = np.zeros(ids.shape, dtype="f")
        so.shortlist(x.ctypes.data, n, lo, end, k, ids.ctypes.data)
        assert ids.max() < n
        for w, table in zip(weights, tables):
            so.add_view(
                table.ctypes.data,
                n,
                table.shape[1],
                lo,
                end,
                k,
                ids.ctypes.data,
                z.ctypes.data,
                w,
            )
        assert np.isfinite(z).all()
        order = (-z).argsort(1)[:, :64]
        np.savez(
            folder / str(lo),
            ids=np.take_along_axis(ids, order, 1),
            scores=np.take_along_axis(z, order, 1) / sum(weights),
        )
        print(end, round(time.monotonic() - start, 2), flush=True)
    (folder / "terms.json").write_text(json.dumps(names))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
