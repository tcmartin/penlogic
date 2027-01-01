"""One fused pass per grid state (Triton): the state's hashes, the ARC colour-map check, the CPU search's
first-demonstration test, and ICL's closeness-to-targets score and exact reach, from the op outputs in a single
read of each grid. Replaces the ~100 int64 tensor passes of grids._hashes/_check/_cand (identical results).

States are contiguous rows (OFF[s]..OFF[s+1]); each row is a grid stored as 900 uint8 cells (row-major 30x30,
15 outside the grid). DEMO rows have a target TGT (index into TX); other rows are tests (ARC) or the query (ICL).

Outputs per state:
  VALID  every row ok
  HF1, HT1, HF2, HT2   full / demonstration-only hashes (same formula as grids._hashes)
  SOL    ARC: all demonstrations have the target shape, one consistent colour map (output colour -> target
         colour) fits them all, every test row is ok and maps to colours 0-9
  CAND   ARC: the state's first row is a demonstration with the target shape and a consistent map on its own
  REACH  ICL: every demonstration equals its target exactly (shape and cells)
  CLOSE  ICL: mean over demonstrations of 1 + share of equal cells (same shape) else
         0.5 * [any shared colour] / |colours(target)| (icl.compose ComposeSolver._grid_score, whose boolean
         matrix product gives 1 for any overlap rather than the overlap's size; mirrored)
Runs under TRITON_INTERPRET=1 on the CPU too (used for the identity tests without a GPU window).
"""
import os

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:          # pragma: no cover
    HAVE_TRITON = False

S = 30
NC = S * S


def available(device):
    if not HAVE_TRITON:
        return False
    return device.type == "cuda" or os.environ.get("TRITON_INTERPRET") == "1"


if HAVE_TRITON:
    @triton.jit
    def _or(a, b):
        return a | b

    @triton.jit
    def _field(w0, w1, w2, pos: tl.constexpr):
        """10-bit field starting at bit `pos` of the 192-bit value (w0, w1, w2)."""
        wi: tl.constexpr = pos // 64
        off: tl.constexpr = pos % 64
        if wi == 0:
            a = w0
            b = w1
        elif wi == 1:
            a = w1
            b = w2
        else:
            a = w2
            b = w2 * 0
        if off > 0:
            lo = (a >> off) & ((1 << (64 - off)) - 1)
        else:
            lo = a
        if off + 10 > 64:
            lo = lo | (b << (64 - off))
        return lo & 1023

    @triton.jit
    def _kernel(X, H, W, OK, DEMO, TGT, TX, TH, TW, OFF, RK, RG,
                VALID, HF1, HT1, HF2, HT2, SOL, CAND, REACH, CLOSE,
                BLOCK: tl.constexpr, ICL: tl.constexpr):
        s = tl.program_id(0)
        r0 = tl.load(OFF + s)
        r1 = tl.load(OFF + s + 1)
        offs = tl.arange(0, BLOCK)
        cm = offs < 900
        yy = offs // 30
        xx = offs % 30
        rk0 = tl.load(RK + offs, mask=cm, other=0)
        rk1 = tl.load(RK + 902 + offs, mask=cm, other=0)
        rk0h = tl.load(RK + 900)
        rk0w = tl.load(RK + 901)
        rk1h = tl.load(RK + 902 + 900)
        rk1w = tl.load(RK + 902 + 901)
        zero = tl.sum(rk0 * 0, 0)              # an int64 scalar zero
        hf1 = zero
        ht1 = zero
        hf2 = zero
        ht2 = zero
        w0 = zero
        w1 = zero
        w2 = zero
        c0 = zero
        c1 = zero
        c2 = zero
        allok = zero + 1
        bad = zero
        reach = zero + 1
        close = tl.sum(rk0.to(tl.float64) * 0.0, 0)
        ndemo = zero
        for r in range(r0, r1):
            okr = tl.load(OK + r).to(tl.int64)
            dm = tl.load(DEMO + r).to(tl.int64)
            h = tl.load(H + r)
            w = tl.load(W + r)
            x = tl.load(X + r * 900 + offs, mask=cm, other=15).to(tl.int64)
            rp = tl.minimum(r - r0, 63)
            g0 = tl.load(RG + rp)
            g1 = tl.load(RG + 64 + rp)
            hr0 = (tl.sum(tl.where(cm, x * rk0, 0), 0) + h * rk0h + w * rk0w) * g0
            hr1 = (tl.sum(tl.where(cm, x * rk1, 0), 0) + h * rk1h + w * rk1w) * g1
            hf1 += hr0
            hf2 += hr1
            ht1 += hr0 * dm
            ht2 += hr1 * dm
            allok = allok * okr
            if dm != 0:
                tg = tl.load(TGT + r)
                th = tl.load(TH + tg)
                tw = tl.load(TW + tg)
                shp = okr * (h == th).to(tl.int64) * (w == tw).to(tl.int64)
                bad += 1 - shp
                tv = cm & (yy < th) & (xx < tw)
                t = tl.load(TX + tg * 900 + offs, mask=cm, other=15).to(tl.int64)
                if ICL:
                    eq = tl.sum(tl.where(tv & (x == t), 1, 0), 0)
                    reach = reach * shp * (eq == th * tw).to(tl.int64)
                    ov = cm & (yy < h) & (xx < w)
                    # colour presence (0-9) of output and target
                    pa = tl.reduce(tl.where(ov & (x < 10), 1 << tl.minimum(x, 9), 0), 0, _or)
                    pb = tl.reduce(tl.where(tv & (t < 10), 1 << tl.minimum(t, 9), 0), 0, _or)
                    inter = zero
                    nb = zero
                    for c in tl.static_range(10):
                        inter += ((pa >> c) & (pb >> c) & 1)
                        nb += (pb >> c) & 1
                    sc_same = 1.0 + eq.to(tl.float64) / (th * tw).to(tl.float64)
                    # ICL computes (ha > 0) @ (hb > 0) on boolean arrays, which is True/False, not a count:
                    # mirrored exactly (any shared colour counts as 1)
                    anyc = ((pa & pb) != 0).to(tl.int64)
                    sc_diff = 0.5 * anyc.to(tl.float64) / tl.maximum(nb, 1).to(tl.float64)
                    close += tl.where(shp != 0, sc_same, sc_diff)
                    ndemo += 1
                else:
                    use = tv & (shp != 0)
                    code = tl.minimum(x, 15) * 10 + tl.minimum(t, 9)
                    b0 = tl.reduce(tl.where(use & (code < 64), 1 << (code % 64), 0), 0, _or)
                    b1 = tl.reduce(tl.where(use & (code >= 64) & (code < 128), 1 << (code % 64), 0), 0, _or)
                    b2 = tl.reduce(tl.where(use & (code >= 128), 1 << (code % 64), 0), 0, _or)
                    w0 = w0 | b0
                    w1 = w1 | b1
                    w2 = w2 | b2
                    if r == r0:
                        c0 = b0
                        c1 = b1
                        c2 = b2
            else:
                bad += 1 - okr
        tl.store(VALID + s, allok.to(tl.int8))
        tl.store(HF1 + s, hf1)
        tl.store(HT1 + s, ht1)
        tl.store(HF2 + s, hf2)
        tl.store(HT2 + s, ht2)
        if ICL:
            tl.store(REACH + s, (reach * allok).to(tl.int8))
            tl.store(CLOSE + s, close / tl.maximum(ndemo, 1).to(tl.float64))
        else:
            cons = zero + 1
            cons0 = zero + 1
            present = zero
            for a in tl.static_range(16):
                f = _field(w0, w1, w2, a * 10)
                cons = cons * ((f & (f - 1)) == 0).to(tl.int64)
                present = present | ((f != 0).to(tl.int64) << a)
                f0 = _field(c0, c1, c2, a * 10)
                cons0 = cons0 * ((f0 & (f0 - 1)) == 0).to(tl.int64)
            # test rows: every cell of a valid test output must map to 0-9 (unmapped colours stay as they are)
            for r in range(r0, r1):
                dm = tl.load(DEMO + r).to(tl.int64)
                if dm == 0:
                    okr = tl.load(OK + r).to(tl.int64)
                    h = tl.load(H + r)
                    w = tl.load(W + r)
                    x = tl.load(X + r * 900 + offs, mask=cm, other=0).to(tl.int64)
                    v = cm & (yy < h) & (xx < w)
                    pv = (present >> tl.minimum(x, 15)) & 1
                    nbad = tl.sum(tl.where(v & (x > 9) & (pv == 0), 1, 0), 0)
                    bad += okr * (nbad > 0).to(tl.int64)
            tl.store(SOL + s, (cons * (bad == 0).to(tl.int64)).to(tl.int8))
            # first row: a demonstration with the target shape whose map is consistent on its own
            d0 = tl.load(DEMO + r0).to(tl.int64)
            tg0 = tl.load(TGT + r0)
            tg0 = tl.maximum(tg0, 0)
            shp0 = tl.load(OK + r0).to(tl.int64) * (tl.load(H + r0) == tl.load(TH + tg0)).to(tl.int64) * \
                (tl.load(W + r0) == tl.load(TW + tg0)).to(tl.int64)
            tl.store(CAND + s, (d0 * shp0 * cons0).to(tl.int8))


def fused_check(tk, X, H, W, ok, L, icl=False):
    """Per state: V, HS [n, 4] (full1, train1, full2, train2), SO (ARC solution), CA (ARC candidate) — or with
    icl=True: V, HS, REACH, CLOSE. L is grids.Tasks.layout()'s dict (rows contiguous per state)."""
    from .grids import _consts
    dev = X.device
    R, RG, _ = _consts(dev)
    n = L["n"]
    off = L.get("off_t")
    if off is None:
        off = torch.as_tensor(L["off"], dtype=torch.long, device=dev)
    Xf = X.reshape(X.shape[0], NC).contiguous()
    tgt = L["tgt"].clamp(min=0).contiguous()
    o = {k: torch.empty(n, dtype=dt, device=dev) for k, dt in
         (("V", torch.int8), ("F1", torch.long), ("T1", torch.long), ("F2", torch.long), ("T2", torch.long),
          ("SO", torch.int8), ("CA", torch.int8), ("RE", torch.int8), ("CL", torch.float64))}
    if n:
        _kernel[(n,)](Xf, H.contiguous(), W.contiguous(), ok.to(torch.int8).contiguous(), L["demo"].to(torch.int8).contiguous(),
                      tgt, tk.TX.reshape(-1, NC).contiguous(), tk.TH.contiguous(), tk.TW.contiguous(), off,
                      R.contiguous(), RG.contiguous(),
                      o["V"], o["F1"], o["T1"], o["F2"], o["T2"], o["SO"], o["CA"], o["RE"], o["CL"],
                      BLOCK=1024, ICL=icl)
    HS = torch.stack([o["F1"], o["T1"], o["F2"], o["T2"]], 1)
    if icl:
        return o["V"].bool(), HS, o["RE"].bool(), o["CL"]
    return o["V"].bool(), HS, o["SO"].bool(), o["CA"].bool()
