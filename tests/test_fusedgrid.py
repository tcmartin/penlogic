"""fused_check (Triton) against grids._hashes/_check/_cand on real op outputs.
Run on the CPU with TRITON_INTERPRET=1, or on the GPU.  python -m tests.test_fusedgrid [N_TASKS] [device]"""
import glob, json, random, sys
import numpy as np
import torch
from gpud.registry import Ctx
from gpud.kernels import grids as GR, arcops
from gpud.kernels.fusedgrid import fused_check

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
dev = torch.device(sys.argv[2] if len(sys.argv) > 2 else "cpu")
class Gv:
    def wait_ok(self, c): return True
ctx = Ctx(dev, Gv())
files = sorted(glob.glob("/home/trevor/Projects/Research/penlogic/arc-data/data/training/*.json"))[:n]
tasks = [json.load(open(f)) for f in files]
tk = GR.Tasks(ctx, *GR.pack_tasks(tasks))
st_task = np.arange(tk.T)
L = tk.layout(ctx, st_task)
X0, H0, W0 = tk.X[L["task_row"]], tk.H[L["task_row"]], tk.W[L["task_row"]]
bad = 0
sol_total = 0
for name, fn in GR.OPS:
    Xo, Ho, Wo, oko = fn(X0, H0, W0)
    V = torch.zeros(L["n"], dtype=torch.long, device=dev).index_add_(0, L["sidx"], (~oko).long()) == 0
    HS = GR._hashes(Xo, Ho, Wo, L)
    SO = GR._check(tk, Xo, Ho, Wo, oko, L)
    fr = torch.as_tensor(L["off"][:-1], device=dev)
    tg0 = tk.tgt[fr]
    CA = GR._cand(tk, Xo[fr], Ho[fr], Wo[fr], oko[fr], tg0.clamp(min=0)) & (tg0 >= 0)
    v2, hs2, so2, ca2 = fused_check(tk, Xo, Ho, Wo, oko, L)
    same = (torch.equal(V, v2) and torch.equal(HS, hs2) and torch.equal(SO & V, so2 & v2) and torch.equal(CA, ca2))
    sol_total += int((SO & V).sum())
    if not same:
        bad += 1
        print("MISMATCH", name, torch.equal(V, v2), torch.equal(HS, hs2), torch.equal(SO & V, so2 & v2), torch.equal(CA, ca2))
    # ICL mode: reach and closeness against a numpy rendering of ComposeSolver._grid_score
    v3, hs3, re3, cl3 = fused_check(tk, Xo, Ho, Wo, oko, L, icl=True)
    Xn, Hn, Wn, okn = Xo.cpu().numpy(), Ho.cpu().numpy(), Wo.cpu().numpy(), oko.cpu().numpy()
    for t in range(tk.T):
        rows = range(L["off"][t], L["off"][t + 1])
        dem = [r for r in rows if bool(L["demo"][r])]
        tot, reach = 0.0, True
        for r in dem:
            g = tk.tgt[r].item()
            A = Xn[r, :Hn[r], :Wn[r]]; B = tk.TX[g, :tk.TH[g], :tk.TW[g]].cpu().numpy()
            if A.shape == B.shape and okn[r]:
                tot += 1.0 + (A == B).mean(); reach &= bool((A == B).all())
            else:
                reach = False
                ha = np.bincount(A.ravel(), minlength=16)[:10]; hb = np.bincount(B.ravel(), minlength=16)[:10]
                tot += 0.5 * float((ha > 0) @ (hb > 0)) / max(1, (hb > 0).sum())
        score = tot / max(1, len(dem))
        allok = all(okn[r] for r in rows)
        if abs(score - float(cl3[t])) > 1e-12 or (reach and allok) != bool(re3[t]):
            bad += 1
            if bad < 5:
                print("ICL MISMATCH", name, t, score, float(cl3[t]), reach, bool(re3[t]))
print(f"ops {len(GR.OPS)} x {tk.T} tasks: mismatches {bad} (solutions seen {sol_total})")
sys.exit(1 if bad else 0)
