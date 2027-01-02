"""Throughput of checking candidate arithmetic programs: torch CPU vs GPU.
Programs are binary trees over 5 numbers, written as fixed-shape left-deep and balanced
forms with 4 operators each; each batch row is (numbers of a problem, program)."""
import sys, time, torch
dev = sys.argv[1]
torch.manual_seed(0)
N = int(sys.argv[2])
nums = torch.randint(1, 100, (N, 5), device=dev).double()
ops = torch.randint(0, 4, (N, 4), device=dev)
perm = torch.argsort(torch.rand(N, 5, device=dev), dim=1)
x = torch.gather(nums, 1, perm)
gold = torch.randint(1, 1000, (N,), device=dev).double()
def ap(a, b, o):
    r = torch.where(o == 0, a + b, torch.where(o == 1, a - b, torch.where(o == 2, a * b, a / b)))
    return r
for _ in range(2):
    if dev == "cuda": torch.cuda.synchronize()
    t = time.time()
    v = x[:, 0]
    for k in range(4):
        v = ap(v, x[:, k + 1], ops[:, k])
    hit = ((v - gold).abs() < 1e-6) & ((v - v.round()).abs() < 1e-9)
    s = int(hit.sum())
    if dev == "cuda": torch.cuda.synchronize()
    dt = time.time() - t
print("%s: %d programs in %.3fs = %.1f M programs/s (hits %d)" % (dev, N, dt, N / dt / 1e6, s))
