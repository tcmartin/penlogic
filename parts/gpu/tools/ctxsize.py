"""Measure how much GPU memory this process's CUDA context and libraries take (nvidia-smi per-pid)."""
import os, subprocess, time, torch
def used():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        p, m = [s.strip() for s in line.split(",")]
        if int(p) == os.getpid():
            return int(m)
    return 0
t = time.time(); torch.cuda.init(); x = torch.zeros(1, device="cuda"); torch.cuda.synchronize()
print("context", used(), "MB", f"{time.time()-t:.1f}s")
a = torch.randn(256, 256, device="cuda"); (a @ a).sum().item(); print("after matmul (cublas)", used())
torch.linalg.solve(a + 256 * torch.eye(256, device="cuda"), a).sum().item(); print("after solve (cusolver)", used())
torch.linalg.eigh(a @ a.T).eigenvalues.sum().item(); print("after eigh", used())
b = a.double(); torch.linalg.solve(b @ b.T + torch.eye(256, device="cuda", dtype=torch.float64), b).sum().item(); print("after f64 solve", used())
torch.sort(torch.randn(10**6, device="cuda")).values.sum().item(); torch.zeros(10**6, device="cuda", dtype=torch.long).scatter_add_(0, torch.randint(0, 10**6, (10**6,), device="cuda"), torch.ones(10**6, device="cuda", dtype=torch.long)).sum().item()
print("after sort/scatter", used(), "allocated", torch.cuda.memory_allocated() >> 20, "reserved", torch.cuda.memory_reserved() >> 20)
print("free", torch.cuda.mem_get_info()[0] >> 20)
