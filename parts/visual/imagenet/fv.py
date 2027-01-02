"""PCA, diagonal GMM and Fisher vector encoding (Perronnin, Sanchez & Mensink 2010; Sanchez et al. 2013).
Everything here is plain linear algebra on fixed tables."""
import math, numpy as np, torch
torch.set_flush_denormal(True)


def fit_pca(X, d):
    mu = X.mean(0)
    C = np.cov((X - mu).T.astype(np.float64))
    e, V = np.linalg.eigh(C)
    V = V[:, ::-1][:, :d]; e = e[::-1][:d]
    W = V / np.sqrt(e + 1e-6 * e[0])      # PCA + whitening
    return mu.astype(np.float32), W.astype(np.float32)


def fit_gmm(X, K, iters=40, seed=0, chunk=50000, device="cpu"):
    """EM for a diagonal GMM in float32 torch (CPU). X: (N, D)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.from_numpy(np.ascontiguousarray(X, np.float32))          # stays on CPU; chunks go to device
    N, D = X.shape
    gvar = X.var(0).to(device)
    mu = X[torch.randperm(N, generator=g)[:K]].to(device)
    var = gvar.repeat(K, 1).clone()
    w = torch.full((K,), 1.0 / K, device=device)
    for it in range(iters):
        S0 = torch.zeros(K, device=device); S1 = torch.zeros(K, D, device=device); S2 = torch.zeros(K, D, device=device); ll = 0.0
        for s in range(0, N, chunk):
            x = X[s:s + chunk].to(device)
            lp = _logp(x, w, mu, var)
            lse = torch.logsumexp(lp, 1, keepdim=True); ll += lse.sum().item()
            r = torch.exp(lp - lse)
            S0 += r.sum(0); S1 += r.T @ x; S2 += r.T @ (x * x)
        w = S0 / N
        mu = S1 / S0[:, None].clamp_min(1e-6)
        var = (S2 / S0[:, None].clamp_min(1e-6) - mu ** 2).clamp_min(1e-4 * gvar.mean())
        # re-seed empty components
        dead = S0 < 1e-3 * N / K
        if dead.any() and it < iters - 5:
            idx = torch.randperm(N, generator=g)[:int(dead.sum())]
            mu[dead] = X[idx].to(device); var[dead] = gvar; w[dead] = 1.0 / K; w = w / w.sum()
        if it % 10 == 0 or it == iters - 1:
            print(f"  gmm K={K} it {it} mean loglik {ll / N:.3f} dead {int(dead.sum())}", flush=True)
    return w.cpu().numpy(), mu.cpu().numpy(), var.cpu().numpy()


def _logp(x, w, mu, var):
    iv = 1.0 / var
    return (torch.log(w) - 0.5 * (torch.log(2 * np.pi * var).sum(1) + (mu * mu * iv).sum(1)))[None] \
        - 0.5 * ((x * x) @ iv.T) + x @ (mu * iv).T


class FV:
    """Fisher vector encoder for one descriptor type: PCA-whiten, append xy, GMM gradients, power + L2 norm."""
    def __init__(self, mu, W, gw, gmu, gvar, xyw=1.0):
        self.mu, self.W, self.xyw = mu, W, xyw
        self.gw, self.gmu, self.gvar = gw.astype(np.float32), gmu.astype(np.float32), gvar.astype(np.float32)
        iv = 1.0 / self.gvar
        self.iv, self.isd = iv, np.sqrt(iv)
        self.A = iv.T.copy()                                # D x K
        self.B = (self.gmu * iv).T.copy()
        self.c = (np.log(self.gw) - 0.5 * (np.log(2 * np.pi * self.gvar).sum(1) + (self.gmu ** 2 * iv).sum(1))).astype(np.float32)
        self.dim = 2 * self.gmu.size

    def project(self, D, xy):
        z = (D - self.mu) @ self.W
        return np.concatenate([z, self.xyw * xy], 1).astype(np.float32)

    def encode(self, D, xy):
        """torch on one CPU thread (numpy's transposed float32 matmuls were 10x slower here)."""
        if not hasattr(self, "_t"):
            self._t = {k: torch.from_numpy(np.ascontiguousarray(getattr(self, k), np.float32))
                       for k in ("A", "B", "c", "gmu", "iv", "isd", "gw")}
        t = self._t
        x = torch.from_numpy(self.project(D, xy))
        T = len(x)
        x2 = x * x
        lp = torch.addmm(x @ t["B"] + t["c"], x2, t["A"], alpha=-0.5)
        r = torch.softmax(lp, 1)
        r = r * (r >= 1e-4)                                  # sparse posteriors (Sanchez et al. 2013)
        S0 = r.sum(0); S12 = r.T @ torch.cat([x, x2], 1)
        d = x.shape[1]; S1, S2 = S12[:, :d], S12[:, d:]
        mu = t["gmu"]; sw = torch.sqrt(t["gw"])[:, None]
        gm = (S1 - S0[:, None] * mu) * t["isd"] / (T * sw)
        gs = ((S2 - 2 * mu * S1 + S0[:, None] * mu * mu) * t["iv"] - S0[:, None]) / (T * np.sqrt(2.0) * sw)
        v = torch.cat([gm.ravel(), gs.ravel()])
        v = torch.sign(v) * torch.sqrt(torch.abs(v))
        return (v / (torch.linalg.norm(v) + 1e-12)).numpy()

    def to(self, dev):
        """torch copies of the tables on a device, for encode_t."""
        self.dev = dev
        self.T = {k: torch.from_numpy(np.ascontiguousarray(getattr(self, k), np.float32)).to(dev)
                  for k in ("mu", "W", "A", "B", "c", "gmu", "iv", "isd", "gw")}
        return self

    def encode_t(self, D, xy):
        """Same as encode() but on torch tensors on self.dev. D: (T, raw dim), xy: (T, 2)."""
        t = self.T
        x = torch.cat([(D - t["mu"]) @ t["W"], self.xyw * xy], 1)
        T = len(x)
        x2 = x * x
        lp = torch.addmm(x @ t["B"] + t["c"], x2, t["A"], alpha=-0.5)
        r = torch.softmax(lp, 1)
        r = r * (r >= 1e-4)
        S0 = r.sum(0); S12 = r.T @ torch.cat([x, x2], 1)
        d = x.shape[1]; S1, S2 = S12[:, :d], S12[:, d:]
        mu = t["gmu"]; sw = torch.sqrt(t["gw"])[:, None]
        gm = (S1 - S0[:, None] * mu) * t["isd"] / (T * sw)
        gs = ((S2 - 2 * mu * S1 + S0[:, None] * mu * mu) * t["iv"] - S0[:, None]) / (T * math.sqrt(2.0) * sw)
        v = torch.cat([gm.reshape(-1), gs.reshape(-1)])
        v = torch.sign(v) * torch.sqrt(torch.abs(v))
        return v / (torch.linalg.norm(v) + 1e-12)

    def encode_b(self, D, xy):
        """Batched encode_t. D: (B, T, raw dim) on self.dev, xy: (T, 2). Returns (B, dim)."""
        t = self.T
        B, T, _ = D.shape
        x = torch.cat([(D - t["mu"]) @ t["W"], (self.xyw * xy).expand(B, T, 2)], 2)
        x2 = x * x
        lp = x @ t["B"] + t["c"] - 0.5 * (x2 @ t["A"])
        r = torch.softmax(lp, 2)
        r = r * (r >= 1e-4)
        S0 = r.sum(1)                                            # B, K
        S12 = torch.bmm(r.transpose(1, 2), torch.cat([x, x2], 2))  # B, K, 2d
        d = x.shape[2]; S1, S2 = S12[..., :d], S12[..., d:]
        mu = t["gmu"]; sw = torch.sqrt(t["gw"])[:, None]
        gm = (S1 - S0[..., None] * mu) * t["isd"] / (T * sw)
        gs = ((S2 - 2 * mu * S1 + S0[..., None] * mu * mu) * t["iv"] - S0[..., None]) / (T * math.sqrt(2.0) * sw)
        v = torch.cat([gm.reshape(B, -1), gs.reshape(B, -1)], 1)
        v = torch.sign(v) * torch.sqrt(torch.abs(v))
        return v / (torch.linalg.norm(v, dim=1, keepdim=True) + 1e-12)

    def save(self, path):
        np.savez(path, mu=self.mu, W=self.W, gw=self.gw, gmu=self.gmu, gvar=self.gvar, xyw=self.xyw)

    @staticmethod
    def load(path):
        d = np.load(path)
        return FV(d["mu"], d["W"], d["gw"], d["gmu"], d["gvar"], float(d["xyw"]))
