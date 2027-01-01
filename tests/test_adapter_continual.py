"""GpuScatter against the agent's Scatter inside CategoryLearner-style use.  python -m tests.test_adapter_continual SOCKET"""
import pickle, sys
import numpy as np
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-continual")
import continual.weights as W
from gpud.adapters import continual as gc
from gpud.client import GPU
gc._gpu = GPU("continual-test", socket_path=sys.argv[1], autostart=False, wait=60, fallback=True)
Orig = W.Scatter
gc.install()
rng = np.random.default_rng(1)
d = 300
a, b = Orig(d), W.Scatter(d)
for e in range(200):
    X = rng.standard_normal((10, d)); lab = rng.integers(0, 4, 10)
    a.update(X, lab); b.update(X, lab)
ok = np.allclose(a.Sw, b.Sw, rtol=1e-12, atol=1e-9) and np.allclose(a.Sb, b.Sb, rtol=1e-12, atol=1e-9) and (a.nw, a.nb) == (b.nw, b.nb)
Wa, ea = a.adapter(16); Wb, eb = b.adapter(16)
ok &= np.allclose(np.abs(Wa), np.abs(Wb), rtol=1e-8, atol=1e-10) and np.allclose(ea, eb)
blob = pickle.dumps(b)
c = pickle.loads(blob)                      # installed: comes back as GpuScatter with the same statistics
ok &= np.allclose(c.Sw, a.Sw) and np.allclose(c.Sb, a.Sb) and c.nw == a.nw
gc.uninstall()
c2 = pickle.loads(blob)                     # not installed: the agent's own Scatter
ok &= type(c2) is Orig and np.allclose(c2.Sw, a.Sw)
print("GpuScatter identical to Scatter:", bool(ok), "device:", gc.gpu().last_info.get("device"))
sys.exit(0 if ok else 1)
