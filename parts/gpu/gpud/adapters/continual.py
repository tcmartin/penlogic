"""GPU scatter statistics and adapter for nonneural-continual (continual/weights.py).

    import gpud.adapters.continual as gc
    gc.install()          # continual.weights.Scatter -> GpuScatter (CategoryLearner picks it up)

GpuScatter has Scatter's interface (update, adapter, Sw, Sb, nw, nb). update() only records the episode; the
statistics are computed on the GPU, all pending episodes in one batched linalg.scatter call, the first time Sw
or Sb is read (adapter(), copy(), save()). adapter() runs linalg.adapter. Results equal Scatter's to rounding
(relative error <= 1e-13 measured). If the service can't take the job in time, the agent's own Scatter code runs
instead (logged). Pickles as the agent's own Scatter, so saved states don't depend on gpud.
"""
import numpy as np

from ..client import GPU

_gpu = None
_orig = None


def gpu():
    global _gpu
    if _gpu is None:
        _gpu = GPU("continual", wait=0.0, timeout=120.0)
    return _gpu


class GpuScatter:
    _Sw = None
    _Sb = None
    nw = 0
    nb = 0

    def __init__(self, d):
        self._Sw = np.zeros((d, d))
        self._Sb = np.zeros((d, d))
        self.nw = 0
        self.nb = 0
        self._pending = []

    # ---------------------------------------------------------------- recording (cheap, on the host)
    def update(self, X, labels):
        X = np.asarray(X, float)
        labels = np.asarray(labels)
        if not hasattr(self, "_pending"):
            self._pending = []
        self._pending.append((X, labels))
        cls, cnt = np.unique(labels, return_counts=True)
        self.nw += int(np.sum(cnt[cnt >= 2] - 1))
        self.nb += len(cls) * (len(cls) - 1) // 2
        return self

    def _flush(self):
        pend = getattr(self, "_pending", None)
        if not pend:
            return
        self._pending = []
        X = np.concatenate([x for x, _ in pend])
        labels = np.concatenate([l for _, l in pend])
        groups = np.concatenate([np.full(len(l), i) for i, (_, l) in enumerate(pend)])

        def cpu(p, X_, labels_, groups_):            # the agent's own code, episode by episode
            sc = _orig(X_.shape[1])
            for x, l in pend:
                _orig.update(sc, x, l)
            return sc.Sw, sc.Sb
        Sw, Sb = gpu().call("linalg.scatter", X, labels, groups, cpu=cpu)
        self._Sw = self._Sw + Sw
        self._Sb = self._Sb + Sb

    @property
    def Sw(self):
        self._flush()
        return self._Sw

    @Sw.setter
    def Sw(self, v):
        self._flush()
        self._Sw = v

    @property
    def Sb(self):
        self._flush()
        return self._Sb

    @Sb.setter
    def Sb(self, v):
        self._flush()
        self._Sb = v

    def adapter(self, r=32, shrink=0.5):
        if self.nw == 0 or self.nb == 0:
            return None

        def cpu(p, Sw, Sb):
            sc = _orig.__new__(_orig)
            sc.Sw, sc.Sb, sc.nw, sc.nb = Sw, Sb, self.nw, self.nb
            return _orig.adapter(sc, r, shrink)
        W, e2 = gpu().call("linalg.adapter", self.Sw, self.Sb, nw=self.nw, nb=self.nb, r=r, shrink=shrink, cpu=cpu)
        return W, e2

    # Pickled under the agent's own name (continual.weights.Scatter) with the agent's own state layout, so a saved
    # state loads as the agent's Scatter when gpud isn't installed, and as GpuScatter when it is.
    def __getstate__(self):
        return {"Sw": self.Sw, "Sb": self.Sb, "nw": self.nw, "nb": self.nb}

    def __setstate__(self, st):
        self._Sw, self._Sb, self.nw, self.nb = st["Sw"], st["Sb"], st["nw"], st["nb"]
        self._pending = []


GpuScatter.__module__ = "continual.weights"
GpuScatter.__qualname__ = "Scatter"


def install():
    """Hook: continual.weights.Scatter becomes GpuScatter. Call once, before building learners."""
    global _orig
    import continual.weights as W
    if W.Scatter is not GpuScatter:
        _orig = W.Scatter
        W.Scatter = GpuScatter
    return W


def uninstall():
    import continual.weights as W
    if _orig is not None:
        W.Scatter = _orig
