"""Continual-learning worker (nonneural-continual, tag continual-freeze-4, pinned in ws/ext/continual by
ws/pin_ext.sh): the ICL protocol (solve, next) plus episode, guard, sleep, commit, version, in library mode.
Its state (episode store, library versions) lives in /srv/ai/data/ws-continual-state. Sleep and commit are run
offline, never inside a request (WORKSPACE-PATCH.md)."""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import partdirs as _parts  # noqa: E402  (ws/partdirs.py: live part folders in the unified tree)
ROOT = _parts.path("continual")     # parts/continual (live nonneural-continual)
os.environ.setdefault("ICL_PATH", _parts.path("icl"))   # the continual engine drives the live ICL part, not a vendored copy
STATE = os.environ.get("WS_CONTINUAL_STATE", "/srv/ai/data/ws-continual-state")
os.makedirs(STATE, exist_ok=True)
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.argv = ["continual.worker", STATE, "--mode", "library"] + (["--readonly"] if os.environ.get("WS_CONTINUAL_READONLY") else [])
runpy.run_module("continual.worker", run_name="__main__")
