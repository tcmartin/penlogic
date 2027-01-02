"""Continual-learning worker (nonneural-continual, tag continual-freeze-4, pinned in ws/ext/continual by
ws/pin_ext.sh): the ICL protocol (solve, next) plus episode, guard, sleep, commit, version, in library mode.
Its state (episode store, library versions) lives in /srv/ai/data/ws-continual-state. Sleep and commit are run
offline, never inside a request (WORKSPACE-PATCH.md)."""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "ext", "continual")
if not os.path.exists(os.path.join(ROOT, "COMMIT")):
    ROOT = "/home/trevor/Projects/Research/nonneural-continual"
STATE = os.environ.get("WS_CONTINUAL_STATE", "/srv/ai/data/ws-continual-state")
os.makedirs(STATE, exist_ok=True)
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.argv = ["continual.worker", STATE, "--mode", "library"] + (["--readonly"] if os.environ.get("WS_CONTINUAL_READONLY") else [])
runpy.run_module("continual.worker", run_name="__main__")
