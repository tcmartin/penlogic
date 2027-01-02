"""QA worker: nonneural-qa's retrieve, score and cite pipeline (tag qa-freeze-6 (414447b; was dd72ed1 before the QA repo dropped two unused dataset copies), pinned in ws/ext/qa by
ws/pin_ext.sh), through its own workspace adapter. Every answer carries a citation; refused = "I don't know"."""
import os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partdirs as _parts  # noqa: E402  (ws/partdirs.py: live part folders in the unified tree)
ROOT = _parts.path("qa")            # parts/qa (live nonneural-qa)
sys.path.insert(0, ROOT)
runpy.run_module("nnqa.workspace_adapter", run_name="__main__")
