"""QA worker: nonneural-qa's retrieve, score and cite pipeline (tag qa-freeze-5 (d83207a), pinned in ws/ext/qa by
ws/pin_ext.sh), through its own workspace adapter. Every answer carries a citation; refused = "I don't know"."""
import os, runpy, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ext", "qa")
if not os.path.exists(os.path.join(ROOT, "COMMIT")):
    ROOT = "/home/trevor/Projects/Research/nonneural-qa"
sys.path.insert(0, ROOT)
runpy.run_module("nnqa.workspace_adapter", run_name="__main__")
