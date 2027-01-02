"""Where the parts live in the unified tree (parts/<name>, brought in with git subtree; see MAP.md).

Workers import the live part folders directly; there are no pinned copies any more. An environment
override (WS_<NAME>_DIR) still points a worker at another checkout for a one-off comparison.
"""
import os, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTS = os.path.join(ROOT, "parts")


def path(name, env=None):
    return os.environ.get(env or f"WS_{name.upper()}_DIR") or os.path.join(PARTS, name)


def version(name):
    """Short id of the last unified commit that touched parts/<name> (what a worker reports as its version)."""
    try:
        return subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%h", "--", f"parts/{name}"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or "live"
    except Exception:
        return "live"
