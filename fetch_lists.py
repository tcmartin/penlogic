"""Download a pinned copy of BIG-bench List Functions, without redistributing it."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, sys, subprocess

REV = "092b196c1f8f14a54bbc62f24759d43bde46dd3b"
BASE = f"https://raw.githubusercontent.com/google/BIG-bench/{REV}/bigbench/benchmark_tasks/list_functions"


def fetch(i):
    name = f"c{i:03d}"
    dest = root / (name + ".json")
    if dest.exists():
        return
    link = f"{BASE}/{name}/task.json"
    proc = subprocess.run(
        ["curl", "-fsSL", "--max-time", "15", "--retry", "1", link], capture_output=True
    )
    data = (
        proc.stdout
        if not proc.returncode
        else subprocess.check_output(
            [
                "gh",
                "api",
                "-H",
                "Accept: application/vnd.github.raw+json",
                f"repos/google/BIG-bench/contents/bigbench/benchmark_tasks/list_functions/{name}/task.json?ref={REV}",
            ],
            timeout=20,
        )
    )
    assert json.loads(data)["name"] == name
    dest.write_bytes(data)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(fetch, range(1, 251)))
    assert len(list(root.glob("c???.json"))) == 250
    print("250 files present")
