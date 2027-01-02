"""Time a new process through lesson recovery, classification and exit."""

import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

with tempfile.TemporaryDirectory() as folder:
    cmd = [
        sys.executable,
        "-BS",
        str(Path(sys.argv[1]).resolve() / "src/mini.py"),
        "--history",
        str(Path(folder) / "lesson"),
    ]

    def run(text):
        return subprocess.check_output(
            cmd, input=text + "\n", text=True, cwd=folder, timeout=15
        ).strip()

    print(run("Learn labels: red -> Q; blue -> Q; piano -> L; trumpet -> L"))
    times = []
    for _ in range(25):
        start = time.perf_counter()
        if run("Classify: green") != "Q":
            raise RuntimeError("restore failed")
        times.append((time.perf_counter() - start) * 1000)
    print(
        "25 restarts, median and p95 ms",
        round(statistics.median(times), 2),
        round(sorted(times)[23], 2),
    )
