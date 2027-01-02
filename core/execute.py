"""Run a Python snippet and return what it prints (the 'what does this print' operation).

Sandbox as in parts/code/sandbox.py: isolated interpreter (-I), fresh temp dir, no network (unshare -rn when
available), CPU, memory and file-size limits, wall timeout. Snippets that read input, files, the clock or random
numbers are refused: their output isn't determined by the code.
"""
import os, re, resource, shutil, subprocess, tempfile

PY = "/usr/bin/python3.12" if os.path.exists("/usr/bin/python3.12") else "/usr/bin/python3"
NONDET = re.compile(r"\binput\s*\(|\bopen\s*\(|\bimport\s+(?:os|sys|subprocess|socket|random|time|datetime|secrets|uuid|shutil|pathlib)\b|"
                    r"\bfrom\s+(?:os|sys|subprocess|socket|random|time|datetime|secrets|uuid|shutil|pathlib)\b|__import__|\beval\s*\(|\bexec\s*\(|\bid\s*\(|\bhash\s*\(")


def _limits():
    os.nice(10)
    resource.setrlimit(resource.RLIMIT_CPU, (5, 6))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    os.setsid()


def run(code, timeout=8.0):
    """{'ok': bool, 'stdout': str, 'error': str}"""
    if NONDET.search(code):
        return {"ok": False, "stdout": "", "error": "nondeterministic or system access"}
    with tempfile.TemporaryDirectory(prefix="plc-run-") as d:
        path = os.path.join(d, "snippet.py")
        with open(path, "w") as fh:
            fh.write(code)
        cmd = [PY, "-I", path]
        if shutil.which("unshare"):
            cmd = ["unshare", "-rn"] + cmd
        try:
            p = subprocess.run(cmd, cwd=d, env={"PATH": "/usr/bin:/bin", "HOME": d, "PYTHONHASHSEED": "0"},
                               capture_output=True, text=True, timeout=timeout, preexec_fn=_limits)
        except subprocess.TimeoutExpired:
            return {"ok": False, "stdout": "", "error": "timeout"}
        if p.returncode != 0:
            return {"ok": False, "stdout": p.stdout[-2000:], "error": (p.stderr or "")[-300:]}
        return {"ok": True, "stdout": p.stdout[-4000:], "error": ""}
