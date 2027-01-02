"""Code worker: penlogic-code (frozen at 177248f) writes a function from examples; run() executes it
in the same sandbox style (isolated interpreter, no network, CPU and memory limits)."""
import ast, json, os, subprocess, sys, tempfile, warnings
warnings.filterwarnings("ignore")
_PIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ext", "code6")   # code-freeze-6 (846b198), ws/pin_ext.sh
CODE = os.environ.get("WS_CODE_DIR") or (_PIN if os.path.exists(os.path.join(_PIN, "COMMIT")) else "/home/trevor/Projects/Research/penlogic-code")
FREEZE = "846b198" if CODE == _PIN else "177248f"
FILES = ["solve.py", "synth.py", "tasks.py", "retrieve.py", "prior.py", "recur.py", "sandbox.py", "checks.py"]
sys.path.insert(0, CODE)
os.chdir(CODE)

import solve, prior, retrieve, tasks, sandbox  # noqa: E402

frozen = subprocess.run(["git", "-C", CODE, "diff", "--quiet", FREEZE, "--"] + FILES).returncode == 0
PRIOR = prior.Prior.load()
RETR = retrieve.Retriever.load()


def write(examples, description, budget=6.0):
    exs = [tasks.Example(tuple(args), out) for args, out in examples]   # args: list of call arguments
    arity = len(exs[0].args)
    params = [f"arg{i}" for i in range(arity)]
    t = tasks.Task(bench="mbpp", task_id="ws", split="dev", prompt=description, name="f", params=params,
                   annotations={p: None for p in params}, returns=None, description=description, examples=exs, hidden={})
    c = solve.solve(t, budget=budget, prior=PRIOR, retriever=RETR)
    if c is None:
        return {"code": None}
    return {"code": c["code"], "source": c["source"], "name": t.name}


def run(code, name, args, timeout=5.0):
    prog = code + f"\n\nprint(repr({name}(*{args!r})))\n"
    with tempfile.TemporaryDirectory(prefix="ws-") as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as fh:
            fh.write(prog)
        cmd = [sandbox.PY, "-I", path]
        if sandbox.HAVE_UNSHARE:
            cmd = ["unshare", "-rn"] + cmd
        try:
            p = subprocess.run(cmd, cwd=d, env={"PATH": "/usr/bin:/bin", "HOME": d}, capture_output=True, text=True,
                               timeout=timeout, preexec_fn=sandbox._limits(int(timeout) + 1))
        except subprocess.TimeoutExpired:
            return {"value": None, "error": "timeout"}
    if p.returncode != 0:
        return {"value": None, "error": p.stderr[-200:]}
    try:
        return {"value": ast.literal_eval(p.stdout.strip().splitlines()[-1])}
    except Exception:
        return {"value": None, "error": "unreadable output"}


def main():
    print(json.dumps({"ready": True, "frozen": frozen}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        try:
            m = req.pop("method")
            out = {"write": write, "run": run}[m](**req)
        except (Exception, MemoryError) as e:
            out = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
