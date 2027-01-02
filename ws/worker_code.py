"""Code worker: penlogic-code (parts/code, live) writes a function from examples; run() executes it
in the same sandbox style (isolated interpreter, no network, CPU and memory limits)."""
import ast, json, os, subprocess, sys, tempfile, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partdirs as _parts  # noqa: E402  (ws/partdirs.py: live part folders in the unified tree)
CODE = _parts.path("code")          # parts/code (live penlogic-code)
FILES = ["solve.py", "synth.py", "tasks.py", "retrieve.py", "prior.py", "recur.py", "sandbox.py", "checks.py"]
sys.path.insert(0, CODE)
os.chdir(CODE)

import solve, prior, retrieve, tasks, sandbox  # noqa: E402

frozen = _parts.version("code")   # unified commit of parts/code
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


_R6 = []


def write6(examples, description, name="f", budget=10.0):
    """code-freeze-6's full pipeline (candidates, ranker, verifier, calibrated refusal at P(right) 2/3), as in
    parts/code/run_eval2.py --round6; the tables load on the first call. {'code', 'p_right', 'refused', 'source'}"""
    import run_eval2, solve2, tasks as T
    if not _R6:
        run_eval2._init({"round6": True, "budget": budget, "sketch": 4})
        _R6.append(True)
    exs = [T.Example(tuple(args), out) for args, out in examples]
    arity = len(exs[0].args)
    params = [f"arg{i}" for i in range(arity)]
    t = T.Task(bench="mbpp", task_id="chat", split="chat", prompt=description, name=name, params=params,
               annotations={p: None for p in params}, returns=None, description=description, examples=exs, hidden={})
    cands = solve2.all_candidates(t, budget=budget, prior=run_eval2._PRIOR, retriever=run_eval2._RETR, sketch_budget=4)
    cands.sort(key=lambda c: c["code"])
    best, scored = solve2.choose(t, cands)
    if best is None:
        return {"code": None, "refused": True, "n": len(scored)}
    p = solve2.p_right(t, [best] + [c for c in scored if c is not best])
    thr = (solve2.abstain_model() or {}).get("__threshold", 2 / 3)
    return {"code": best["code"], "p_right": p, "refused": p is not None and p < thr, "source": best["source"],
            "n": len(scored)}


def main():
    print(json.dumps({"ready": True, "frozen": frozen}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        try:
            m = req.pop("method")
            out = {"write": write, "run": run, "write6": write6}[m](**req)
        except (Exception, MemoryError) as e:
            out = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
