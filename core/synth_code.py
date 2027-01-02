"""Statement-sequence synthesis (parts/code/stmt9.py) over the learner's refused episodes, as a sleep synthesiser.

Run under parts/code/.venv (Python 3.12), one batch per sleep:
    python core/synth_code.py < episodes.json > candidates.json
episodes.json: [{"examples": [[x, y], ...]}, ...]; output: [[code, ...] per episode]. Each episode is posed as a
one-argument function task with its examples and no description; stmt9's loops, accumulators, dict patterns,
helpers and branches are searched under a CPU budget and checked on the examples in the sandbox. The learner then
decides which programs become library entries (they must solve at least two refused episodes) and its replay
gate decides whether they stay.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "parts", "code")
sys.path.insert(0, CODE)
os.chdir(CODE)


def task_of(examples, description=""):
    import tasks as T
    exs = [T.Example((x,), y) for x, y in examples]
    return T.Task(bench="mbpp", task_id="sleep", split="sleep", prompt=description, name="f", params=["arg0"],
                  annotations={"arg0": None}, returns=None, description=description, examples=exs, hidden={})


def main():
    budget = float(os.environ.get("SYNTH_CODE_BUDGET", "6"))
    import stmt9, prior
    P = prior.Prior.load()
    eps = json.load(sys.stdin)
    out = []
    for ep in eps:
        try:
            cs = stmt9.candidates(task_of(ep["examples"], ep.get("text") or ""), budget, P, nmax=6)
            out.append([c["code"] for c in cs])
        except Exception:
            out.append([])
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
