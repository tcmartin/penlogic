"""Maths steps as operations searched by beam (parts/math/gsm2, round 11): the learned step model proposes
programs over the problem's quantities (a, b, op), and the program reranker (with perturbation-plausibility
features) turns the finished beam into a distribution over answers. Runs on parts/math/.venv.

    {"method": "solve", "question": "..."} -> {"answers": [[p, value, steps], ...], "nq": n}
"""
import json, os, random, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import partdirs as _parts  # noqa: E402
MATH = _parts.path("math")
os.chdir(MATH)
sys.path.insert(0, os.path.join(MATH, "gsm2"))
import stepper as SP  # noqa: E402
import rerank as RK  # noqa: E402

M = SP.Model.load(os.path.join(MATH, "gsm2", "weights", "s11_full.json.gz"))
R = RK.RR.load(os.path.join(MATH, "gsm2", "weights", "rr11pm.json.gz"))


def solve(question, beam=24, expand=10, top=5):
    P = SP.make_problem(question)
    fin = SP.beam(M, P, B=beam, expand=expand)
    fin.sort(key=lambda F: -F.logp)
    rnd = random.Random(11)
    cands = []
    for F in fin[:60]:
        steps = [tuple(s) for s in F.steps]
        cands.append({"v": str(F.items[-1].val), "lp": F.logp, "t": F.t, "steps": [list(s) for s in steps],
                      "f": RK.prog_feats(P, F) + RK.perturb_feats(P, steps, rnd)})
    ranked = RK.rank(R, cands)
    out = []
    for p, v, c in ranked[:top]:
        val = int(v) if v.denominator == 1 else float(v)
        out.append([float(p), val, c["steps"]])
    return {"answers": out, "nq": P["nq"], "n": len(cands)}


def main():
    print(json.dumps({"ready": True, "commit": _parts.version("math")}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        try:
            m = req.pop("method")
            out = {"solve": solve}[m](**req)
        except (Exception, MemoryError) as e:
            out = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
