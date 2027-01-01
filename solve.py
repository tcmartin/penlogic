"""PenLogic-Code solver: prompt -> Python function, with no neural network.

Pipeline:
  1. parse examples from the prompt (tasks.py)
  2. enumerative search over a Python DSL, costs shaped by a word->operation
     prior mined from training code (prior.py)
  3. retrieval of whole functions from indexed code, adapted to the target
     name/arity and filtered by the prompt's examples (retrieve.py)
  4. otherwise abstain
"""
import re
import time

import checks
import recur
import synth

IMPORTS = "import math, collections, statistics, itertools, re, heapq"


def text_constants(text):
    consts = {}
    for m in re.finditer(r"(?<![\w.])-?\d+\.\d+(?![\w.])", text):
        consts[float(m.group())] = 1
    for m in re.finditer(r"(?<![\w.])\d+(?!\w|\.\d)", text):
        v = int(m.group())
        if v <= 10 ** 9:
            consts[v] = 1
    for m in re.finditer(r"'([^'\n]{1,12})'|\"([^\"\n]{1,12})\"", text):
        s = m.group(1) if m.group(1) is not None else m.group(2)
        consts[s] = 2
    return consts


# If the word prior gives a higher-order form (map, filter, count, ...) at least this
# probability, do not stop after the cheap non-HOF phase (None: freeze-1 behaviour).
HOF_SKIP = None
# Draw half of the search's probe inputs fresh from the example types (False: freeze-1).
FRESH_PROBES = False

BASE_CONSTS = {0: 1, 1: 1, 2: 1, -1: 2, 3: 2, 4: 3, 5: 3, 10: 3, 100: 3, 0.5: 3, "": 2, " ": 2}


def strip_examples(task):
    """Description without example lines, so example values do not become constants."""
    if task.bench != "humaneval":
        return task.description
    keep, skip_next = [], False
    for ln in task.description.split("\n"):
        st = ln.strip()
        if skip_next and st and not st.startswith(">>>"):
            skip_next = False
            continue
        skip_next = False
        if st.startswith(">>>"):
            skip_next = True
            continue
        if task.name + "(" in st or re.match(r"(Input|Output|For |Example|=>|->)", st):
            continue
        keep.append(ln)
    return "\n".join(keep)


def constants_for(task, prior_consts=None):
    # constants named in the description go first, so that on equal cost and equal
    # behaviour (observational equivalence) the program using them is the one kept
    tc = text_constants(strip_examples(task))
    c = {k: v for k, v in tc.items()}
    for k, v in BASE_CONSTS.items():
        c[k] = min(c.get(k, 9), v)
    for k, v in (prior_consts or {}).items():
        c[k] = min(c.get(k, 9), v)
    # do not use numbers that appear only inside examples in the docstring?
    # (they do appear in description text for HumanEval; keep but at cost 2)
    return [(k, v) for k, v in c.items() if not isinstance(k, bool)]


def render(task, expr):
    body = f"    {IMPORTS}\n    return {expr}\n"
    if task.bench == "humaneval":
        return task.prompt.rstrip() + "\n" + body
    return f"{IMPORTS}\n\ndef {task.name}({', '.join(task.params)}):\n" + body


def search_examples(task, examples, costs, consts, budget, max_cost=12, hof_costs=None, depth=2, strong=(),
                    probs=None, accept_maker=None, trust_maker=None):
    params = task.params
    nprobe = {1: 4, 2: 3}.get(len(examples), 2)
    probes = checks.probe_args_fresh(examples, nprobe) if FRESH_PROBES else checks.probe_args(examples, nprobe)
    accept = accept_maker([e.args for e in examples] + list(probes)) if accept_maker else None
    trusted = trust_maker([e.args for e in examples] + list(probes)) if trust_maker else None
    contexts = [dict(zip(params, e.args)) for e in examples] + [dict(zip(params, a)) for a in probes]
    n_real = len(examples)
    target = tuple(e.out for e in examples)
    cmps = {e.cmp for e in examples}
    cmp = cmps.pop() if len(cmps) == 1 else "eq"
    deadline = time.process_time() + budget
    variables = [(p, 1) for p in params]
    hc = dict(synth.HOFS)
    if hof_costs:
        hc.update(hof_costs)
    # cheap levels first, so trivial programs never wait for the HOF phase
    s = synth.Search(contexts, variables, consts, costs, target=target, cmp=cmp, n_real=n_real,
                     max_cost=4, deadline=deadline, max_terms=150000)
    s.accept = accept
    s.trusted = trusted
    s.run(stop_on_solution=True, extra_after=2)
    quick = rank_solutions(task, s, s.solutions[:300], strong, probs)
    hof_likely = bool(probs) and HOF_SKIP is not None and any(
        q >= HOF_SKIP for o, q in probs.items() if o.startswith("hof:"))
    if quick and quick[0].miss == 0 and not hof_likely and (trusted is None or trusted(quick[0])):
        return quick, s
    s = synth.Search(contexts, variables, consts, costs, target=target, cmp=cmp, n_real=n_real,
                     max_cost=max_cost, deadline=deadline, max_terms=150000)
    s.accept = accept
    s.trusted = trusted
    synth.add_hofs(s, variables, hc, consts, depth, set(params),
                   sub_time=budget * 0.12, deadline=time.process_time() + budget * 0.35)
    s.run(stop_on_solution=True, extra_after=2)
    full = rank_solutions(task, s, s.solutions[:300], strong, probs)
    seen = {t.expr for t in full}
    merged = full + [t for t in quick if t.expr not in seen]
    merged.sort(key=lambda t: t.rank)
    return merged, s


def rank_solutions(task, s, sols, strong=(), probs=None):
    import prior as _prior
    out = []
    seen = set()
    for t in sols:
        if t.expr in seen:
            continue
        seen.add(t.expr)
        unused = sum(1 for p in task.params if p not in t.uses)
        errs = s.probe_errors(t)
        miss = 0
        feats = _prior.code_features("_ = " + t.expr)[0]
        if strong:
            miss = sum(1 for o in strong if o not in feats)
        unlikely = sum(1 for f in feats if probs.get(f, 0.0) < 0.12) if probs else 0
        t.rank = t.cost + 2 * unused + 0.5 * errs + min(3, miss) + 0.25 * unlikely
        t.miss = miss + unused
        out.append(t)
    out.sort(key=lambda t: t.rank)
    return out


# Selection between sources. Weights were set on the dev split only
# (see select_fit.py); a candidate's score is higher = better.
WEIGHTS = {
    # fitted by select_fit.py on dev dumps results/dev-mbpp-v4.jsonl + results/dev-he-v4.jsonl
    # (dev 78/238 vs 75/238 with the hand-set start); "agree" was fit to -2 but set to 0,
    # since its effect on dev was within one task and a negative sign has no good reason.
    "search_base": 10.0, "search_rank": -1.0, "search_drop": 0.0, "bool_target": 0.0,
    "corpus_base": 6.0, "corpus_sim": 2.0, "template_base": 0.0, "template_sim": 6.0,
    "template_chg": 0.0, "library_base": 6.0, "library_sim": 3.0, "stdlib_base": 0.0, "stdlib_sim": 0.0,
    "unchecked_base": 0.0, "unchecked_sim": 0.0, "min_score": -2.0,
    "recurrence_base": 0.0, "recurrence_cost": 0.0, "n_examples": 0.0, "agree": 0.0,
}


def features(task, c):
    f = {}
    src = c["source"]
    bool_t = bool(task.examples) and all(isinstance(e.out, bool) for e in task.examples)
    if src == "recurrence":
        f["recurrence_base"] = 1
        f["recurrence_cost"] = c["cost"]
        f["n_examples"] = len(task.examples)
        f["bool_target"] = 0
    elif src.startswith("search"):
        f["search_base"] = 1
        f["search_rank"] = c["cost"]
        f["search_drop"] = 1 if src == "search-drop1" else 0
        f["bool_target"] = 1 if bool_t else 0
    else:
        kind = src.split("-", 1)[1]
        if kind.startswith("template"):
            f["template_base"] = 1
            f["template_sim"] = c["sim"]
            f["template_chg"] = int(kind[-1])
        elif kind == "unchecked":
            f["unchecked_base"] = 1
            f["unchecked_sim"] = c["sim"]
        else:
            f[kind + "_base"] = 1
            f[kind + "_sim"] = c["sim"]
        f["bool_target"] = 1 if bool_t else 0
    return f


def score(f, w=None):
    w = w or WEIGHTS
    return sum(w.get(k, 0.0) * v for k, v in f.items())


def agreement(task, cands, nprobe=10):
    """Run every candidate on perturbed copies of the example inputs. A
    candidate's `agree` value is log(1 + number of other candidates, from any
    source, that give identical outputs on all probes)."""
    import json, math, os, subprocess, tempfile
    import sandbox
    for c in cands:
        c["agree"] = 0.0
    if len(cands) < 2 or not task.examples:
        return
    probes = [list(a) for a in checks.probe_args(task.examples, nprobe, seed=7)]
    try:
        job = json.dumps({"cands": [c["code"] for c in cands], "name": task.name, "probes": probes,
                          "total": 6})
    except (TypeError, ValueError):
        return
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory(prefix="plp-") as d:
        cmd = ["unshare", "-rn", sandbox.PY, "-I", os.path.join(here, "probe_run.py")]
        try:
            p = subprocess.run(cmd, input=job, capture_output=True, text=True, cwd=d, timeout=120,
                               preexec_fn=sandbox._limits(20), env={"PATH": "/usr/bin:/bin", "HOME": d})
            out = p.stdout
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
    lines = out.split("@@START@@\n", 1)[-1].split("\n")
    sigs = []
    for c, ln in zip(cands, lines):
        try:
            sigs.append(tuple(json.loads(ln)))
        except Exception:
            sigs.append(None)
    sigs += [None] * (len(cands) - len(sigs))
    groups = {}
    for i, sg in enumerate(sigs):
        if sg is None or "LOADFAIL" in sg or all(x in ("EXC", "TIME") for x in sg):
            continue
        groups.setdefault(sg, []).append(i)
    for sg, idx in groups.items():
        # count distinct sources/refs, not duplicate copies of one function
        keys = {(cands[i]["source"].split("-")[0], cands[i].get("ref", cands[i].get("expr"))) for i in idx}
        for i in idx:
            cands[i]["agree"] = math.log(len(keys))


def candidates(task, budget=20.0, prior=None, retriever=None, nsearch=5, accept_maker=None, trust_maker=None):
    """All candidate programs with selection features."""
    t0 = time.process_time()
    examples = list(task.examples)
    costs, pconsts, hof_costs, strong = ({}, {}, {}, set())
    if prior is not None:
        costs, pconsts, hof_costs, strong = prior.costs_for(task)
    consts = constants_for(task, pconsts)
    cands = []
    if examples:
        probs = getattr(prior, "last_probs", None) if prior is not None else None
        sols, s = search_examples(task, examples, costs, consts, budget * 0.7, hof_costs=hof_costs,
                                  strong=strong, probs=probs, accept_maker=accept_maker,
                                  trust_maker=trust_maker)
        for t in sols[:nsearch]:
            cands.append({"source": "search", "expr": t.expr, "cost": t.rank,
                          "code": render(task, t.expr)})
        # free the search's term bank before retrieval, sketches and checking run in this process
        s = None
        import gc
        gc.collect()
        if not sols and len(examples) >= 3:
            # docstrings sometimes contain a wrong example: allow dropping one
            for drop in range(len(examples)):
                sub = examples[:drop] + examples[drop + 1:]
                rem = budget * 0.7 - (time.process_time() - t0)
                if rem < 1:
                    break
                sols, _ = search_examples(task, sub, costs, consts, min(rem, budget * 0.25),
                                          hof_costs=hof_costs, max_cost=9, strong=strong, probs=probs)
                if sols:
                    t = sols[0]
                    cands.append({"source": "search-drop1", "expr": t.expr, "cost": t.rank,
                                  "code": render(task, t.expr)})
                    break
        for sol in recur.search(examples):
            body = recur.render(task.name, task.params[0], sol)
            code = (task.prompt.rstrip() + "\n" + body if task.bench == "humaneval"
                    else f"def {task.name}({task.params[0]}):\n" + body)
            cands.append({"source": "recurrence", "expr": f"recurrence{sol[1:]}", "cost": sol[0],
                          "code": code})
    if retriever is not None:
        try:
            cands.extend(retriever.candidates(task))
        except MemoryError:
            import memwatch
            memwatch.hit("retrieval")
    if WEIGHTS.get("agree"):
        agreement(task, cands)
    else:
        for c in cands:
            c["agree"] = 0.0
    for c in cands:
        c["features"] = features(task, c)
        c["features"]["agree"] = c["agree"]
        c["score"] = score(c["features"])
    cands.sort(key=lambda c: -c["score"])
    return cands


def solve(task, budget=20.0, prior=None, retriever=None, weights=None):
    """Return the chosen candidate dict, or None (abstain)."""
    cands = candidates(task, budget, prior, retriever)
    if weights:
        for c in cands:
            c["score"] = score(c["features"], weights)
        cands.sort(key=lambda c: -c["score"])
    w = weights or WEIGHTS
    if not cands or cands[0]["score"] < w["min_score"]:
        return None
    return cands[0]
