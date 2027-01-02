"""Verifier-based ranking of candidate programs.

For one task and its candidate pool:
  1. generate typed inputs (verify.make_inputs),
  2. run all candidates on them in one sandbox process,
  3. measure each candidate's property profile and compare it with what the
     description predicts (specs.SpecModel): a log-likelihood ratio,
  4. cluster candidates by behaviour (AlphaCode-style),
  5. score with a linear model over these features (weights learned by
     rank_fit.py from training pools, where hidden tests give the labels).

`behaviour_record` is the expensive part and is cached by rank_fit.py.
"""
import math
import re

import smt
import verify

USE_SMT = True
USE_ICL = True
SMT_PROPS = ("nonneg", "monotone", "gt0", "ge0", "le0")
SMT_STATS = {"checked": 0, "refuted": 0}

SOURCES = ["search", "search-drop1", "recurrence", "retrieval-corpus", "retrieval-template1",
           "retrieval-template2", "retrieval-library", "retrieval-stdlib", "retrieval-unchecked", "sketch",
           "mined", "mined-const", "mined-swap", "mined-splice", "learned", "conala", "adapt"]


def src_kind(s):
    if s.startswith("sketch"):
        return "sketch"
    if s == "search2":
        return "search"
    return s if s in SOURCES else "other"


def origin(c):
    s = c["source"]
    if s.startswith("search") or s.startswith("sketch"):
        return (s.split("-")[0], c.get("expr"))
    return (s.split("-")[0], c.get("ref") or c.get("expr"))


def behaviour_record(task, cands, n_inputs=36, seed=0):
    """Outputs of every candidate on generated inputs (sandboxed)."""
    if not task.examples:
        return None
    inputs = verify.make_inputs(task.examples, n=n_inputs, seed=seed)
    codes = [c["code"] for c in cands]
    prefix = ""
    if task.bench == "humaneval":
        # HumanEval candidates already include the prompt (helpers and imports)
        prefix = ""
    res = verify.run_behaviour(task.name, codes, inputs, idem=True, prefix=prefix,
                               total=min(90, 5 + 0.6 * len(codes)))
    return {"inputs": [repr(a) for a in inputs.args], "pairs": inputs.pairs, "nbase": inputs.nbase,
            "outs": [r[0] for r in res], "again": [r[1] for r in res]}


def _inputs_from(rec):
    import ast
    args = []
    for s in rec["inputs"]:
        try:
            args.append(eval(s, dict(verify.SAFE)))
        except Exception:
            args.append(())
    return verify.Inputs(args, [tuple(p) for p in rec["pairs"]], rec["nbase"])


def features(task, cands, beh, spec_pred):
    """Per-candidate feature dicts."""
    n = len(cands)
    if beh is None:
        return [_static(task, c) for c in cands]
    inputs = _inputs_from(beh)
    ex_t = verify.tsig(task.examples[0].out)
    bool_task = all(isinstance(e.out, bool) for e in task.examples)
    profs, sigs, errs = [], [], []
    for i in range(n):
        outs = beh["outs"][i] if i < len(beh["outs"]) else ["!LOAD"]
        again = beh["again"][i] if i < len(beh["again"]) else None
        if outs == ["!LOAD"]:
            profs.append(None)
            sigs.append(None)
            errs.append(1.0)
            continue
        prof = verify.profile(inputs, outs, again, ex_out=ex_t)
        profs.append(prof)
        a, v = prof["_err"]
        errs.append(v / max(1, a))
        # signature over non-example inputs (all candidates agree on the examples)
        sg = verify.norm_sig(outs[len(task.examples):])
        sigs.append(None if all(x.startswith("!") for x in sg) else sg)
    keys = [origin(c) for c in cands]
    cl = verify.clusters(sigs, keys)
    norig = max(1, len(set(keys)))
    min_err = min(errs) if errs else 0
    sizes = sorted({(cid, k) for cid, k in cl if cid >= 0}, key=lambda t: -t[1])
    top_size = sizes[0][1] if sizes else 0
    second = sizes[1][1] if len(sizes) > 1 else 0
    icl2 = None
    import os as _os
    if _os.environ.get("PLC_ICL_LIB"):
        import icl_fit
        icl2 = icl_fit.oracle(task, [tuple(a) for a in inputs.args[len(task.examples):inputs.nbase]])
    icl = None
    if USE_ICL:
        import icl_fit
        icl = icl_fit.predictions(task, [tuple(a) for a in inputs.args[len(task.examples):inputs.nbase]])
    smt_ok = USE_SMT and smt.z3 is not None and task.params and all(
        type(a) is int for e in task.examples for a in e.args) and all(type(e.out) is int for e in task.examples)
    nonneg_args = all(a >= 0 for e in task.examples for a in e.args) if smt_ok else True
    out = []
    for i, c in enumerate(cands):
        f = _static(task, c)
        prof = profs[i]
        if prof is None:
            f["loadfail"] = 1
            out.append(f)
            continue
        pa, pv = prof.get("_pos", (0, 0))
        if pa >= 3:
            f["pos_sens"] = pv / pa  # share of one-element changes that change the output
        f["err"] = errs[i]
        f["err_excess"] = errs[i] - min_err
        f["all_err"] = 1 if errs[i] >= 0.999 else 0
        f["const"] = 1 if verify.holds(prof, "nonconst") is False else 0
        f["bool_const"] = 1 if bool_task and verify.holds(prof, "bool_both") is False else 0
        ta, tv = prof.get("type", (0, 0))
        f["type_bad"] = tv / ta if ta else 0
        llr, nconf, nsat = 0.0, 0, 0
        base = spec_pred.get("__base", {})
        for p, q in spec_pred.items():
            if p == "__base":
                continue
            h = verify.holds(prof, p)
            if h is None:
                continue
            q = min(0.98, max(0.02, q))
            b = min(0.98, max(0.02, base.get(p, 0.5)))
            # evidence relative to the property's base rate: properties that almost every
            # program has (or lacks) whatever the words say add nothing
            if h:
                llr += math.log(q / b)
                if q >= 0.7:
                    nsat += 1
            else:
                llr += math.log((1 - q) / (1 - b))
                if q >= 0.85:
                    nconf += 1
        f["spec_llr"] = llr
        f["spec_conf_viol"] = nconf
        f["spec_conf_sat"] = nsat
        if smt_ok and c["source"].startswith("search") and c.get("expr"):
            nv = npv = 0
            for p in SMT_PROPS:
                q = spec_pred.get(p, 0)
                if not isinstance(q, float):
                    continue
                if q < 0.6 or verify.holds(prof, p) is False:
                    continue
                r = smt.refute(c["expr"], task.params, p, nonneg=nonneg_args)
                if isinstance(r, dict):
                    nv += 1
                elif r == "holds":
                    npv += 1
            f["smt_viol"] = nv
            f["smt_proved"] = npv
            SMT_STATS["checked"] += 1
            SMT_STATS["refuted"] += nv > 0
        if icl is not None:
            preds = icl[0]
            outs = beh["outs"][i]
            agree = tot = 0
            for k_in in range(len(task.examples), min(inputs.nbase, len(outs))):
                key = repr(tuple(inputs.args[k_in]))
                if key not in preds or outs[k_in].startswith("!"):
                    continue
                y = verify.parse(outs[k_in])
                if type(y) not in (int, float):
                    continue
                tot += 1
                try:
                    agree += abs(y - preds[key]) <= 1e-6 * max(1.0, abs(y)) + 1e-9
                except OverflowError:
                    pass
            if tot:
                f["icl_agree"] = agree / tot
        if icl2:
            outs = beh["outs"][i]
            ok = 0
            for k_in in range(len(task.examples), min(inputs.nbase, len(outs))):
                key = repr(tuple(inputs.args[k_in]))
                if key in icl2:
                    ok += (not outs[k_in].startswith("!")) and verify.parse(outs[k_in]) == icl2[key]
            f["icl_oracle"] = 1.0 if ok == len(icl2) else 0.0
        cid, k = cl[i]
        f["clu_log"] = math.log(1 + k)
        f["clu_share"] = k / norig
        f["clu_top"] = 1 if k == top_size and k > second else 0
        f["clu_tie"] = 1 if k == top_size and k == second else 0
        out.append(f)
    return out


def _static(task, c):
    f = {"b_" + src_kind(c["source"]): 1.0}
    if c.get("sim") is not None:
        f["sim"] = float(c["sim"])
    if c["source"].startswith(("search", "sketch")) and c.get("cost") is not None:
        f["cost_" + ("sketch" if c["source"].startswith("sketch") else "search")] = float(c["cost"])
    if c["source"] == "recurrence":
        f["cost_rec"] = float(c.get("cost") or 0)
    f["old_score"] = float(c.get("score") or 0)
    if c.get("edits") is not None:
        # retrieve-and-adapt: the edit chain (fewer edits, more trust)
        f["n_edits"] = float(len(c["edits"]))
        for e in c["edits"]:
            f["ed_" + e.split(":")[0]] = 1.0
    lm = _codelm()
    if lm is not None:
        bpt = c.get("lm_bpt")
        if bpt is None:
            body = c["code"]
            if task.bench == "humaneval" and body.startswith(task.prompt.rstrip()):
                body = "def _f():\n" + body[len(task.prompt.rstrip()):]
            bpt = lm.bits_per_token(body)
        if bpt is not None:
            f["lm_bpt"] = min(12.0, float(bpt))  # naturalness under the code n-gram model
    al = _align()
    if al is not None:
        import prior
        lift = al.lift(c["code"], prior.words(task.description, task.name))
        if lift is not None:
            f["align_lift"] = max(-5.0, min(5.0, lift))  # p(code fragments | description), Model 1
    if c["source"].startswith(("search", "sketch")):
        e = str(c.get("expr") or "")
        # literal subscripts other than [0] / [-1] / [1:] (arg0[2], x[6:]): typical of coincidental fits
        f["const_idx"] = len(re.findall(r"\[(?:-?[2-9]|-?\d\d+)\]|\[(?:-?[2-9]|\d\d+)?:(?:-?[2-9]|\d\d+)?\]", e))
        lits = set(re.findall(r"(?<![\w.\[])\d+(?!\w|\.\d)", e)) - {"0", "1", "2"}
        f["magic"] = len(lits - _desc_numbers(task))
        nums = _desc_numbers(task)
        used = set(re.findall(r"(?<![\w.])\d+(?!\w|\.\d)", str(c.get("expr") or "")))
        if nums:
            f["desc_const_used"] = len(nums & used) / len(nums)
    return f


_LM = []


def _codelm():
    """Code n-gram model (codelm.py) from $PLC_CODELM, or None."""
    if not _LM:
        import os
        import pickle
        p = os.environ.get("PLC_CODELM", "")
        _LM.append(pickle.load(open(p, "rb")) if p and os.path.exists(p) else None)
    return _LM[0]


_AL = []


def _align():
    """IBM Model 1 phrase->fragment table (align.py) from $PLC_ALIGN, or None."""
    if not _AL:
        import os
        import pickle
        p = os.environ.get("PLC_ALIGN", "")
        _AL.append(pickle.load(open(p, "rb")) if p and os.path.exists(p) else None)
    return _AL[0]


_DN = {}


def _desc_numbers(task):
    k = (task.bench, task.task_id)
    if k not in _DN:
        import solve
        txt = solve.strip_examples(task)
        _DN[k] = {n for n in re.findall(r"(?<![\w.])\d+(?!\w|\.\d)", txt) if n not in ("0", "1", "2")}
    return _DN[k]


def score(f, w):
    return sum(w.get(k, 0.0) * v for k, v in f.items())
