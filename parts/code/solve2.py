"""PenLogic-Code, round 2: search + retrieval + statement sketches, then
verification-based selection.

  1. candidates: expression search and retrieval (solve.py, unchanged from
     freeze-1), plus multi-statement sketches (sketch.py);
  2. behaviour: all candidates run on typed generated inputs in the sandbox;
  3. specification: properties a correct program should satisfy, predicted
     from the description (specs.py);
  4. SMT (optional, needs z3): for integer programs, bounded proofs or
     counterexamples of predicted properties (smt.py);
  5. selection: a linear ranker over source, behaviour, property and cluster
     features (weights fitted by rank_fit.py on training pools only);
  6. abstain if nothing passes the examples or the best score is too low.
"""
import json
import os

import rank
import solve
import specs
import verify

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_FILE = os.path.join(HERE, "data", "rank_weights.json")
_W = None
_SM = None
LAST = {}


def weights():
    global _W
    if _W is None:
        _W = json.load(open(WEIGHTS_FILE))
    return _W


def spec_model():
    global _SM
    if _SM is None:
        _SM = specs.SpecModel.load()
    return _SM


_MR = []


def mined_retriever():
    """Retrieval and editing over the mined corpus ($PLC_MINED_INDEX, $PLC_CODELM), or None."""
    if not _MR:
        import os
        p = os.environ.get("PLC_MINED_INDEX", "")
        if p and os.path.exists(p):
            import mined_retrieve
            _MR.append(mined_retrieve.MinedRetriever(p, os.environ.get("PLC_CODELM")))
        else:
            _MR.append(None)
    return _MR[0]


def all_candidates(task, budget=10.0, prior=None, retriever=None, sketch_budget=4.0, nsearch=40):
    import fit
    import rank
    solve.FRESH_PROBES = True  # half of the search's probe inputs drawn fresh (gen.py)
    trust = fit.shape_trust(rank._desc_numbers(task)) if task.examples else None
    cands = solve.candidates(task, budget=budget, prior=prior, retriever=retriever, nsearch=nsearch,
                             trust_maker=trust)
    if os.environ.get("PLC_ADAPT_CORPUS"):
        try:
            import adapt7
            cands += adapt7.candidates(task, exclude_key=f"{task.bench}/{task.task_id}")
        except MemoryError:
            import memwatch
            memwatch.hit("adapt")
        except Exception:
            pass
    if os.environ.get("PLC_CONALA_INDEX"):
        try:
            import conala_retrieve
            cands += conala_retrieve.candidates(task)
        except MemoryError:
            import memwatch
            memwatch.hit("conala")
        except Exception:
            pass
    try:
        import learned_sketch
        cands += learned_sketch.candidates(task, exclude_key=f"{task.bench}/{task.task_id}")
    except MemoryError:
        import memwatch
        memwatch.hit("learned")
    except Exception:
        pass
    mr = mined_retriever()
    if mr is not None:
        try:
            cands += mr.candidates(task)
        except MemoryError:
            import memwatch
            memwatch.hit("mined")
        except Exception:
            pass
    if sketch_budget > 0:
        import sketch
        try:
            cands += sketch.candidates(task, budget=sketch_budget, prior=prior)
        except MemoryError:
            import memwatch
            memwatch.hit("sketch")
        except Exception:
            pass
    if os.environ.get("PLC_STMT9"):
        # round 9: statement-sequence search (stmt9.py), budget in CPU seconds
        try:
            import stmt9
            sc = stmt9.candidates(task, float(os.environ["PLC_STMT9"]), prior)
            src = os.environ.get("PLC_STMT9_SOURCE", "stmt")
            for c in sc:
                c["source"] = src
            cands += sc
        except MemoryError:
            import memwatch
            memwatch.hit("stmt")
        except Exception:
            pass
    seen, out = set(), []
    for c in cands:
        if c["code"] in seen:
            continue
        seen.add(c["code"])
        out.append(c)
    return out


HARD_FLAGS = ("all_err", "const", "bool_const", "loadfail")


def flagged(f):
    """Hard checks a chosen answer should pass (verify.py / rank.py features)."""
    return bool(any(f.get(k) for k in HARD_FLAGS) or f.get("type_bad", 0) > 0 or f.get("err_excess", 0) > 0.2
                or f.get("spec_conf_viol", 0) >= 1 or f.get("smt_viol", 0) >= 1)


def second_pass(task, prior=None, budget=10.0, loo_key=None):
    """More search when the verifier rejects the first answer: always run the higher-order
    phase, and keep searching until a solution fits the confidently predicted properties and
    does not look like a coincidence."""
    import fit
    import rank
    old = solve.HOF_SKIP, solve.FRESH_PROBES
    solve.HOF_SKIP, solve.FRESH_PROBES = 0.0, True
    try:
        pred = spec_model().predict(task, exclude_key=loo_key)
        trust = fit.both(fit.shape_trust(rank._desc_numbers(task)), fit.accept_maker(pred, 0.7))
        cs = solve.candidates(task, budget=budget, prior=prior, retriever=None, nsearch=40, trust_maker=trust)
    finally:
        solve.HOF_SKIP, solve.FRESH_PROBES = old
    for c in cs:
        c["source"] = c["source"].replace("search", "search2", 1) if c["source"] == "search" else c["source"]
    return cs


ABSTAIN_FILE = None   # round 5: refuse when P(right) from abstain.py is below its threshold
_AB = []


def abstain_model():
    if not _AB:
        _AB.append(json.load(open(ABSTAIN_FILE)) if ABSTAIN_FILE and os.path.exists(ABSTAIN_FILE) else None)
    return _AB[0]


def p_right(task, scored, w=None):
    """Calibrated probability that the top of `scored` (sorted by score2) is right, or None."""
    m = abstain_model()
    if m is None or not scored:
        return None
    import abstain
    feats = [c["features2"] for c in scored]
    _, g = abstain.pool_features(feats, scored, w or weights())
    return abstain.prob(m, g)


def choose(task, cands, w=None, sm=None, loo_key=None, gate=False):
    """Rank candidates; return (best or None, scored list). With gate, the best candidate that
    passes the hard checks is chosen when one exists."""
    if not cands:
        return None, []
    w = w or weights()
    sm = sm or spec_model()
    beh = rank.behaviour_record(task, cands) if task.examples else None
    LAST["beh"] = beh
    pred = sm.predict(task, exclude_key=loo_key) if task.examples else {}
    feats = rank.features(task, cands, beh, pred)
    scored = []
    for c, f in zip(cands, feats):
        c = dict(c)
        c["features2"] = f
        c["score2"] = rank.score(f, w)
        scored.append(c)
    scored.sort(key=lambda c: -c["score2"])
    best = scored[0]
    if gate:
        ok = [c for c in scored if not flagged(c["features2"])]
        if ok:
            best = ok[0]
    if best["score2"] < w.get("__min_score", -1e9):
        return None, scored
    return best, scored
