"""Calibrator fitted on tune + half of dev-check, scored on the other half (two folds); counts only.
usage: cv6.py STEP_TUNE READ_TUNE STEP_CHECK READ_CHECK"""
import sys, json
sys.path.insert(0, "gsm2")
import decide6 as D
import stepper as SP
D.PASS.update(SP.load_passages(None))
ts, tr, cs, cr = (D.load_many(a) for a in sys.argv[1:5])
ids = sorted(cs)
folds = [ids[0::2], ids[1::2]]
tot = [0, 0, 0]
for f in range(2):
    fit_ids, ev_ids = folds[1 - f], folds[f]
    X, y = [], []
    for S, R, ks in ((ts, tr, list(ts)), (cs, cr, fit_ids)):
        for k in ks:
            s = S.get(k) or {}
            if s.get("pred") is None:
                continue
            X.append(D.feats(s, R.get(k), k)); y.append(1 if D.same(s["pred"], s["gold"]) else 0)
    w = D.fit(X, y)
    ok = {}
    for k in ev_ids:
        ans, how, p = D.decide(cs.get(k, {}), cr.get(k), w, {}, k)
        if ans is not None:
            tot[0] += 1; tot[1] += D.same(ans, cs[k]["gold"])
a, r = tot[0], tot[1]
print("dev-check 2-fold (calibrator on tune + other half): answered %d right %d wrong %d score %d" % (a, r, a - r, r - 2 * (a - r)))
