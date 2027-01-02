"""Dev runs on the earlier blind sets (rounds 2-4, all dev now), recording every candidate's features so the
confidence rule (description-length margin, agreement penalty, thresholds) can be tuned offline.

  python -m bench.dev_rounds run OUT.jsonl [per_family] [first_index]
  python -m bench.dev_rounds tune OUT.jsonl
"""
import os, sys, json, time, math, signal, collections, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BLIND = "/home/trevor/Projects/Research/nonneural-icl-blind"


class Slow(BaseException):
    pass


def tasks(per, first, rounds=(2, 3, 4)):
    out = []
    for r in rounds:
        fam = collections.defaultdict(list)
        for l in open(f"{BLIND}/round{r}/tasks.jsonl"):
            t = json.loads(l); fam[t["family"]].append(t)
        for f, ts in fam.items():
            for t in ts[first:first + per]:
                t["id"] = f"r{r}-{t['id']}"; t["round"] = r
                out.append(t)
    return out


def norm(v):
    from icl.compose import freeze
    v = freeze(v)
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return v


def run(out, per=2, first=10):
    from icl import api
    from icl.compose import freeze
    api.word_solver()
    T = tasks(per, first)
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out)}
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(Slow()))
    with open(out, "a") as fo:
        for t in T:
            if t["id"] in done:
                continue
            gold = norm(t["answer"])
            rec = {"id": t["id"], "round": t["round"], "skill": t["skill"], "family": t["family"]}
            t0 = time.time()
            signal.alarm(55)
            try:
                if not t["examples"]:
                    r = api.solve([], t["query"])
                    rec.update(kind="sequence", ok=norm(r.answer) == gold if r.answer is not None else None, conf=r.confidence)
                else:
                    ex = t["examples"]
                    words_in = all(isinstance(x, str) for x, _ in ex) and isinstance(t["query"], str)
                    S = api.compose_solver(3, words=words_in)
                    S.mdl = "v2"; S.mdl_margin = -99.0; S.agree_penalty = 1.0  # neutral: tuned offline
                    c = S.solve(ex, t["query"])
                    rec["cands"] = [{k: (v if k != "answer" else None) for k, v in f.items()} | {"ok": norm(f["answer"]) == gold}
                                    for f in c.features]
                    if words_in:
                        w = api.word_solver().solve([tuple(e) for e in ex], t["query"])
                        rec["word"] = {"ok": (w.answer == gold) if w.answer is not None else None, "conf": w.confidence, "kind": w.kind}
            except Slow:
                rec["timeout"] = True
            except Exception as e:
                rec["error"] = str(e)[:100]
            finally:
                signal.alarm(0)
            rec["secs"] = round(time.time() - t0, 1)
            fo.write(json.dumps(rec, default=str) + "\n"); fo.flush()


def decide(rec, P):
    """Outcome of one task under parameters P: True right, False wrong, None refused."""
    if rec.get("kind") == "sequence":
        return rec["ok"] if rec.get("conf", 0) >= 0.6 else None
    best = None
    for f in rec.get("cands", []):
        conf = (f["h"] + 1) / (f["t"] + 2)
        conf *= 1 / (1 + math.exp(-(f["db"] - f["pb2"] - P["margin"]) / P["scale"]))
        if (f["depth"] >= 3 or f["mined"]) and f["nroutes"] < 2:
            conf *= P["agree"]
        key = conf - f["cost"]
        if best is None or key > best[0]:
            best = (key, conf, f)
    comp = None
    if best:
        _, conf, f = best
        thr = P["t_compose"] if f["kind"] in ("compose", "compose+learn", "learn+compose") else (P["t_learn"] if f["kind"] == "learn" else P["t_rec"])
        comp = (conf, f["ok"], conf >= thr)
    w = rec.get("word")
    if w and w["ok"] is not None and (comp is None or w["conf"] >= comp[0]):
        thr = 0.43 if w["kind"] == "learn" else 0.0
        return w["ok"] if w["conf"] >= thr else None
    if comp is None or not comp[2]:
        return None
    return comp[1]


def score(rows, P):
    out = [decide(r, P) for r in rows]
    right = sum(o is True for o in out); wrong = sum(o is False for o in out)
    return right - 2 * wrong, right, wrong


def tune(path):
    rows = [json.loads(l) for l in open(path)]
    grid = dict(margin=[-6, -3, 0, 2, 4, 6, 8], scale=[2, 3, 5], agree=[0.3, 0.5, 0.7, 1.0], t_compose=[0.3, 0.4, 0.5, 0.6],
                t_learn=[0.3, 0.43, 0.55], t_rec=[0.0, 0.3, 0.5])
    keys = list(grid)
    # tune on rounds 2-3, check on round 4 (the hardest, closest to a fresh round)
    tr = [r for r in rows if r["round"] in (2, 3)]; ck = [r for r in rows if r["round"] == 4]
    best = None
    for vals in itertools.product(*grid.values()):
        P = dict(zip(keys, vals))
        s = score(tr, P)
        if best is None or s[0] > best[0][0]:
            best = (s, P)
    s, P = best
    base = dict(margin=-99, scale=3, agree=1.0, t_compose=0.4, t_learn=0.43, t_rec=0.0)
    print("tuned on rounds 2-3:", P)
    for name, rr in (("rounds 2-3", tr), ("round 4 (check)", ck)):
        for lab, PP in (("no v2 rule", base), ("tuned", P)):
            sc, r_, w_ = score(rr, PP)
            n = len(rr)
            print(f"  {name:16s} {lab:10s} n={n} right {100 * r_ / n:5.1f}% wrong {100 * w_ / n:5.1f}% weighted {100 * sc / n:6.1f}")
    json.dump(P, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "conf_rule.json"), "w"))
    return P


def run6(out, per=2, first=12):
    """Round 6: also the representation-fit route, and which candidates agree with it."""
    from icl import api
    from icl.repfit import fit_any
    api.word_solver()
    T = tasks(per, first, rounds=(2, 3, 4, 5))
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out)}
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(Slow()))
    with open(out, "a") as fo:
        for t in T:
            if t["id"] in done:
                continue
            gold = norm(t["answer"])
            rec = {"id": t["id"], "round": t["round"], "skill": t["skill"], "family": t["family"]}
            t0 = time.time()
            signal.alarm(80)
            try:
                if not t["examples"]:
                    r = api.solve([], t["query"])
                    rec.update(kind="sequence", ok=norm(r.answer) == gold if r.answer is not None else None, conf=r.confidence, program=r.program)
                else:
                    ex = t["examples"]
                    words_in = all(isinstance(x, str) for x, _ in ex) and isinstance(t["query"], str)
                    S = api.compose_solver(3, words=words_in)
                    c = S.solve(ex, t["query"])
                    ra, ri = (None, {}) if words_in else fit_any(ex, t["query"])
                    rec["rep"] = {"ok": (norm(ra) == gold) if ra is not None else None, "conf": ri.get("confidence", 0.0), "route": ri.get("route")}
                    rec["cands"] = [{k: (v if k != "answer" else None) for k, v in f.items()} |
                                    {"ok": norm(f["answer"]) == gold, "agree_rep": ra is not None and norm(f["answer"]) == ra} for f in c.features]
                    if words_in:
                        w = api.word_solver().solve([tuple(e) for e in ex], t["query"])
                        rec["word"] = {"ok": (w.answer == gold) if w.answer is not None else None, "conf": w.confidence, "kind": w.kind,
                                       "method": w.method}
            except Slow:
                rec["timeout"] = True
            except Exception as e:
                rec["error"] = str(e)[:100]
            finally:
                signal.alarm(0)
            rec["secs"] = round(time.time() - t0, 1)
            fo.write(json.dumps(rec, default=str) + "\n"); fo.flush()


if __name__ == "__main__":
    if sys.argv[1] == "run6":
        run6(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2, int(sys.argv[4]) if len(sys.argv) > 4 else 12)
        sys.exit(0)
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2, int(sys.argv[4]) if len(sys.argv) > 4 else 10)
    else:
        tune(sys.argv[2])
