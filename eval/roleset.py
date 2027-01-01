"""Score frames on the blind role-invariance set. Prints counts only, never text.
usage: roleset.py [dev|test]   (test only once, at a frozen tag)"""
import sys, os, json, collections, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
split = sys.argv[1] if len(sys.argv) > 1 else "dev"
if split == "test" and os.environ.get("NNSTRUCT_TEST") != "1":
    sys.exit("test half: set NNSTRUCT_TEST=1 only at a frozen tag")
from nnstruct import frames as F, signature
PATH = "/home/trevor/Projects/Research/nonneural-structure-blind%s/roleset.jsonl" % (
    {"2": "2", "3": "3", "4": "4"}.get(os.environ.get("BLIND", ""), ""))
rows = [json.loads(l) for l in open(PATH)]
rows = [r for r in rows if r["split"] == split]
TAG = os.environ.get("TAG")
if TAG:
    rows = [r for r in rows if TAG in r["tags"]]
CORE = ("agent", "theme", "recipient", "beneficiary", "source", "goal", "instrument", "location", "time", "amount")


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import norm, match, _words, STOP


def mine(fr):
    if fr is None:
        return {}, {}
    roles = {r: norm(f.get("head")) for r, f in fr["roles"].items() if r in CORE}
    nums = {k.lower(): float(v) for k, v in fr["numbers"].items()}
    return roles, nums


C = collections.Counter()
CONF = []
tagC = collections.defaultdict(collections.Counter)
roleC = collections.defaultdict(collections.Counter)
errs = collections.Counter()
for g in rows:
    sigs, sigs_ne, sigs_fine, exact = [], [], [], []
    gold = {r: norm(v) for r, v in g["gold"]["roles"].items()}
    gnum = {k.lower(): float(v) for k, v in g["gold"].get("numbers", {}).items()}
    for s in g["sentences"]:
        try:
            from nnstruct.roles import main_frame, Tree, frames_from_trees
            from nnstruct.pipeline import parse as _p
            _trees = [Tree(x) for x in _p(s, repair=True) if x]
            allf = frames_from_trees(_trees)
            fr = main_frame(allf, _trees)
        except Exception as e:
            errs[type(e).__name__] += 1
            fr = None; allf = []
        sigs.append(signature(fr)); sigs_ne.append(signature(fr, with_event=False)); sigs_fine.append(signature(fr, with_event="fine"))
        roles, nums = mine(fr)
        fills = {r: f for r, f in (fr["roles"].items() if fr else []) if r in CORE}
        C["sent"] += 1
        C["nframes"] += len(allf)
        C["no_frame"] += fr is None
        ok_all = True
        for r, v in gold.items():
            roleC[r]["gold"] += 1
            if match(v, fills.get(r)):
                roleC[r]["hit"] += 1
            else:
                ok_all = False
                if r not in roles:
                    roleC[r]["missing"] += 1
                    elsewhere = [f2 for f2 in allf if f2 is not fr and any(norm(x.get("head")) == v for x in f2["roles"].values())]
                    if elsewhere:
                        roleC[r]["in_other_frame"] += 1
                        other = elsewhere[0]
                        trees = [Tree(x) for x in _p(s, repair=True) if x]
                        T2 = trees[-1] if trees else None
                        def rel_of(f2):
                            for T in trees:
                                if T.w[0].sent == f2["sent"]:
                                    w = T[f2["i"]]
                                    return w.deprel + ("/light" if f2.get("light") else "")
                            return "?"
                        C["other:%s main:%s" % (rel_of(other), rel_of(fr) if fr else "none")] += 1
                    tokpos = "absent"
                    for T in _trees:
                        for w in T.w:
                            if norm(w.lemma) == v or norm(w.form) == v:
                                h = T[w.head] if w.head else None
                                path = w.deprel
                                if fr is not None and w.sent == fr["sent"]:
                                    if w.head == fr["i"]:
                                        path += "<PRED"
                                    elif h is not None and h.head == fr["i"]:
                                        path += "<" + h.deprel + "<PRED"
                                    else:
                                        path += "<" + (h.deprel if h else "root") + "<..."
                                else:
                                    path += "/other-sent"
                                tokpos = path
                                break
                        if tokpos != "absent":
                            break
                    C["pos:%s:%s" % (r, tokpos)] += 1
                    if tokpos.endswith("<PRED") and fr is not None:
                        for k, (ii, vr, res) in fr.get("_dbg", {}).items():
                            if any(norm(w.lemma) == v or norm(w.form) == v for T in _trees for w in T.w if w.i == ii and w.sent == fr["sent"]):
                                import re as _re
                                vnum = _re.sub(r"^[a-z_]+-", "", fr.get("vn") or "none")
                                C["dbg:%s slot=%s vn=%s -> %s" % (r, k if not k.startswith("pp:") else "pp", vr, res)] += 1
                                if vr == "Recipient" and r == "theme":
                                    C["vnclass:" + vnum] += 1
                    if fr is not None and r in ("agent", "theme"):
                        C["miss_%s_%s" % (r, fr["voice"])] += 1
                elif v in roles.values():
                    roleC[r]["wrong_role"] += 1
                else:
                    roleC[r]["wrong_filler"] += 1
                    mf = fills.get(r) or {}
                    # where does the gold filler sit relative to our filler? (counts only)
                    rel = "absent"
                    for T in _trees:
                        for w in T.w:
                            if norm(w.lemma) == v or norm(w.form) == v:
                                if mf.get("i") and w.sent == mf.get("sent"):
                                    if w.head == mf["i"]:
                                        cs = [g.form.lower() for g in T.children(w.i) if g.deprel == "case"]
                                        from nnstruct.roles import nominal_verbs
                                        rel = "child:" + w.deprel + ("/" + cs[0] if cs else "") + ("/ours-deverbal" if nominal_verbs(T[mf["i"]].lemma.lower()) else "") + ("/ours-NUM" if mf.get("num") is not None else "") + "/" + str(__import__("nnstruct.wordnet", fromlist=["x"]).lexname(T[mf["i"]].lemma.lower(), "n"))
                                    elif T[mf["i"]].head == w.i:
                                        rel = "parent-of-ours:" + T[mf["i"]].deprel
                                    else:
                                        rel = "elsewhere:" + w.deprel
                                break
                    C["wf:%s ours=%s%s gold=%s" % (r, mf.get("upos"), "/pron" if mf.get("pron") else "", rel)] += 1
        for r, v in roles.items():
            roleC[r]["sys"] += 1
            if r in gold and match(gold[r], fills.get(r)):
                roleC[r]["sys_ok"] += 1
        extra = [r for r in roles if r not in gold]
        C["extra_roles"] += len(extra)
        for r in extra:
            C["extra:" + r] += 1
            same = [gr for gr, gv in gold.items() if match(gv, fills.get(r))]
            slot = next((k for k, (ii, a, b) in (fr or {}).get("_dbg", {}).items() if b == r), "?")
            C["extraas:%s=gold %s slot=%s" % (r, same[0] if same else "-", slot if not str(slot).startswith("pp:") else "pp")] += 1
        num_ok = all(nums.get(k) == v for k, v in gnum.items())
        C["numbers_ok"] += num_ok
        exact.append(ok_all and not extra and num_ok)
        C["roles_all_ok"] += ok_all
        C["exact"] += ok_all and not extra and num_ok
        if fr is not None and fr.get("confidence") is not None:
            # label: every gold role right (extras aside), the quantity the statement model is trained for;
            # CONF_LABEL=numbers also requires the numbers to match (the round-3 report used that)
            CONF.append((fr["confidence"], int(ok_all and (num_ok or os.environ.get("CONF_LABEL") != "numbers"))))
    inv = len(set(sigs)) == 1 and sigs[0] is not None
    from nnstruct.roles import COARSE
    known = set(COARSE.values()) | {"be", "weather"}
    evs = sorted({(x[0] if x[0] in known else "<other>") for x in sigs if x is not None})
    if len(evs) > 1:
        C["evconf:" + "|".join(evs)] += 1
    inv_ne = len(set(sigs_ne)) == 1 and sigs_ne[0] is not None
    C["groups"] += 1; C["invariant"] += inv; C["invariant_no_event"] += inv_ne
    C["invariant_fine_event"] += len(set(sigs_fine)) == 1 and sigs_fine[0] is not None
    C["invariant_and_all_exact"] += inv and all(exact)
    pairs = [(a, b) for k, a in enumerate(sigs) for b in sigs[k + 1:]]
    C["pairs"] += len(pairs); C["pairs_same"] += sum(a == b and a is not None for a, b in pairs)
    maj = collections.Counter(sigs).most_common(1)[0][0]
    for d in g["distractors"]:
        try:
            fd = F(d["text"], main_only=True)
        except Exception as e:
            errs[type(e).__name__] += 1
            fd = None
        sd = signature(fd)
        C["distractors"] += 1; C["distractor_differs"] += sd != maj
        C["dist_" + d["how"]] += 1; C["dist_" + d["how"] + "_differs"] += sd != maj
        # gold correctness of the distractor frame
        roles, nums = mine(fd)
        dg = {r: norm(v) for r, v in d["gold"]["roles"].items()}
        C["dist_roles_ok"] += all(roles.get(r) == v for r, v in dg.items())
    for t in g["tags"]:
        tagC[t]["groups"] += 1; tagC[t]["invariant"] += inv; tagC[t]["all_exact"] += all(exact)
n = C["groups"]
print("split %s: %d groups, %d wordings, %d distractors" % (split, n, C["sent"], C["distractors"]))
print("invariance: all wordings same frame %d/%d (%.1f%%); with fine event names %d (%.1f%%); ignoring event name %d (%.1f%%); pairs %.1f%%" % (
    C["invariant"], n, 100 * C["invariant"] / n, C["invariant_fine_event"], 100 * C["invariant_fine_event"] / n,
    C["invariant_no_event"], 100 * C["invariant_no_event"] / n, 100 * C["pairs_same"] / max(1, C["pairs"])))
print("invariant AND every wording exactly right: %d/%d (%.1f%%)" % (C["invariant_and_all_exact"], n, 100 * C["invariant_and_all_exact"] / n))
print("per wording: exact frame %.1f%%, all gold roles right %.1f%%, numbers right %.1f%%, no frame %d, extra roles %d" % (
    100 * C["exact"] / C["sent"], 100 * C["roles_all_ok"] / C["sent"], 100 * C["numbers_ok"] / C["sent"], C["no_frame"], C["extra_roles"]))
print("distractors told apart from their group: %d/%d (%.1f%%); distractor gold roles right %.1f%%" % (
    C["distractor_differs"], C["distractors"], 100 * C["distractor_differs"] / max(1, C["distractors"]), 100 * C["dist_roles_ok"] / max(1, C["distractors"])))
for h in ("roles swapped", "different event", "different number", "negated"):
    print("   %-17s %d/%d" % (h, C["dist_" + h + "_differs"], C["dist_" + h]))
if CONF:
    import math
    ps = [p for p, _ in CONF]; ys = [y for _, y in CONF]
    order = sorted(range(len(ps)), key=lambda k: ps[k])
    rank = [0] * len(ps)
    for r_, k in enumerate(order):
        rank[k] = r_ + 1
    npos = sum(ys); nneg = len(ys) - npos
    auc = (sum(rank[k] for k in range(len(ys)) if ys[k]) - npos * (npos + 1) / 2) / max(1, npos * nneg)
    print("frame confidence (label: every gold role right): AUC %.3f; mean confidence %.3f vs share right %.3f" % (auc, sum(ps) / len(ps), npos / len(ys)))
    ece = 0.0
    for k in range(10):
        lo, hi = k / 10, (k + 1) / 10 + (1e-9 if k == 9 else 0)
        sel = [(p, y) for p, y in CONF if lo <= p < hi]
        if sel:
            mp = sum(p for p, _ in sel) / len(sel); my = sum(y for _, y in sel) / len(sel)
            ece += abs(mp - my) * len(sel)
            print("   confidence %.1f-%.1f: %4d wordings, mean confidence %.2f, %.1f%% right" % (lo, lo + .1, len(sel), mp, 100 * my))
    print("   expected calibration error %.3f" % (ece / len(CONF)))
    for t in (0.5, 0.7):
        sel = [y for p, y in CONF if p >= t]
        print("   confidence >= %.1f: %d of %d kept, %.1f%% right" % (t, len(sel), len(CONF), 100 * sum(sel) / max(1, len(sel))))
print("missing core roles by voice of the main frame:", {k: v for k, v in C.items() if k.startswith("miss_")})
print("missing filler token positions:")
for k, v in sorted(((k, v) for k, v in C.items() if k.startswith("pos:")), key=lambda x: -x[1])[:40]:
    print("   %4d %s" % (v, k[4:]))
print("wrong fillers (ours vs gold position):")
for k, v in sorted(((k, v) for k, v in C.items() if k.startswith("wf:")), key=lambda x: -x[1])[:25]:
    print("   %4d %s" % (v, k[3:]))
print("what happened to missed fillers attached to the predicate:")
for k, v in sorted(((k, v) for k, v in C.items() if k.startswith("dbg:")), key=lambda x: -x[1])[:30]:
    print("   %4d %s" % (v, k[4:]))
print("VerbNet classes (numbers only) where an object mapped to Recipient was gold theme:", sorted(((k[8:], v) for k, v in C.items() if k.startswith("vnclass:")), key=lambda x: -x[1]))
print("where missing fillers sit:", sorted(((k, v) for k, v in C.items() if k.startswith("other:")), key=lambda x: -x[1])[:15])
print("event-name conflicts within groups:", sorted(((k[7:], v) for k, v in C.items() if k.startswith("evconf:")), key=lambda x: -x[1])[:25])
print("extra roles by name:", sorted(((k[6:], v) for k, v in C.items() if k.startswith("extra:")), key=lambda x: -x[1]))
print("extra roles, and the gold role of the same filler:", sorted(((k[8:], v) for k, v in C.items() if k.startswith("extraas:")), key=lambda x: -x[1])[:20])
print("frames per wording %.2f" % (C["nframes"] / max(1, C["sent"])))
print("role            gold  recall  precision  missing (in another frame) wrong_role wrong_filler")
for r in CORE:
    c = roleC[r]
    if c["gold"] or c["sys"]:
        print("  %-12s %5d  %5.1f%%   %5.1f%%    %5d (%4d) %5d %5d" % (r, c["gold"], 100 * c["hit"] / max(1, c["gold"]),
              100 * c["sys_ok"] / max(1, c["sys"]), c["missing"], c["in_other_frame"], c["wrong_role"], c["wrong_filler"]))
print("by tag            groups invariant all-exact")
for t, c in sorted(tagC.items(), key=lambda x: -x[1]["groups"]):
    print("  %-14s %5d  %5.1f%%  %5.1f%%" % (t, c["groups"], 100 * c["invariant"] / c["groups"], 100 * c["all_exact"] / c["groups"]))
if errs:
    print("errors:", dict(errs))
