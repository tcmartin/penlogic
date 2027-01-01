"""Score frames on the blind role-invariance set. Prints counts only, never text.
usage: roleset.py [dev|test]   (test only once, at a frozen tag)"""
import sys, os, json, collections, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
split = sys.argv[1] if len(sys.argv) > 1 else "dev"
if split == "test" and os.environ.get("NNSTRUCT_TEST") != "1":
    sys.exit("test half: set NNSTRUCT_TEST=1 only at a frozen tag")
from nnstruct import frames as F, signature
PATH = "/home/trevor/Projects/Research/nonneural-structure-blind/roleset.jsonl"
rows = [json.loads(l) for l in open(PATH)]
rows = [r for r in rows if r["split"] == split]
CORE = ("agent", "theme", "recipient", "beneficiary", "source", "goal", "instrument", "location", "time", "amount")


def norm(x):
    x = str(x).strip().lower()
    try:
        v = float(x.replace(",", "").lstrip("$"))
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return x


def mine(fr):
    if fr is None:
        return {}, {}
    roles = {r: norm(f.get("head")) for r, f in fr["roles"].items() if r in CORE}
    nums = {k.lower(): float(v) for k, v in fr["numbers"].items()}
    return roles, nums


C = collections.Counter()
tagC = collections.defaultdict(collections.Counter)
roleC = collections.defaultdict(collections.Counter)
errs = collections.Counter()
for g in rows:
    sigs, sigs_ne, exact = [], [], []
    gold = {r: norm(v) for r, v in g["gold"]["roles"].items()}
    gnum = {k.lower(): float(v) for k, v in g["gold"].get("numbers", {}).items()}
    for s in g["sentences"]:
        try:
            fr = F(s, main_only=True)
        except Exception as e:
            errs[type(e).__name__] += 1
            fr = None
        sigs.append(signature(fr)); sigs_ne.append(signature(fr, with_event=False))
        roles, nums = mine(fr)
        C["sent"] += 1
        C["no_frame"] += fr is None
        ok_all = True
        for r, v in gold.items():
            roleC[r]["gold"] += 1
            if roles.get(r) == v:
                roleC[r]["hit"] += 1
            else:
                ok_all = False
                if r not in roles:
                    roleC[r]["missing"] += 1
                elif v in roles.values():
                    roleC[r]["wrong_role"] += 1
                else:
                    roleC[r]["wrong_filler"] += 1
        for r, v in roles.items():
            roleC[r]["sys"] += 1
            if gold.get(r) == v:
                roleC[r]["sys_ok"] += 1
        extra = [r for r in roles if r not in gold]
        C["extra_roles"] += len(extra)
        num_ok = all(nums.get(k) == v for k, v in gnum.items())
        C["numbers_ok"] += num_ok
        exact.append(ok_all and not extra and num_ok)
        C["roles_all_ok"] += ok_all
        C["exact"] += ok_all and not extra and num_ok
    inv = len(set(sigs)) == 1 and sigs[0] is not None
    inv_ne = len(set(sigs_ne)) == 1 and sigs_ne[0] is not None
    C["groups"] += 1; C["invariant"] += inv; C["invariant_no_event"] += inv_ne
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
print("invariance: all wordings same frame %d/%d (%.1f%%); ignoring event name %d (%.1f%%); pairs %.1f%%" % (
    C["invariant"], n, 100 * C["invariant"] / n, C["invariant_no_event"], 100 * C["invariant_no_event"] / n,
    100 * C["pairs_same"] / max(1, C["pairs"])))
print("invariant AND every wording exactly right: %d/%d (%.1f%%)" % (C["invariant_and_all_exact"], n, 100 * C["invariant_and_all_exact"] / n))
print("per wording: exact frame %.1f%%, all gold roles right %.1f%%, numbers right %.1f%%, no frame %d, extra roles %d" % (
    100 * C["exact"] / C["sent"], 100 * C["roles_all_ok"] / C["sent"], 100 * C["numbers_ok"] / C["sent"], C["no_frame"], C["extra_roles"]))
print("distractors told apart from their group: %d/%d (%.1f%%); distractor gold roles right %.1f%%" % (
    C["distractor_differs"], C["distractors"], 100 * C["distractor_differs"] / max(1, C["distractors"]), 100 * C["dist_roles_ok"] / max(1, C["distractors"])))
for h in ("roles swapped", "different event", "different number", "negated"):
    print("   %-17s %d/%d" % (h, C["dist_" + h + "_differs"], C["dist_" + h]))
print("role            gold  recall  precision  missing wrong_role wrong_filler")
for r in CORE:
    c = roleC[r]
    if c["gold"] or c["sys"]:
        print("  %-12s %5d  %5.1f%%   %5.1f%%    %5d %5d %5d" % (r, c["gold"], 100 * c["hit"] / max(1, c["gold"]),
              100 * c["sys_ok"] / max(1, c["sys"]), c["missing"], c["wrong_role"], c["wrong_filler"]))
print("by tag            groups invariant all-exact")
for t, c in sorted(tagC.items(), key=lambda x: -x[1]["groups"]):
    print("  %-14s %5d  %5.1f%%  %5.1f%%" % (t, c["groups"], 100 * c["invariant"] / c["groups"], 100 * c["all_exact"] / c["groups"]))
if errs:
    print("errors:", dict(errs))
