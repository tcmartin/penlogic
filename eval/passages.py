"""Score passage states on a blind passage set (BLIND=4 or 5; default 4). Prints counts only, never text.
usage: passages.py [dev|test] [-d]     BEAM=n sets the passage beam (default 8; 1 = greedy).
DUMP=path writes per-passage confidence features and the right/wrong label of the candidate answer
(numbers only) for scripts/train_passage_conf.py."""
import sys, os, json, re, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
split = sys.argv[1] if len(sys.argv) > 1 else "dev"
if split == "test" and os.environ.get("NNSTRUCT_TEST") != "1":
    sys.exit("test half: set NNSTRUCT_TEST=1 only at a frozen tag")
from nnstruct import passage_state, corefmodel
from nnstruct.pipeline import parse
from nnstruct.roles import Tree

BLIND = os.environ.get("BLIND", "4")
BEAM = int(os.environ.get("BEAM", "8"))
rows = [json.loads(l) for l in open("/home/trevor/Projects/Research/nonneural-structure-blind%s/passages.jsonl" % BLIND)]
DUMP = open(os.environ["DUMP"], "w") if os.environ.get("DUMP") else None
rows = [r for r in rows if r["split"] == split]
C = collections.Counter()
D = collections.Counter()
PRON = {"he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their", "theirs", "himself", "herself",
        "themselves", "itself"}


def kind_of(m):
    t = m["text"].lower()
    if t in PRON:
        return "pronoun"
    if re.search(r"\b(rest|remaining|leftover|each of|both|others|other)\b", t) or m.get("subset"):
        return "rest/each/subset"
    if re.match(r"^(the|this|that|these|those)\b", t):
        return "definite"
    if t[:1].isupper() or m["text"][:1].isupper():
        return "name"
    return "other"


def spans(sents):
    """Character offset of each gold sentence in the joined narrative."""
    out, pos = [], 0
    for s in sents:
        out.append(pos)
        pos += len(s) + 1
    return out


def find(sent, text, occ):
    k = -1
    for _ in range(occ):
        k = sent.find(text, k + 1)
        while k >= 0 and ((k > 0 and (sent[k - 1].isalnum() or sent[k - 1] in "_'")) or
                          (k + len(text) < len(sent) and (sent[k + len(text)].isalnum() or sent[k + len(text)] == "_"))):
            k = sent.find(text, k + 1)
        if k < 0:
            return None
    return k


for p in rows:
    narrative = " ".join(p["passage"])
    full = narrative + " " + p["question"]["text"]
    try:
        st = passage_state(full, beam=BEAM)
        trees = [Tree(x) for x in parse(narrative, repair=True) if x]
        corefmodel.OVERRIDE = dict((tuple(k), tuple(v)) for k, v in (st.get("reading") or {}).get("coref_override", []))
        chains = corefmodel.chains(trees, passage=True) or {}
        corefmodel.OVERRIDE = {}
    except Exception as e:
        import traceback
        tb = traceback.extract_tb(e.__traceback__)[-1]
        C["error:%s at %s:%d" % (type(e).__name__, os.path.basename(tb.filename), tb.lineno)] += 1
        continue
    C["passages"] += 1
    C["sent_match"] += st["sentences"] == len(p["passage"])
    off = spans(p["passage"])
    # ---- mentions -> our token (head) -> our chain
    tokens = [(w.start, w.end, w.sent, w.i, T) for T in trees for w in T.w]
    gold_key = []
    for m in p["mentions"]:
        k = find(p["passage"][m["sent"]], m["text"], m.get("occurrence", 1))
        if k is None:
            gold_key.append(None); continue
        a, b = off[m["sent"]] + k, off[m["sent"]] + k + len(m["text"])
        inside = [(s, i, T) for (x, y, s, i, T) in tokens if x is not None and x >= a and y <= b]
        head = None
        for s, i, T in inside:
            h = T[i].head
            if not any(i2 == h and s2 == s for s2, i2, _ in inside):
                head = (s, i)
                if T[i].upos in ("NOUN", "PROPN", "PRON", "NUM"):
                    break
        gold_key.append(head)
    for j, m in enumerate(p["mentions"]):
        earlier = [q for q in range(j) if p["mentions"][q]["entity"] == m["entity"]]
        if not earlier or gold_key[j] is None:
            continue
        kd = kind_of(m)
        C["ana:" + kd] += 1
        mine = chains.get(gold_key[j])
        others = [chains.get(gold_key[q]) for q in earlier if gold_key[q] is not None]
        if mine is not None and mine in others:
            C["ana_ok:" + kd] += 1
    # ---- entity mapping gold -> ours by mention heads (majority)
    ours_of = {}
    key2ent = {}
    for e in st["entities"]:
        for s, i, _ in e["mentions"]:
            key2ent[(s, i)] = e["id"]
    votes = collections.defaultdict(collections.Counter)
    for m, k in zip(p["mentions"], gold_key):
        if k in key2ent:
            votes[m["entity"]][key2ent[k]] += 1
    for ge in p["entities"]:
        if votes[ge["id"]]:
            ours_of[ge["id"]] = votes[ge["id"]].most_common(1)[0][0]
        else:
            same = [e["id"] for e in st["entities"] if e["name"].lower() in (ge["name"], ge["name"].rstrip("s"))]
            if same:
                ours_of[ge["id"]] = same[0]
    # ---- states
    def ours_at(o, t, when):
        val, found = None, False
        for s_ in st["states"]:
            if s_["owner"] == o and s_["thing"] == t and s_["after_sent"] <= when:
                val, found = s_["quantity"], True
        return val if found else "missing"
    for gs in p["states"]:
        if gs["quantity"] is None:
            continue
        C["states"] += 1
        o, t = ours_of.get(gs["owner"]), ours_of.get(gs["thing"])
        if o is None or t is None:
            D["unmapped %s %s" % ("owner" if o is None else "", "thing" if t is None else "")] += 1
            C["states_unmapped"] += 1; continue
        v = ours_at(o, t, gs["after_sent"])
        first = gs is next(x for x in p["states"] if x["owner"] == gs["owner"] and x["thing"] == gs["thing"])
        D["state %s %s %s" % ("first" if first else "later", "nonnum" if "nonnumeric" in p["tags"] else "num",
                              "missing" if v in ("missing", None) else "right" if abs(float(v) - float(gs["quantity"])) < 1e-6 else "wrong")] += 1
        if v not in ("missing", None) and abs(float(v) - float(gs["quantity"])) > 1e-6 and not first and "nonnumeric" not in p["tags"]:
            prev = [x for x in p["states"] if x["owner"] == gs["owner"] and x["thing"] == gs["thing"] and x["after_sent"] < gs["after_sent"]]
            pv = ours_at(o, t, prev[-1]["after_sent"]) if prev else "missing"
            prev_ok = prev and pv not in ("missing", None) and prev[-1]["quantity"] is not None and abs(float(pv) - float(prev[-1]["quantity"])) < 1e-6
            gev = [e for e in p["events"] if e["sent"] == gs["after_sent"] and e["thing"] == gs["thing"] and gs["owner"] in (e["agent"], e["recipient"])]
            oev = [e for e in st["events"] if e["sent"] == gs["after_sent"] and e["thing"] == t and o in (e["agent"], e["recipient"])]
            if not prev_ok:
                why = "earlier state already wrong/missing"
            elif not oev:
                why = "no event of ours for this pair in that sentence"
                from nnstruct import passage as PS
                sent_evs = [e for e in st["events"] if e["sent"] == gs["after_sent"]]
                D["  noevent: our events in sentence %d; with this owner %d; with this thing %d; gold type %s" % (
                    min(len(sent_evs), 3), sum(o in (e["agent"], e["recipient"]) for e in sent_evs),
                    sum(e["thing"] == t for e in sent_evs), gev[0]["type"] if gev else "?")] += 1
            elif gev and not any(e["type"] == gev[0]["type"] or {e["type"], gev[0]["type"]} == {"gives", "receives"} for e in oev):
                why = "event type differs (%s vs ours %s)" % (gev[0]["type"], oev[0]["type"])
            elif gev and gev[0]["amount"] is not None and not any(e.get("amount_value") is not None and abs(float(e["amount_value"]) - gev[0]["amount"]) < 1e-6 for e in oev):
                why = "amount differs (ours %s)" % oev[0]["amount_kind"]
            elif len(oev) > len(gev):
                why = "extra event of ours"
            else:
                why = "other"
            D["wrong later num: " + why] += 1
        if v == "missing" or v is None:
            C["states_missing"] += 1
            if "nonnumeric" not in p["tags"]:
                why = ("null value" if v is None else
                       "pair has later states only" if any(x["owner"] == o and x["thing"] == t for x in st["states"]) else
                       "owner has other things" if any(x["owner"] == o for x in st["states"]) else
                       "thing has other owners" if any(x["thing"] == t for x in st["states"]) else "neither")
                D["missing num: " + why + (" (gold at -1)" if gs["after_sent"] == -1 else "")] += 1
        elif abs(float(v) - float(gs["quantity"])) < 1e-6:
            C["states_right"] += 1
        else:
            C["states_wrong"] += 1
    # ---- events
    for ge in p["events"]:
        C["events"] += 1
        t = ours_of.get(ge["thing"])
        hit = [e for e in st["events"] if e["sent"] == ge["sent"] and e["thing"] == t]
        anyhit = [e for e in st["events"] if e["sent"] == ge["sent"]]
        D["ev %-8s -> %s" % (ge["type"], hit[0]["type"] if hit else ("other thing:" + anyhit[0]["type"]) if anyhit else "nothing")] += 1
        if not hit and anyhit:
            gname = next((e["name"] for e in p["entities"] if e["id"] == ge["thing"]), "")
            onames = {next((e["name"].lower() for e in st["entities"] if e["id"] == x["thing"]), "") for x in anyhit}
            tname = next((e["name"].lower() for e in st["entities"] if e["id"] == t), None)
            D["  other-thing: gold thing %s; our event thing %s" % (
                "unmapped" if t is None else "mapped",
                "same name as gold" if gname in onames or gname.rstrip("s") in onames else
                ("a person/place of ours" if any(next((e["kind"] for e in st["entities"] if e["id"] == x["thing"]), "") != "thing" for x in anyhit) else
                 "shares last word" if any(gname.split()[-1] in o.split() for o in onames) else
                 "different name (ours is a pronoun/quantity word)" if onames & {"it", "they", "them", "he", "she", "her", "him", "rest", "more", "some", "all", "each", "many", "what", "both", "half", "one", "ones", "other", "others"} else
                 "different name (gold thing is also one of ours)" if any(e["name"].lower() in (gname, gname.rstrip("s")) for e in st["entities"]) else
                 "different name (gold thing not ours)"))] += 1
        if hit:
            D["amount %s gold=%s ours=%s" % (ge["type"], "num" if ge["amount"] is not None else "none",
                                             hit[0]["amount_kind"] + ("" if hit[0].get("amount_value") is None else "+val"))] += 1
            if ge.get("agent") is not None:
                D["agent right %s" % (ours_of.get(ge["agent"]) == hit[0]["agent"])] += 1
        C["events_found"] += bool(hit)
        C["events_type_ok"] += any(e["type"] == ge["type"] or {e["type"], ge["type"]} == {"gives", "receives"} for e in hit)
    # ---- question
    gq, q = p["question"], st["question"] or {}
    C["q"] += 1; C["q:" + gq["asks"]] += 1
    C["q_asks_ok"] += q.get("asks") == gq["asks"]
    C["q_owner_ok"] += gq.get("owner") is None or ours_of.get(gq["owner"]) == q.get("owner")
    C["q_thing_ok"] += gq.get("thing") is None or ours_of.get(gq["thing"]) == q.get("thing")
    C["q_time_ok"] += gq.get("after_sent") == q.get("after_sent")
    ans = q.get("answer")
    cand = ans if ans is not None else q.get("unchecked_answer")
    g = gq["answer"]

    def is_right(x):
        return (isinstance(g, (int, float)) and isinstance(x, (int, float)) and abs(float(x) - float(g)) < 1e-6) or \
               (isinstance(g, str) and ours_of.get(g) == x)
    if cand is not None:
        C["cand"] += 1; C["cand_right"] += is_right(cand)
    if DUMP is not None and cand is not None:
        from nnstruct.passage import passage_features
        DUMP.write(json.dumps({"f": passage_features(st), "right": int(is_right(cand)), "asks": gq["asks"]}) + "\n")
    if ans is not None:
        C["q_answered"] += 1; C["q_answered:" + gq["asks"]] += 1
        g = gq["answer"]
        right = (isinstance(g, (int, float)) and isinstance(ans, (int, float)) and abs(float(ans) - float(g)) < 1e-6) or \
                (isinstance(g, str) and ours_of.get(g) == ans)
        C["q_right"] += right; C["q_right:" + gq["asks"]] += right
        mc = (q.get("check") or {}).get("min_event_confidence")
        D["answered %s: min event confidence %s" % ("right" if right else "wrong", "none" if mc is None else "%.1f" % (int(mc * 5) / 5))] += 1
        if gq["asks"] == "quantity" and not right:
            go, gt = ours_of.get(gq.get("owner")), ours_of.get(gq.get("thing"))
            ov = ours_at(go, gt, gq["after_sent"]) if go and gt else "unmapped"
            gold_vals = {x["quantity"] for x in p["states"] if x["owner"] == gq.get("owner") and x["thing"] == gq.get("thing")}
            D["wrong quantity answer: owner %s thing %s time %s; our state for gold pair/time %s; answer is another gold value of that pair %s" % (
                q.get("owner") == go, q.get("thing") == gt, q.get("after_sent") == gq["after_sent"],
                "unmapped" if ov == "unmapped" else "missing" if ov in ("missing", None) else "right" if abs(float(ov) - float(gq["answer"])) < 1e-6 else "wrong",
                any(v is not None and abs(float(v) - float(ans)) < 1e-6 for v in gold_vals))] += 1
n = C["passages"]
print("split %s: %d passages (%d with the same sentence count as gold)" % (split, n, C["sent_match"]))
print("coreference, anaphoric mentions linked to an earlier mention of the same entity:")
for kd in ("pronoun", "definite", "name", "rest/each/subset", "other"):
    if C["ana:" + kd]:
        print("   %-17s %4d/%4d (%.1f%%)" % (kd, C["ana_ok:" + kd], C["ana:" + kd], 100 * C["ana_ok:" + kd] / C["ana:" + kd]))
tot = sum(C[k] for k in C if k.startswith("ana:")); ok = sum(C[k] for k in C if k.startswith("ana_ok:"))
print("   all               %4d/%4d (%.1f%%)" % (ok, tot, 100 * ok / max(1, tot)))
print("states with a known quantity: %d; reproduced exactly %d (%.1f%%), wrong %d, missing %d, entity not found %d" % (
    C["states"], C["states_right"], 100 * C["states_right"] / max(1, C["states"]), C["states_wrong"], C["states_missing"], C["states_unmapped"]))
print("events: %d; found in the right sentence for the right thing %d (%.1f%%), with the right type %d" % (
    C["events"], C["events_found"], 100 * C["events_found"] / max(1, C["events"]), C["events_type_ok"]))
print("questions %d: kind right %d, owner right %d, thing right %d, time right %d" % (C["q"], C["q_asks_ok"], C["q_owner_ok"], C["q_thing_ok"], C["q_time_ok"]))
wrong = C["q_answered"] - C["q_right"]
print("answers (beam %d): right %d, wrong %d, refused %d of %d questions; score +1/-2/0 = %d (%.3f per question)" % (
    BEAM, C["q_right"], wrong, C["q"] - C["q_answered"], C["q"], C["q_right"] - 2 * wrong, (C["q_right"] - 2 * wrong) / max(1, C["q"])))
print("   before the confidence check: %d candidate answers, %d right" % (C["cand"], C["cand_right"]))
for k in ("quantity", "amount", "location", "owner"):
    if C["q:" + k]:
        print("   %-9s %3d questions, %3d answered, %3d right" % (k, C["q:" + k], C["q_answered:" + k], C["q_right:" + k]))
if "-d" in sys.argv:
    for k, v in sorted(D.items()):
        print("   %-50s %d" % (k, v))
errs = {k: v for k, v in C.items() if k.startswith("error")}
if errs:
    print("errors:", errs)
