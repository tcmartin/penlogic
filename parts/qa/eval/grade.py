"""Grade predictions against a dev file with the same rules the blind scorer uses (as described to us)."""
import json, re, sys, unicodedata
from collections import defaultdict


def norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9.+\-]+", " ", s)
    return " " + re.sub(r"\s+", " ", s).strip() + " "


def num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def has_answer(ans, gold):
    a = norm(ans)
    for g in gold:
        gn = norm(g)
        if gn.strip() and gn in a:
            return True
        v = num(g.strip())
        if v is not None:
            for m in re.findall(r"-?\d[\d,]*\.?\d*", ans):
                x = num(m.rstrip("."))
                if x is not None and abs(x - v) < 1e-6:
                    return True
    return False


def keypoints(ans, kps, k):
    a = norm(ans)
    hit = 0
    for kp in kps:
        alts = [x.strip() for x in kp.split("|") if x.strip()]
        if any(norm(x).strip()[:max(4, len(norm(x).strip()) - 2)] in a for x in alts):
            hit += 1
    return hit >= max(1, k)


def grade(item, pred):
    t = item["type"]
    if pred.get("refused") or not pred.get("answer", "").strip():
        return "refused_ok" if t == "unanswerable" else "refused"
    ans = pred["answer"]
    if t == "unanswerable":
        return "wrong"
    if t == "yesno":
        first = norm(ans).split()[0].strip(".,;:!") if norm(ans).split() else ""
        return "right" if first == item["answers"][0].lower() else "wrong"
    if t in ("definition", "explanation", "howto"):
        return "right" if keypoints(ans, item["key_points"], item.get("min_key_points", 1)) else "wrong"
    if t == "choice" or t == "multiple_choice":
        m = re.match(r"\s*\(?([A-E])\b", ans)
        if m:
            return "right" if m.group(1) in item["answers"] else "wrong"
    return "right" if has_answer(ans, item["answers"]) else "wrong"


def report(items, preds, show=False):
    by = defaultdict(lambda: defaultdict(int))
    for it in items:
        p = preds.get(it["id"], {"refused": True})
        g = grade(it, p)
        for key in ("ALL", it["type"]):
            by[key]["n"] += 1
            by[key][g] += 1
            if not (p.get("refused") or not p.get("answer", "").strip()):
                by[key]["answered"] += 1
        if show and g in ("wrong",):
            print("WRONG", it["type"], it["question"], "=>", p.get("answer", "")[:200].replace("\n", " "), "| gold", it["answers"] or it["key_points"])
        if show == "all" and g == "refused":
            print("REFUSED", it["type"], it["question"], "| gold", it["answers"] or it["key_points"])
    print(f"{'type':14s} {'n':>4s} {'ans':>4s} {'right':>5s} {'prec':>6s} {'acc':>6s} {'refuse':>6s}")
    for k in ["ALL"] + sorted(x for x in by if x != "ALL"):
        d = by[k]
        right = d["right"]
        prec = right / d["answered"] if d["answered"] else float("nan")
        acc = (right + d["refused_ok"]) / d["n"]
        print(f"{k:14s} {d['n']:4d} {d['answered']:4d} {right:5d} {prec:6.3f} {acc:6.3f} {1 - d['answered'] / d['n']:6.3f}")


if __name__ == "__main__":
    items = [json.loads(l) for l in open(sys.argv[1])]
    preds = {}
    for l in open(sys.argv[2]):
        p = json.loads(l)
        preds[p["id"]] = p
    report(items, preds, show=(sys.argv[3] if len(sys.argv) > 3 else False))
