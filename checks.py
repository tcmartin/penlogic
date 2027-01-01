"""Automatic checks on a reading, used as a reward without labels (learning time only).

A reading is the parse PenLogic reports for a request. Inside spot.parse it has already been type-checked
(every operation got arguments of its kinds), executed (no operation failed), and compared with the other
cheap readings (if they disagree the request is refused). This module adds the last check and the verdict:

    check(case) -> ("ok" | "unused" | "kind" | "refused", reply)

"unused": a value written in the request (a number, a quoted word, a list or grid) comes back unchanged as
a reported value, so no operation consumed it, unless the request introduced it on purpose ("take 6",
"start with 'apple'"). "kind": the answer does not fit the question word ("what day" needs a weekday).
"ok" = answered, every value used, and the answer's kind fits. Labels are never read here.

    python3 -S checks.py [N]     precision of the check on the paraphrase families, train and held-out parts
"""
import json, os, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONHASHSEED", "0")
import dev_eval, flow

LIT = re.compile(r"\[\[.*?\]\]|\[[^\[\]]*\]|'[^']+'|\"[^\"]+\"|(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")


def literals(text):
    out = []
    for m in LIT.finditer(text):
        if re.search(r"\b(?:take|start with|begin with|use|think of)\s+(?:the (?:number|word|list) )?$", text[:m.start()], re.I):
            continue
        t = m.group(0)
        if re.fullmatch(r"-?\d", t):
            continue  # a one-digit number often comes back by coincidence
        out.append(t.strip("'\"") if t[0] in "'\"" else re.sub(r"\s+", "", t))  # case kept: 'KETTLE' used 'kettle'
    return out


DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()


def kind_ok(question, answer):
    """The answer's kind must fit the question word: a weekday for 'what day', a number for 'how many'."""
    q, a = question.lower(), answer.lower().rstrip(".").split("; ")[-1]
    if len(re.findall(r"[.?!](?:\s|$)", q.strip())) > 1 or "; " in answer:
        return True  # several requests: the last answer need not fit the first question word
    if re.search(r"\b(?:what|which) (?:day|weekday)\b|\bday of the week\b", q) and not re.search(r"\bdays\b", q):
        return a.split(",")[0] in DAYS
    if re.match(r"\W*(?:\w+\W+){0,3}?(?:how many|how much|count)\b", q):
        return bool(re.fullmatch(r"-?[\d.,]+|[a-z -]+", a)) and not a.split(",")[0] in DAYS
    return True


DROPPED = []
IGN = set(json.loads((HERE / "learned_ignore.json").read_text())) if (HERE / "learned_ignore.json").exists() else None


def _record(toks, wop, _d=__import__("spot").dropped):
    d = _d(toks, wop)
    DROPPED.extend(t[3].lower() for t in d)
    return d


def check(case, coverage=False):
    """coverage=True: also "uncovered" when a word was left unexplained that is not on the ignorable list
    (needs the runtime coverage check off, spot.IGNORE = None, so the reading is still produced)."""
    if coverage:
        import spot
        spot.dropped, DROPPED[:] = _record, []
    flow.LAST_VALUES[:] = []
    res, text = dev_eval.run_case(case)
    if res == "refuse":
        return "refused", text
    if coverage and IGN is not None and any(w not in IGN for w in DROPPED):
        return "uncovered", text
    if not kind_ok(case.get("asked", case["turns"][-1]), text):  # the question as the user wrote it, before any rewrite
        return "kind", text
    lits = set(literals(case["turns"][-1]))
    shown = {re.sub(r"\s+", "", str(v)) for v in flow.LAST_VALUES}
    return ("unused" if lits & shown else "ok"), text


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    cases = json.load(open(HERE / "dev/families.json"))[:n]
    tab = Counter()
    for c in cases:
        st, text = check(c)
        right = dev_eval.run_case.__module__ and any(dev_eval.has_all(text, a if isinstance(a, list) else [a]) for a in c["expect"])
        tab[("held" if c["held"] else "train", st, "right" if right else "not")] += 1
    for part in ("train", "held"):
        ok_r, ok_n = tab[(part, "ok", "right")], tab[(part, "ok", "not")]
        un_r, un_n = tab[(part, "unused", "right")], tab[(part, "unused", "not")]
        print(f"{part}: check passed {ok_r + ok_n} (right {ok_r}, precision {ok_r / max(1, ok_r + ok_n):.3f}); "
              f"failed 'unused' {un_r + un_n} (right {un_r}); refused {tab[(part, 'refused', 'not')] + tab[(part, 'refused', 'right')]}")


if __name__ == "__main__":
    main()
