"""realise(frame, answer=None): English wordings of a structure-layer frame, learned from the sets and checked
by reading them back.

The frame is a dict as nnstruct gives it (event, pred, roles with head/text/wh, asks). gen_frames.py learns the
data in realise.json from the training and dev sets: sentence templates (a sentence seen there whose frame had
the same predicate, asked role, answer word and other roles, each role's words replaced by a {role} slot), wrappers that embed a
question ("could you tell me ..."), and past participles from the EWT treebank. A candidate wording is kept only
if the structure layer reads it back to the same frame (same predicate, asked role and answer word, same role
heads). With `answer`, the asked role is filled with it and the frame
is worded as a statement ("Bill is holding the wallet."), which is how a reply can be phrased.

Not read by PenLogic's chat path (not in golden.py's budget); the workspace can import it. Needs pipeline.st
(the structure layer) for the read-back check.
"""
import json, re
from pathlib import Path

D = json.loads((Path(__file__).parent / "realise.json").read_text())


def sig(f, fill=None):
    if not f:
        return None
    a = (f.get("asks") or {}) if fill is None else {}
    return (f["pred"], str(a.get("role")), str(a.get("lat")), sorted((r, fill.get(r) or v["head"].lower()) if fill else (r, v["head"].lower())
                                       for r, v in f["roles"].items() if fill or not v.get("wh")))


def realise(frame, answer=None, wrap=True, check=True):
    from pipeline import st
    roles = {r: v["text"] for r, v in frame["roles"].items() if not v.get("wh")}
    asked = [r for r, v in frame["roles"].items() if v.get("wh")]
    if answer is not None and asked:
        roles[asked[0]] = str(answer)
        key, want = "stmt|" + frame["pred"] + "|" + ",".join(sorted(roles)), sig(frame, {asked[0]: str(answer).lower()})
    else:
        from asks import qk
        key, want = qk(frame), sig(frame)
    out = []
    for T in D["templates"].get(key, []):
        try:
            out.append(T.format(**roles))
        except (KeyError, IndexError):
            pass
    if wrap and answer is None:
        out += [p[0].upper() + p[1:] + " " + w[0].lower() + w[1:].rstrip("?") + ("?" if " you" in p else ".") for w in out for p in D["wrappers"]]
    out = [w for w in dict.fromkeys(out) if not re.search(r"\b(?:am|I'm)\b", w)]  # first-person templates filled with a name
    return [w for w in out if sig(st(w), None if answer is None else {}) == want] if check else out


def passive(verb):
    """The past participle the treebank uses for a verb lemma, if it saw one."""
    return D["participles"].get(verb.lower())
