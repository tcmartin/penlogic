"""Generic clause reader through structure frames (round ten).

A clause nothing else read is parsed by the structure layer into its main frame (predicate, roles with their text,
which role a wh-word asks for). The predicate's verb is looked up in the operation lexicon (ws/oplex.json: seed verbs,
WordNet and ConceptNet synonyms both agree on, verbs of development clauses read by that operation), and the clause is
rewritten in the wording the workspace already reads for that operation, from the role texts:

    "Feed the spoken digit to the function"       run    -> "run it on the spoken digit"
    "Tally up the red cells in the output"        count  -> "how many red cells are in the output"
    "Combine the two counts"                      add    -> "add up the two counts"

The rewritten clause is read once by the normal pipeline. Its answers carry the statistic 'frame_reader', so the
arbiter's calibration pool decides whether this path may answer.
"""
import json, re
from pathlib import Path

HERE = Path(__file__).parent
_LEX = None
PRON = {"it", "this", "that", "them", "these", "those", "the function", "the rule", "the program", "the code", "f", "g", "h",
        "the same rule", "this rule", "that rule", "the pattern"}


def lexicon():
    global _LEX
    if _LEX is None:
        p = HERE / "oplex.json"
        _LEX = json.loads(p.read_text()) if p.exists() else {}
    return _LEX


def _txt(f, *roles):
    for r in roles:
        v = f.get("roles", {}).get(r)
        if v and v.get("text") and v["text"].lower().strip() not in PRON:
            return v["text"].strip()
    return None


def rewrite(clause, f):
    """The clause in canonical wording for the operation its verb names, or None."""
    if not isinstance(f, dict) or not f.get("pred"):
        return None
    verb = f["pred"].split()[0].lower()
    op = lexicon().get(verb)
    if not op:
        return None
    th = _txt(f, "theme")
    other = _txt(f, "goal", "recipient", "location", "source", "beneficiary", "instrument")
    if op == "run":
        arg = th or other
        return f"run it on {arg}" if arg else None
    if op == "count":
        if not th:
            return None
        return f"how many {re.sub(r'^(?:the|all the|all) ', '', th)} are in {other}" if other else f"how many {th} are there"
    if op in ("add", "multiply", "subtract", "divide"):
        if th and other:
            return {"add": f"add {th} and {other}", "multiply": f"multiply {th} by {other}",
                    "subtract": f"subtract {th} from {other}", "divide": f"divide {th} by {other}"}[op]
        if th and op == "add":
            return f"add up {th}"
        return None
    if op in ("double", "halve", "square"):
        return f"{op} {th}" if th else None
    if op == "reverse":
        return f"{th} in reverse order" if th else None
    if op == "sort":
        return f"sort {th}" if th else None
    if op == "spell":
        return f"write {th} in words" if th else None
    if op == "solve":
        return "solve it"
    return None
