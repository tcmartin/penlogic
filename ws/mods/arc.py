"""ARC grids as operations: solve grid demonstrations (arcsolve, tag arc-freeze-1), and read facts
from grids (cells of a colour, size, rows)."""
import re
from flow import Fail
from ws.core import op, Grid

COLOUR = {"black": 0, "blue": 1, "red": 2, "green": 3, "yellow": 4, "grey": 5, "gray": 5, "magenta": 6, "pink": 6,
          "orange": 7, "azure": 8, "light blue": 8, "cyan": 8, "maroon": 9, "brown": 9}


MEMO = {}


def solved(ws):
    key = repr((ws.inputs["grid_demos"], ws.inputs["grid"]))
    if "arc" not in ws.cache and key in MEMO:
        ws.cache["arc"] = MEMO[key]
    from ws.settings import on
    if "arc" not in ws.cache and on("coregrid"):
        # the core's grid engine (core/engine.py): arcsolve checked by leave-one-demo-out beside the learner, one
        # decision rule; a grid it won't vouch for is not handed on to later clauses ("count its 5s, times 7")
        from core.read import Task
        from core.engine import solve as core_solve
        demos = [(list(map(list, a)), list(map(list, b))) for a, b in ws.inputs["grid_demos"]]
        out = core_solve(Task("grid", demos, list(map(list, ws.inputs["grid"]))))
        ws.trace.append(("core", "grid", f"{out['route']} {out['evidence'].get('pattern')}"))
        ws.stats["core_grid"] = ws.stats.get("core_grid", 0) + 1
        ws.cache["arc"] = Grid(out["answer"]) if out["answer"] is not None else None
        MEMO[key] = ws.cache["arc"]
    if "arc" not in ws.cache:
        import os, sys
        pin = os.environ.get("WS_ARC_DIR") or "-"   # default: the unified tree's own arcsolve/ (live arc branch)
        if os.path.exists(os.path.join(pin, "arcsolve")) and pin not in sys.path:
            sys.path.insert(0, pin)        # arc-freeze-4's arcsolve/ (pinned export, ws/pin_ext.sh); else the in-tree copy
        from arcsolve.main import solve
        demos = [(list(map(list, a)), list(map(list, b))) for a, b in ws.inputs["grid_demos"]]
        test = list(map(list, ws.inputs["grid"]))
        try:
            preds = solve(demos, [test], budget=8.0)
        except Exception as e:
            preds = None
            ws.trace.append(("arc", "error", str(e)))
        ws.cache["arc"] = Grid(preds[0][0]) if preds and preds[0] else None
        ws.trace.append(("arc", "solve", ws.cache["arc"] is not None))
        ws.stats["arc"] = ws.stats.get("arc", 0) + 1
        from ws.settings import on
        if ws.cache["arc"] is None and on("icl"):         # in-context learning as the second path
            from ws.mods.code import icl
            r = icl(ws, test, examples=demos)
            a = r.get("answer")
            if not r.get("error") and not r.get("refused") and isinstance(a, list) and a and all(isinstance(x, list) for x in a):
                ws.cache["arc"] = Grid(a)
        MEMO[key] = ws.cache["arc"]
    if ws.cache["arc"] is None:
        raise Fail("no grid program fits")
    return ws.cache["arc"]


@op("arc.solve", ins=("grid_demos",), out="grid",
    cues="output grid rule test apply solve puzzle predict become becomes result answer task same")
def solve_op(ws, phrase):
    low = phrase.lower()
    if re.fullmatch(r"(?:solve|do|work out|finish|complete) (?:it|this|that|this one|the task|the puzzle)", low):
        return solved(ws)
    if not re.search(r"\b(?:grid|output|test|puzzle|rule|become|task)\b", low):
        return None
    if re.search(r"\b(?:how many|count|number of|sum|cells?)\b", low):
        return None
    return solved(ws)


def which_grid(ws, ref):
    """The grid a phrase points to: the test input, or the newest output (solving if needed)."""
    r = (ref or "").lower()
    if re.search(r"\b(?:test (?:input|grid)|input)\b", r) and not re.search(r"output|result", r):
        return ws.inputs.get("grid")
    g = ws.latest("grid")
    if g is not None:
        return g
    if "grid_demos" in ws.inputs:
        return solved(ws)
    raise Fail("no grid")


@op("grid.count", ins=("grid",), out="number",
    cues="many count number cells cell grid output result black blue red green yellow grey gray magenta pink orange azure maroon brown zero")
def count(ws, phrase):
    low = phrase.lower()
    C = "|".join(COLOUR)
    low = re.sub(r"\b(?:count|number of) (?:its|their|all|all the|all of its|the output's|the result's)\b", "count the", low)
    neg = re.search(r"cells (?:(?:in|of) (?:the |your |its |that )?\w+(?: grid)? )?(?:that |which )?(?:are not|aren't|is not|isn't) (\d|\w+)", low)
    if neg and re.search(r"\b(?:how many|count|number of)\b", low):
        c = neg.group(1)
        v = int(c) if c.isdigit() else COLOUR.get(c, 0 if c == "zero" else None)
        if v is None:
            return None
        if re.search(r"\b(?:rows?|columns?|corners?|top|bottom|left|right|middle|centre|center)\b", low[neg.end():]):
            return None
        g = which_grid(ws, low[neg.end():])
        return sum(x != v for r in g for x in r)
    m = (re.search(r"\b(?:how many|count|number of)\b(?: the)? cells (?:in (?:it|the \w+(?: grid)?) )?(?:are|that are|which are|equal to|with value|with colour|of colour|coloured) (\d|" + C + r")\b(.*)", low)
         or re.search(r"\b(?:how many|count|number of)\b(?: the)? (\d)'?s\b(.*)", low)
         or re.search(r"\b(?:how many|count|number of)\b(?: the)? cells (?:of|in) (the \w+(?: grid)?|it) (?:hold|holds|contain|contains|have|has|are|is|show|shows) (?:a |an |the )?(\d|empty|blank|zero|" + C + r")\b()", low)
         or re.search(r"\b(?:how many|count|number of)\b(?: the)?\s*(non-?zero|non-black|coloured|colored|empty|blank|" + C + r")?\s*cells\b(?!.*\b(?:are|is) (?:not |n't )?(?:empty|blank|zero|\d)\b)(?!.*\b(?:are not|aren't|is not|isn't)\b)(.*)", low)
         )
    if not m:
        return None
    if m.re.pattern.startswith(r"\b(?:how many|count|number of)\b(?: the)? cells (?:of|in)"):
        g = which_grid(ws, m.group(1))
        c = m.group(2)
        v = int(c) if c.isdigit() else (0 if c in ("empty", "blank", "zero") else COLOUR[c])
        return sum(x == v for r in g for x in r)
    if re.search(r"\b(?:rows?|columns?|corners?|top|bottom|left|right|middle|centre|center|half|border|edge)\b", m.group(2)):
        return None                     # a part of the grid: the chart reads "cells in the first column of the output"
    g = which_grid(ws, m.group(2))
    c = m.group(1)
    if c is None:
        return sum(len(r) for r in g)
    if c in ("empty", "blank"):
        return sum(x == 0 for r in g for x in r)
    if re.fullmatch(r"non-?zero|non-black|coloured|colored", c):
        return sum(v != 0 for r in g for v in r)
    v = int(c) if c.isdigit() else COLOUR[c]
    return sum(x == v for r in g for x in r)


@op("grid.rows", ins=("grid",), out="list",
    cues="row rows column first last second numbers values cells all its grid")
def rows(ws, phrase):
    low = phrase.lower()
    m = re.fullmatch(r"(?:the )?(?:numbers|values|cells) in (?:its|the|that) (first|second|third|last) row(?: of .+)?|"
                     r"(?:its|the|the grid's|the output's) (first|second|third|last) row", low)
    if m:
        g = which_grid(ws, low)
        i = {"first": 0, "second": 1, "third": 2, "last": -1}[m.group(1) or m.group(2)]
        return list(g[i])
    if re.fullmatch(r"(?:all )?(?:its|the grid's|the output's|the) (?:numbers|values|cells)(?: in (?:it|the grid|the output))?", low):
        g = which_grid(ws, low)
        return [v for r in g for v in r]
    return None



GRID_SETUP = set("solve do work out find figure apply the a an this that these those it same change rule transformation "
                 "pattern grid grids puzzle puzzles test case input last final new one above below given example examples "
                 "first then now please to after solving solved output answer".split())


@op("arc.setup", ins=("grid_demos",), out="grid", cues="solve apply work find figure do")
def grid_setup(ws, phrase):
    """A clause that only asks for the grid task to be done ("Solve the test case", "Apply the same change to the
    last grid", "After solving the puzzle", "First solve the grid puzzle"): solve it now."""
    if getattr(ws, "cur_level", None) != "clause":
        return None
    words = set(re.findall(r"[a-z]+", phrase.lower()))
    if not words or not words <= GRID_SETUP:
        return None
    ws.stats["grid_setup"] = ws.stats.get("grid_setup", 0) + 1
    return solved(ws)
