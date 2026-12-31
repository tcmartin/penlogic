"""Code as operations: write a function from input/output examples (penlogic-code search and
retrieval, frozen) and run a written function on a workspace value (sandboxed)."""
import re
from flow import Fail
from ws.core import op, Program, Grid
from ws import workers


def program(ws):
    if "program" not in ws.cache:
        ex = ws.inputs.get("examples")
        if not ex:
            raise Fail("no examples")
        r = workers.get("code").call("write", timeout=90, examples=ex, description=ws.rest)
        ws.trace.append(("code", "write", {k: r.get(k) for k in ("source", "error")}))
        ws.cache["program"] = Program(r["code"], r["name"], r.get("source", "")) if r.get("code") else None
    if ws.cache["program"] is None:
        raise Fail("no program fits the examples")
    return ws.cache["program"]


@op("code.write", ins=("examples",), out="program",
    cues="write function program code learn rule examples matches does this")
def write(ws, phrase):
    low = phrase.lower()
    if not re.search(r"\b(?:write|learn|make|build|give)\b.*\b(?:function|program|code|rule)\b|\b(?:function|program|code)\b.*\b(?:for|from|that)\b", low):
        return None
    if re.search(r"\b(?:run|apply|use|evaluate)\b", low):
        return None
    return program(ws)


ARG = r"(?:for|on|to|at|with)\s+(.+)"


@op("code.run", ins=("program",), out="any",
    cues="run apply use evaluate return returns give gives output result function program code it")
def run(ws, phrase):
    low = phrase.lower().strip()
    m = (re.fullmatch(r"(?:what (?:does|will|would) (?:it|the function|the program|the code|f) (?:return|give|output|produce)|"
                      r"(?:what is )?(?:its|the function's|the program's) (?:output|result|value)|"
                      r"(?:run|apply|use|evaluate|call) (?:it|the function|the program|the code|that function|f)|"
                      r"(?:run|apply|use) (?:the )?(?:function|program|code) (?:on|to))\s+" + ARG, low)
         or re.fullmatch(r"(?:what is |what's )?f\((.+)\)(?: in words)?", low))
    if not m:
        return None
    arg_text = phrase.strip()[m.start(m.lastindex):m.end(m.lastindex)]
    arg_text = re.sub(r"^(?:the )?(?:word|input)\s+(?=['\"])", "", arg_text)
    x = ws.sub(arg_text)
    if isinstance(x, Program):        # "run it on that" right after writing it: the value before the program
        x = next((v for v in reversed(ws.flow.hist) if not isinstance(v, Program)), None)
        if x is None:
            raise Fail("nothing to run on")
    if isinstance(x, Grid) or hasattr(x, "raw"):
        raise Fail("cannot run code on that")
    p = program(ws)
    r = workers.get("code").call("run", code=p.code, name=p.name, args=[x])
    ws.trace.append(("code", "run", r))
    if r.get("value") is None:
        raise Fail("program failed")
    return r["value"]


@op("code.show", ins=("program",), out="program", cues="show code function program print display")
def show(ws, phrase):
    if not re.fullmatch(r"(?:show|print|display|give)(?: me)? (?:the|that|its) (?:code|function|program|source)", phrase.lower().strip().rstrip(".?!")):
        return None
    return program(ws)
