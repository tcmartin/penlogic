"""Code as operations: write a function from input/output examples (penlogic-code search and
retrieval, frozen) and run a written function on a workspace value (sandboxed)."""
import re
from flow import Fail
from ws.core import op, Program, Grid
from ws import workers
from ws.settings import on


class ICLProgram(Program):
    """A function learned in context by nonneural-icl (no code text): run = icl.api.solve(examples, x)."""

    def __init__(self, desc):
        super().__init__(None, "icl", "icl")
        self.desc = desc

    def __str__(self):
        return f"(learned from the examples: {self.desc})"


def bump(ws, k, n=1):
    ws.stats[k] = ws.stats.get(k, 0) + n


def icl_examples(ws):
    return [(a[0] if len(a) == 1 else list(a), b) for a, b in ws.inputs["examples"]]


def icl(ws, x, examples=None):
    """nonneural-icl's answer for x from the request's examples: dict with answer/confidence/refused/kind."""
    ex = examples if examples is not None else icl_examples(ws)
    if not on("learner"):
        w = workers.get("icl")
        limit = 90 if getattr(w, "warm", False) else 420       # the first word task builds tables; later searches get 90 s
        r = w.call("solve", timeout=limit, examples=ex, query=x)
    else:
        # the learner at the centre (CORE.md): the same ICL search plus the learned library, and the request is
        # stored as an episode for the next sleep
        from core import learner
        w = learner._worker()
        limit = 90 if getattr(w, "warm", False) else 420
        r = learner.solve(ex, x, timeout=limit)
    w.warm = r.get("error") != "timeout"
    ws.trace.append(("icl", "solve", {k: r.get(k) for k in ("answer", "confidence", "refused", "kind", "program", "error")}))
    if r.get("confidence") is not None and not r.get("error"):
        ws.stats["icl_lowconf"] = ws.stats.get("icl_lowconf", 0) + (1 if r["confidence"] < 0.8 else 0)
    ws.stats["icl_calls"] = ws.stats.get("icl_calls", 0) + 1
    return r


def continual(ws, x, examples=None):
    """The continual-learning library (opt-in, WS_ON=continual): asked when ICL refuses; its answers are marked
    'continual' so the arbiter's calibration pool decides whether they may be said."""
    from ws.settings import on
    if not on("continual"):
        return None
    ex = examples if examples is not None else icl_examples(ws)
    r = workers.get("continual").call("solve", timeout=60, examples=ex, query=x)
    ws.trace.append(("continual", "solve", {k: r.get(k) for k in ("answer", "confidence", "refused", "kind", "version", "error")}))
    ws.stats["continual"] = ws.stats.get("continual", 0) + 1
    if r.get("error") or r.get("refused") or r.get("answer") is None:
        return None
    ws.stats["continual_answered"] = ws.stats.get("continual_answered", 0) + 1
    return r


def program(ws):
    if "program" not in ws.cache:
        ex = ws.inputs.get("examples")
        if not ex:
            raise Fail("no examples")
        if on("icl") and on("iclfirst"):
            probe = icl(ws, icl_examples(ws)[0][0])
            if not probe.get("error") and probe.get("kind") and not probe.get("refused"):
                ws.cache["program"] = ICLProgram(probe.get("program"))
                return ws.cache["program"]
        r = workers.get("code").call("write", timeout=90, examples=ex, description=ws.rest)
        ws.trace.append(("code", "write", {k: r.get(k) for k in ("source", "error")}))
        ws.cache["program"] = Program(r["code"], r["name"], r.get("source", "")) if r.get("code") else None
        if ws.cache["program"] is not None:
            bump(ws, "code_search")
        if ws.cache["program"] is None and on("icl"):
            # in-context learning as the second path: is there a mapping that explains the examples,
            # checked by leave-one-out? (probe with the first example's input; the answer is not used)
            probe = icl(ws, icl_examples(ws)[0][0])
            if not probe.get("error") and probe.get("kind") and not probe.get("refused"):
                ws.cache["program"] = ICLProgram(probe.get("program"))
                bump(ws, "code_icl")
                bump(ws, "icl_kind_" + str(probe.get("kind")).replace("+", "_"))
    if ws.cache["program"] is None:
        raise Fail("no program fits the examples")
    return ws.cache["program"]


def run_program(ws, p, x):
    """Run program p on x; ICL programs ask the ICL library; with voting, ICL can overrule the search."""
    if isinstance(p, ICLProgram):
        r = icl(ws, x)
        if r.get("error") or r.get("refused") or r.get("answer") is None:
            c = continual(ws, x)
            if c:
                return c["answer"]
            raise Fail("icl refused")
        return r["answer"]
    r = workers.get("code").call("run", code=p.code, name=p.name, args=[x])
    ws.trace.append(("code", "run", r))
    v = r.get("value")
    if on("icl") and on("vote"):
        a = icl(ws, x)
        if not a.get("error") and not a.get("refused") and a.get("answer") is not None:
            bump(ws, "icl_agree" if a.get("answer") == v else "icl_disagree")
        if (not a.get("error") and not a.get("refused") and a.get("answer") is not None and a.get("answer") != v
                and a.get("confidence", 0) >= 0.75 and a.get("kind") in ("identity", "recognize", "compose")):
            ws.trace.append(("vote", "icl overrules search", f"{v!r} -> {a['answer']!r}"))
            ws.stats["vote_overrule"] = ws.stats.get("vote_overrule", 0) + 1
            return a["answer"]
    if v is None:
        raise Fail("program failed")
    return v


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
    FN = r"(?:it|this|that|the function|the program|the code|the rule|this rule|that rule|the same rule|the pattern|" \
         r"that function|this function|the mapping|[a-z]|the same function|the learned rule)"
    m = (re.fullmatch(r"(?:what (?:does|will|would|do) " + FN + r" (?:return|give|output|produce|make|turn into|map to|become)|"
                      r"(?:what is )?(?:its|the function's|the program's|the rule's) (?:output|result|value|answer)|"
                      r"(?:now |then )?(?:run|apply|use|evaluate|call|feed|try|put|pass) " + FN + r"|"
                      r"(?:run|apply|use) (?:the )?(?:function|program|code|rule) (?:on|to))\s+" + ARG, low)
         or re.fullmatch(r"(?:now |then )?(?:feed|give|pass|put) (.+?) (?:to|into|through) " + FN, low)
         or re.fullmatch(r"(?:what is |what's )?[a-z]\((.+)\)(?: in words)?", low))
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
    return run_program(ws, program(ws), x)


@op("code.show", ins=("program",), out="program", cues="show code function program print display")
def show(ws, phrase):
    if not re.fullmatch(r"(?:show|print|display|give)(?: me)? (?:the|that|its) (?:code|function|program|source)", phrase.lower().strip().rstrip(".?!")):
        return None
    return program(ws)


@op("seq.next", ins=("text",), out="number", cues="next comes follows sequence pattern series term number after")
def next_term(ws, phrase):
    """'the next number in 2, 5, 11, 23', 'what comes next: 3, 6, 12, 24' -> nonneural-icl's predict_next."""
    from ws.settings import off
    if off("icl"):
        return None
    low = phrase.lower().strip()
    m = re.fullmatch(r"(?:what (?:is|'s) |find |give me )?(?:the )?(?:next (?:number|term|value|one|element)|number that comes next|term that comes next)"
                     r"(?: (?:in|of|after|for))?(?: the (?:sequence|series|pattern|list))?:?\s*(.+)|what (?:comes|number comes) (?:next|after)(?: in)?(?: the (?:sequence|series|pattern|list))?:?\s*(.+)"
                     r"|(?:continue|extend) (?:the (?:sequence|series|pattern|list) )?:?\s*(.+)", low)
    if not m:
        return None
    body = next(g for g in m.groups() if g)
    nums = re.findall(r"-?\d+(?:\.\d+)?", body)
    if len(nums) < 3 or re.search(r"[a-z]{3,}", re.sub(r"\b(?:and|then)\b", "", body)):
        v = ws.sub(body)
        if not isinstance(v, list) or len(v) < 3:
            return None
        seq = v
    else:
        seq = [int(x) if re.fullmatch(r"-?\d+", x) else float(x) for x in nums]
    r = workers.get("icl").call("next", timeout=420, seq=seq)
    ws.trace.append(("icl", "next", r))
    ws.stats["icl_calls"] = ws.stats.get("icl_calls", 0) + 1
    if r.get("error") or r.get("refused") or r.get("answer") is None:
        raise Fail("no rule for the sequence")
    return r["answer"]



SETUP = set("learn figure work out find write code make build get infer discover crack deduce up the a an this that these those "
            "it rule function program pattern mapping examples example from above below given following secret word game "
            "same then first now please here is s there what transformation shown f g h code".split())


@op("code.setup", ins=("examples",), out="program", cues="learn write figure work code make find crack solve use apply")
def setup(ws, phrase):
    """A clause that only sets the task up ("Learn this from the examples", "Figure out f", "Code this up",
    "Examples of a secret code", "Here's a word rule"): learn the function now."""
    from ws.board import words_of
    if getattr(ws, "cur_level", None) != "clause":
        return None
    words = set(re.findall(r"[a-z]+", phrase.lower()))
    if not words or not words <= SETUP or re.search(r"\b(?:grid|puzzle|output)\b", phrase, re.I):
        return None
    ws.stats["setup"] = ws.stats.get("setup", 0) + 1
    return program(ws)
