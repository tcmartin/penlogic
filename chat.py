"""PenLogic chat: a rule-based conversational agent with tool calls. No neural network runs.

    python -S chat.py                 talk in the terminal ("[image: photo.jpg]" or "[audio: clip.wav]" attaches a file)
    python -S chat.py --serve 18090   OpenAI-compatible /v1/chat/completions

Each user turn goes to the first module that claims it: tool calls, tool results,
memory, stories, list rules, logic and arithmetic, small talk. Otherwise it says
what it cannot do instead of guessing.
"""

import os
import json, re, sys, time, uuid
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import tools  # noqa: E402

_bbh = None


def bbh():
    """Load the BBH rule solver from bbh/ without clashing with PenLogic's solve.py."""
    global _bbh
    if _bbh is None:
        import importlib.util
        sys.path.insert(0, str(HERE / "bbh"))
        try:
            spec = importlib.util.spec_from_file_location("bbh_solve", HERE / "bbh" / "solve.py")
            _bbh = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_bbh)
        finally:
            sys.path.remove(str(HERE / "bbh"))
    return _bbh


# ------------------------------------------------------------------ memory

FACTS = [
    (r"\b(?i:my name is) ([A-Z][\w'-]+(?: [A-Z][\w'-]+)?)", "name"),
    (r"\b(?i:call me|i'm called|i am called) ([A-Z][\w'-]+)", "name"),
    (r"(?:^|[,.!?]\s*|\b(?i:hi|hello|hey),?\s+)(?i:i'm|i am) (?!(?:Sorry|Fine|Good|Great|Okay|Ok|Here|Back|Not|So|Just|Very|Really|Happy|Glad|Tired|Busy|Done|Ready|Sure|From|In|At)\b)([A-Z][a-z][\w'-]*)(?=\s*(?:[.,!?]|$|and\b))", "name"),
    (r"\b(?i:i(?: currently)? live in) ([A-Z][\w'-]*(?: [A-Z][\w'-]*)*)", "home"),
    (r"\b(?i:i'm from|i am from) ([A-Z][\w'-]*(?: [A-Z][\w'-]*)*)", "origin"),
    (r"\bi work (?:as an?|at) ([\w .'-]+?)(?:[.,!?]|$)", "work"),
    (r"\bmy favou?rite (\w+(?: \w+)?) is ([\w .'-]+?)(?:[.,!?]|$)", "favorite"),
    (r"\bi(?: really)? (like|love|enjoy|hate|dislike|adore|detest|loathe|can't stand|cannot stand|don't like) ([\w'-]+(?: [\w'-]+){0,3}?)(?=\s+(?:but|and|though|although|while|whereas)\b|[.,!?;]|$)", "taste"),
    (r"\bmy birthday is (?:on )?([\w ,]+?)(?:[.!?]|$)", "birthday"),
    (r"\bi(?:'m| am) (\d{1,3}) years old", "age"),
]
ASK = [
    (r"\bwhat(?:'s| is) my name|\bwho am i\b|\bdo you (?:know|remember) my name", "name", "Your name is {}."),
    (r"\bwhere do i live|\bwhere(?:'s| is) my home", "home", "You live in {}."),
    (r"\bwhere am i from", "origin", "You're from {}."),
    (r"\bwhere do i work|\bwhat(?:'s| is) my job|\bwhat do i do for (?:a )?(?:living|work)", "work", "You work {}."),
    (r"\bhow old am i", "age", "You're {}."),
    (r"\bwhen is my birthday", "birthday", "Your birthday is {}."),
]


def remember(state, text):
    import asks
    said = []
    text = " ".join(x for x in asks.sentences(re.sub(r";\s*", ". ", text)) if not re.search(r"(?i)\b(?:whether|if)\b|^\W*(?:(?:please|kindly)\s+)?(?:what|how|which|who|where|is|are|does|do|can|could|would|state|tell|give|say|show)\b", x))     # facts, not requests
    for pat, key in FACTS:
        for m in re.finditer(pat, text, 0 if key in ("name", "home", "origin") else re.I):
            if key == "favorite":
                state["facts"].setdefault("favorite", {})[m.group(1).lower()] = m.group(2).strip()
                said.append(f"your favorite {m.group(1).lower()} is {m.group(2).strip()}")
            elif key == "taste":
                state["facts"].setdefault("taste", []).append((m.group(1).lower(), m.group(2).strip()))
                said.append(f"you {m.group(1).lower()} {m.group(2).strip()}")
            else:
                v = m.group(1).strip()
                if key == "age":
                    v = f"{v} years old"
                if key == "work":
                    v = ("as " if "work as" in text.lower() else "at ") + v
                state["facts"][key] = v
                said.append({"name": f"your name is {v}", "home": f"you live in {v}", "origin": f"you're from {v}",
                             "work": f"you work {v}", "age": f"you're {v}", "birthday": f"your birthday is {v}"}[key])
    asks.remember(state, text)
    return said


def recall(state, text):
    low = text.lower()
    for pat, key, form in ASK:
        if re.search(pat, low):
            v = state["facts"].get(key)
            return form.format(v) if v else "You haven't told me that yet."
    m = re.search(r"what(?:'s| is) my favou?rite (\w+(?: \w+)?)\??", low)
    if m:
        v = state["facts"].get("favorite", {}).get(m.group(1))
        return f"Your favorite {m.group(1)} is {v}." if v else "You haven't told me that yet."
    if re.search(r"what do (?:you know|you remember) about me|what have i told you", low):
        f = state["facts"]
        parts = [form.format(f[k]).rstrip(".") for _, k, form in ASK if k in f]
        parts = [p[0].lower() + p[1:] for p in parts]
        parts += [f"your favorite {k} is {v}" for k, v in f.get("favorite", {}).items()]
        parts += [f"you {a} {b}" for a, b in f.get("taste", [])]
        return ("Here's what you've told me: " + "; ".join(parts) + ".") if parts else "You haven't told me anything about yourself yet."
    m = re.search(r"\bdo i (like|love|enjoy|hate) ([\w .'-]+?)\??$", low)
    if m:
        for a, b in state["facts"].get("taste", []):
            if b.lower() == m.group(2).strip():
                return f"Yes, you told me you {a} {b}."
        return "You haven't told me."
    return None


# ------------------------------------------------------------------ stories

STORY_Q = re.compile(r"^(?:where (?:is|was)|what is \w+ carrying|who (?:gave|received|has)|what did \w+ give|how many objects|is \w+ in the)\b", re.I)
EVENT = re.compile(r"^[A-Z][a-z]+(?: and [A-Z][a-z]+)? (?:\w+ed|went|took|got|put|left|gave|ran|moved|is|are|was|were|picked|dropped|grabbed|journeyed|travelled|traveled|handed|passed|received|discarded)\b")


def story(state, text):
    sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s.strip()]
    new = [s for s in sents if EVENT.match(s) and not s.endswith("?")]
    state["story"].extend(new)
    qs = [s for s in sents if s.endswith("?") and STORY_Q.match(s)]
    if not qs:
        return "Got it." if new and len(new) == len(sents) else None
    if not state["story"]:
        return None
    from events import reason
    out = []
    for q in qs:
        a, _ = reason(" ".join(state["story"] + [q]))
        if not a or a == "Unknown":
            out.append("I can't tell from what you've told me.")
            continue
        m = re.match(r"where (?:is|was) (?:the )?(\w+)", q, re.I)
        if m:
            thing = m.group(1)
            thing = thing if thing[0].isupper() else "The " + thing
            out.append(f"{thing} is in the {a}.")
        else:
            out.append(a)
    return " ".join(x[0].upper() + x[1:] + ("" if x.endswith(".") else ".") for x in out)


# ------------------------------------------------------------------ lists

def list_rule(state, text):
    pairs = re.findall(r"\[([\d,\s]*)\]\s*(?:->|→|=>|becomes|gives|maps to)\s*\[([\d,\s-]*)\]", text)
    if len(pairs) < 2:
        return None
    from fragments import fragmented
    from learned import TEMPLATES
    from induction import run
    conv = lambda s: tuple(int(x) for x in re.findall(r"-?\d+", s))
    demos = tuple((conv(a), conv(b)) for a, b in pairs)
    program = fragmented(demos, TEMPLATES, 6)
    rest = text[text.rfind("]") + 1:] if False else re.sub(r"\[[\d,\s]*\]\s*(?:->|→|=>|becomes|gives|maps to)\s*\[[\d,\s-]*\]", "", text)
    queries = [conv(q) for q in re.findall(r"\[([\d,\s]*)\]", rest)]
    if not program:
        import recurrence
        rule = recurrence.learn(demos)
        if not rule:
            return "I can't tell what the rule is: none I know fits all of those examples."
        desc = "output[i] = " + recurrence.describe(rule)
        if not queries:
            return f"The rule I found is {desc}."
        return f"The rule I found is {desc}. " + " ".join(f"{list(q)} gives {list(recurrence.apply(rule, q))}." for q in queries)
    desc = " + ".join(program)
    if len(demos) >= 3 and os.environ.get("PENLOGIC_CORE", "1") != "0":
        # one decision rule (CORE.md 2.5): a rule found from the examples must also be found without each one and
        # predict it (leave-one-out); otherwise it is likely a coincidence of fragments
        for i in range(len(demos)):
            p = fragmented(demos[:i] + demos[i + 1:], TEMPLATES, 6)
            try:
                ok = bool(p) and tuple(run(p, demos[i][0])) == tuple(demos[i][1])
            except Exception:
                ok = False
            if not ok:
                return "I can't tell what the rule is: what fits all of those examples doesn't predict each one from the others."
    if not queries:
        return f"The rule I found is `{desc}` (Python, with x as the input list)."
    return f"Using the rule `{desc}`: " + " ".join(f"{list(q)} gives {list(run(program, q))}." for q in queries)


# ------------------------------------------------------------------ logic, maths, dates

def arithmetic(text):
    m = re.search(r"(?:what(?:'s| is)|calculate|compute|evaluate|work out)?\s*([-+*/().\d\s^x×÷]+[-+*/^x×÷][-+*/().\d\s^x×÷]+)\s*(?:=|\?|$)", text, re.I)
    if not m or not re.search(r"\d\s*[-+*/^x×÷]\s*[\d(]", m.group(1)):
        return None
    expr = m.group(1).replace("^", "**").replace("×", "*").replace("÷", "/").replace("x", "*")
    if not re.fullmatch(r"[-+*/().\d\s]+", expr):
        return None
    try:
        import ast, operator as op
        ops = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.USub: op.neg, ast.UAdd: op.pos}

        def ev(n):
            if isinstance(n, ast.Constant):
                return n.value
            if isinstance(n, ast.BinOp):
                if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                    raise ValueError
                return ops[type(n.op)](ev(n.left), ev(n.right))
            if isinstance(n, ast.UnaryOp):
                return ops[type(n.op)](ev(n.operand))
            raise ValueError
        v = ev(ast.parse(expr.strip(), mode="eval").body)
    except Exception:
        return None
    if isinstance(v, float):
        v = round(v, 10)
        v = int(v) if v == int(v) else v
    return f"{m.group(1).strip()} = {v}"


def relative_day(text):
    low = text.lower()
    m = re.search(r"what (?:day|date) (?:is|was|will it be) (today|tomorrow|yesterday)|what(?:'s| is) (?:the date|today's date)", low)
    if not m:
        return None
    d = date.today() + timedelta(days={"tomorrow": 1, "yesterday": -1}.get(m.group(1) or "today", 0))
    return d.strftime("%A, %B %-d, %Y") + "."


def logic(text):
    s = bbh()
    q = text.strip()
    if not any(re.search(r, q, re.S if "lies" in r else 0) for r, _ in s.ROUTES):
        return None
    trace = []
    a = s.solve(q, trace)
    if trace:
        return None
    return f"The answer is {a}."


# ------------------------------------------------------------------ words (from the models' embeddings)

def synonym(text):
    m = re.search(r"\b(?:synonyms?|another word|other words?|similar words?) (?:for|to|of) ['\"]?([a-z]+)['\"]?", text, re.I)
    if not m:
        return None
    w = m.group(1).lower()
    if w in ("that", "this", "it", "which", "these", "those", "them"):
        return None
    import json as _j
    raw = _j.loads((HERE / "weights-neighbors.json").read_text())
    ns = [v for v, _ in raw.get(w, [])]
    if not ns:
        return f"I don't have \"{w}\" in my word list."
    from pipeline import anto
    good = [v for v in ns if not v.startswith(w[:4]) and not re.match(r"(?:un|in|im|dis|non)" + re.escape(w[:4]), v) and not anto(w, v)]
    if not good:
        return f"I couldn't find a clear synonym for \"{w}\"."
    many = re.search(r"synonyms|words", text, re.I)
    return (f"Some words close to \"{w}\": " + ", ".join(good[:4]) + ".") if many else f"A synonym for \"{w}\" is \"{good[0]}\"."


# The one-skill guard (moved from asks.py on Dec 31: it routes chat modules and is not part of the grammar)
SKILLS = [r"synonym|another word|\bmeans?\b|same as|closest in meaning|opposite|antonym|plural|past tense", r"\[", r"carrying|holding|\broom\b", r"\bmy (?:favou?rite|name|age|birthday|job)|\bi (?:said|like|love|hate)",
          r"\bdays\b|weekday|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b \d|\d{4}-\d\d", r"truth|liars?\b|honest|knights?|knaves?",
          r"\b(?:add|subtract|multiply|divide|plus|minus|times|sum|product|difference|even|odd|divisible|multiple|digit)", r"letters?\b|vowels?|backwards|reverse|capitals|in words|spell|caps\b"]


def many(text, skills=1):
    """Does the message ask several things or need several skills? Then no one-skill module answers."""
    import asks
    req = " ".join(x for x in asks.sentences(text) if not asks.context(x))
    n = req.count("?") + len(re.findall(r"\(\d\)|\b(?:two|three|both|one more)\b(?: questions?|:)?|\balso\b", req, re.I))
    return n > 1 or skills and sum(bool(re.search(p, req, re.I)) for p in SKILLS) > 1


# ------------------------------------------------------------------ small talk

SMALL = [
    (r"^(?:hi|hello|hey|hiya|howdy|good (?:morning|afternoon|evening))\b[\s!.,]*(?:there)?[\s!.]*$", lambda st: f"Hello{', ' + st['facts']['name'] if st['facts'].get('name') else ''}! What can I do for you?"),
    (r"^(?:thanks|thank you|thx|cheers)\b", lambda st: "You're welcome."),
    (r"^(?:bye|goodbye|see you|good night)\b", lambda st: "Goodbye!"),
    (r"\bhow are you\b", lambda st: "I'm a program, so I don't have feelings, but everything's working. How can I help?"),
    (r"\bwho are you\b|\bwhat are you\b|\byour name\b", lambda st: "I'm PenLogic, a Python program built from hand-written rules. No neural network runs when I answer."),
    (r"\bwhat can you do\b|\bhelp\b$|\bcapabilities\b", lambda st: (
        "I can call tools you give me, remember what you tell me about yourself, follow short stories about people "
        "moving and handing things over, find rules behind number lists, solve logic puzzles, swaps, dates and arithmetic. "
        "I can also answer from a passage or my local encyclopedia, summarize text, and write short poems.")),
    (r"^(?:ok|okay|cool|nice|great|got it|sure|alright)[.!]*$", lambda st: "Okay."),
]


def small_talk(state, text):
    low = text.strip().lower()
    for pat, reply in SMALL:
        if re.search(pat, low):
            return reply(state)
    return None


# ------------------------------------------------------------------ tool results

def describe_result(content):
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return f"The tool returned: {str(content).strip()}"
    if isinstance(data, dict):
        if "error" in data:
            return f"The tool reported an error: {data['error']}"
        parts = []
        for k, v in list(data.items())[:8]:
            if isinstance(v, (dict, list)):
                v = json.dumps(v)[:120]
            parts.append(f"{k.replace('_', ' ')}: {v}")
        return "Here's what came back: " + ", ".join(parts) + "."
    if isinstance(data, list):
        return f"The tool returned {len(data)} item{'s' if len(data) != 1 else ''}: " + ", ".join(json.dumps(x)[:80] for x in data[:5]) + ("…" if len(data) > 5 else "")
    return f"The tool returned {data}."


# ------------------------------------------------------------------ agent

def new_state():
    return {"facts": {}, "story": []}


def respond(messages, tools_spec=None, state=None):
    """One chat turn. Every turn is written to the one episode memory (core/memory.py)."""
    _ROUTE.clear()
    out, calls = _respond(messages, tools_spec, state)
    plog = os.environ.get("PENLOGIC_PATTERN_LOG")
    if plog:        # scoring runs: which decision pattern produced each reply (a hash of the reply, no text)
        import hashlib
        ev = _ROUTE.get("evidence") or {}
        with open(plog, "a") as fh:
            fh.write(json.dumps({"h": hashlib.sha256(str(out).encode()).hexdigest()[:16],
                                 "pattern": ev.get("pattern") or _ROUTE.get("route") or "chat"}) + "\n")
    if os.environ.get("PENLOGIC_MEMORY", "1") != "0":
        try:
            from core import memory
            last = messages[-1] if messages else {}
            text = last.get("content")
            if isinstance(text, list):
                text = " ".join(x.get("text", "") for x in text if isinstance(x, dict)) + " [attachment]"
            memory.record(role=last.get("role"), text=str(text)[:4000], reply=str(out)[:4000], calls=calls,
                          turns=len(messages), **_ROUTE)
        except Exception:
            pass
    return out, calls


_ROUTE = {}


def _respond(messages, tools_spec=None, state=None):
    """A request given by values goes to the core first; then a supplied passage or explicit writing request takes
    priority over parsing its contents."""
    from conversation import explicit, general
    last = messages[-1] if messages else {}
    if not tools_spec and last.get("role") == "user" and isinstance(last.get("content"), str):
        fb = _feedback(messages)
        if fb:
            return fb, []
        dfn = _defined(messages)
        if dfn:
            return dfn, []
        try:
            from core.lists import answer as list_answer
            r = list_answer(messages)
        except Exception as e:
            r = None
            _ROUTE["core_error"] = f"{type(e).__name__}: {e}"[:200]
        if r:
            _ROUTE.update(r[1])
            return r[0], []
        core = _core(last["content"])
        if core:
            return core, []
    if not tools_spec and not (isinstance(last.get("content"), str) and _ws_claims(last["content"])):
        # a request given by grids, examples or a word problem is the workspace's, not a passage to read
        out = explicit(messages)
        if out:
            return out, []
    out, calls = _structured(messages, tools_spec, state)
    if not calls and not tools_spec and out.startswith("I can't answer") and os.environ.get("PENLOGIC_CORE", "1") != "0":
        try:
            _site()
            from core.facts import answer as fact
            from core.recall import answer as recall
            r = recall(messages)
            if not (r and r[0]):
                r = fact(messages) or r
            if not (r and r[0]) and isinstance(messages[-1].get("content"), str):
                from core.maths import answer as maths
                r = maths(messages[-1]["content"]) or r
        except Exception as e:
            r = None
            _ROUTE["core_error"] = f"{type(e).__name__}: {e}"[:200]
        if r:
            _ROUTE.update(r[1])
            if r[0]:
                return r[0], []
    if not calls and not tools_spec and out.startswith("I can't") and os.environ.get("PENLOGIC_CORE", "1") != "0" \
            and not _ROUTE.get("picked") and isinstance(messages[-1].get("content"), str):
        picked = _pick(messages)
        if picked:
            return picked, []
    if not calls and not tools_spec and out.startswith("I can't answer"):
        evidence = general(messages)
        if evidence:
            return evidence, []
        if out.startswith("I can't answer that. I'm a rule-based"):
            out = "I can't answer that reliably. If you paste a passage, I can look for the answer in it."
    return out, calls


def _structured(messages, tools_spec=None, state=None):
    """Return (text, tool_calls). tool_calls is a list of {"name", "arguments"}."""
    import spot
    messages = [dict(m, content=spot.norm(m["content"])) if m.get("role") == "user" and isinstance(m.get("content"), str) else m for m in messages]
    state = state if state is not None else replay(messages[:-1])
    last = messages[-1]
    if last.get("role") == "tool":
        results = [m for m in reversed(messages) if m.get("role") == "tool"]
        texts = [describe_result(m.get("content")) for m in reversed(results[:4])]
        return " ".join(texts), []
    text = last.get("content") or ""
    if isinstance(text, list):
        text = " ".join(x.get("text", "") for x in text if isinstance(x, dict))
    if re.match(r"^/(?:sleep|library|episodes|ops)\b", text):
        _site()
        from core.chat import command as core_command
        _ROUTE["route"] = "core:command"
        return core_command(text), []
    if re.match(r"^/(?:infer|ask|grid|choice|boxes|python|shelves|risk19|go19|go|chess)(?: |$)",text):
        from commands import command
        return command(text),[]
    if isinstance(last.get("content"),list) or _ws_claims(text):
        _site()
        out = _workspace(messages, text)       # the shared workspace (ws/): vision, speech, maths, code, ARC
        if out:
            return out, []
    if isinstance(last.get("content"),list) or re.search(r"\b(?:photo|picture|label|image|spoken digit|recording|audio)\b",text,re.I):
        _site()
        from combine import media, respond as multimodal
        sensed,error=media(messages,text)
        if error:return error,[]
        if sensed:return multimodal(text,state,messages,sensed),[]
    if tools_spec:
        funcs = [t["function"] if "function" in t else t for t in tools_spec]
        calls = tools.predict([{"role": "user", "content": text}], funcs)
        if calls:
            return "", calls
    composed = cross(messages, state, text)
    if composed:
        remember(state, text)
        return composed, []
    import asks
    if many(text, 0):
        return "I can't answer all of that, so I won't answer part of it.", []
    if re.search(r"\b(?:then|after that|next|finally)\b|;", text,re.I):
        from combine import respond as learned
        result=learned(text,state,messages,{})
        if result:return result,[]
    guard = many(text)
    for k, step in enumerate((recall, lambda st, t: list_rule(st, t), lambda st, t: logic(t), lambda st, t: arithmetic(t),
                 lambda st, t: relative_day(t), lambda st, t: synonym(t), story, small_talk)):
        if guard:     # (the list-rule module used to be exempt; on varied phrasing it answered one step of many)
            continue
        if k == 7 and (asks.TOPIC.search(text) or len(text.split()) > 8) or k == 0 and sum(not asks.filler(x) for x in __import__("flow").split_clauses(text)) > 1:
            continue          # small talk and memory recall answer one thing: not when the message asks for more
        out = step(state, text)
        if out:
            noted = remember(state, text)
            return out, []
    if guard:
        return "I can't answer all of that, so I won't answer part of it.", []
    noted = remember(state, text)
    if noted:
        return "Got it: " + "; ".join(noted) + ".", []
    out = _workspace(messages, text)
    if out:
        return out, []
    if tools_spec:
        return "None of the tools you gave me fit that request, and I can't answer it on my own.", []
    return "I can't answer that. I'm a rule-based program without general knowledge, so I only handle the things listed under \"what can you do\".", []


def _site():
    """The core runs with -S (no site-packages) for speed; attachments, grids and solver calls need NumPy,
    SciPy and Pillow, so turn site-packages on the first time a request needs them."""
    if sys.flags.no_site and not getattr(_site, "done", False):
        import site
        site.main()
        _site.done = True


def _core(text):
    """The unified core (core/): a request given by values (examples, grids, a sequence, code to run) is read,
    solved by the learner / grid search / execution and answered only when the decision rule says so."""
    if os.environ.get("PENLOGIC_CORE", "1") == "0":
        return None
    try:
        from core.read import read
        task = read(text)
        if task is None or not task.safe and task.kind not in ("examples", "grid"):
            return None
        _site()
        from core.chat import answer          # (an unsafe task with examples is only noted for the learner)
        r = answer(text)
    except Exception as e:
        _ROUTE["core_error"] = f"{type(e).__name__}: {e}"[:200]
        return None
    if r is None:
        return None
    reply, info = r
    _ROUTE.update(info)
    return reply


def _defined(messages):
    """A word the user defined earlier in the conversation, applied now (core/define.py); or the definition itself."""
    if os.environ.get("PENLOGIC_CORE", "1") == "0" or len(messages) > 40:
        return None
    try:
        from core import define
        text = messages[-1].get("content") or ""
        if define.is_definition(text) and not define.use(messages, lambda m: _respond(m)[0]):
            d = define.definition(text)
            _ROUTE["route"] = "core:define"
            return f"Got it: to {d.group(1)}{' a ' + d.group(2) if d.group(2) else ''}, {d.group(3).rstrip('.')}."
        r = define.use(messages, lambda m: _respond(m)[0])
    except Exception as e:
        _ROUTE["core_error"] = f"{type(e).__name__}: {e}"[:200]
        return None
    if not r:
        return None
    _ROUTE.update(r[1])
    return r[0]


def _pick(messages):
    """The request inside a rambling message (core/pick.py): retry the turn from each place a request could start,
    with chatter also removed from earlier turns; the first reply that isn't a refusal is the answer."""
    from core import pick
    text = messages[-1]["content"]
    tries = pick.starts(text)
    if not tries:
        return None
    hist = [dict(m, content=pick.strip(m["content"])) if m.get("role") == "user" else m for m in messages[:-1]]
    for t in tries:
        _ROUTE.clear()
        _ROUTE["picked"] = True
        out, calls = _respond(hist + [dict(messages[-1], content=t)])
        if not calls and out and not out.startswith("I can't") and "can't answer" not in out[:60]:
            _ROUTE.update(route=_ROUTE.get("route") or "chat", picked=t[:80])
            return out
    _ROUTE.clear()
    return None


def _feedback(messages):
    """'That's right' / 'no, it's X' after a core answer becomes a labelled episode for the learner."""
    if os.environ.get("PENLOGIC_CORE", "1") == "0":
        return None
    try:
        from core.chat import YES, NO, feedback
        t = messages[-1].get("content") or ""
        if not (YES.match(t) or NO.match(t)):
            return None
        _site()
        r = feedback(messages)
    except Exception as e:
        _ROUTE["core_error"] = f"{type(e).__name__}: {e}"[:200]
        return None
    if r:
        _ROUTE["route"] = "core:feedback"
    return r


def _ws_claims(text):
    if not re.search(r"\d|->|→|=>", text or ""):
        return False                      # grids, examples and word problems all carry numbers or arrows
    _site()                               # the extractors need the workspace's imports (they failed silently under -S)
    try:
        from ws.chat_hook import claims
        if claims(text):
            return True
    except Exception:
        pass
    from core.read import read          # the core's reader knows more layouts (compact grid rows, f(x) = y ...)
    t = read(text)
    return t is not None and t.kind in ("grid", "examples", "sequence")


def _workspace(messages, text):
    _site()
    try:
        from ws.chat_hook import respond as ws_respond
    except Exception:
        return None
    return ws_respond(messages, text)


def cross(messages, state, text):
    """Questions that need several modules: parse them with the value grammar in flow.py (via asks.py)."""
    import asks, flow, dialog
    remember(state, text)

    def ask(ms, t):  # the core on a rewritten conversation: the last user turn replaced by t
        ms = ms[:-1] + [dict(ms[-1], content=t)]
        return asks.cross(ms, state, t, flow, EVENT, FACTS)
    if os.environ.get("NO_DIALOG"):
        return asks.cross(messages, state, text, flow, EVENT, FACTS)
    r = dialog.handle(messages, state, ask) or asks.cross(messages, state, text, flow, EVENT, FACTS)
    if r is None and not os.environ.get("NO_CALC"):  # the core refused: search compositions of the tool records
        recs, said = [], [m.get("content") or "" for m in messages if m.get("role") == "assistant" and m.get("content")]
        for m in messages:
            try:
                recs += [json.loads(m["content"])] if m.get("role") == "tool" else []
            except (ValueError, TypeError):
                pass
        prev = dialog.nums(said[-1])[-1:] if said else []
        r = dialog.calc([d for d in recs if isinstance(d, dict)], text, prev[0] if prev else None) if recs else None
    return r


def replay(history):
    state = new_state()
    for m in history:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            remember(state, m["content"])
            for s in re.split(r"(?<=[.?!])\s+", m["content"].strip()):
                if EVENT.match(s) and not s.endswith("?"):
                    state["story"].append(s)
    return state


def qwen_format(calls):
    """The <tool_call> text format used by Qwen3.5, Qwen3.8 and Qwen4 chat templates."""
    out = []
    for c in calls:
        body = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in c["arguments"].items())
        out.append(f"<tool_call>\n<function={c['name']}>\n{body}</function>\n</tool_call>")
    return "\n".join(out)


def completion(body):
    text, calls = respond(body.get("messages", []), body.get("tools"))
    msg = {"role": "assistant", "content": text or None}
    if calls:
        msg["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                              "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in calls]
    return {"id": "chatcmpl-" + uuid.uuid4().hex[:12], "object": "chat.completion", "created": int(time.time()),
            "model": "penlogic", "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


def serve(port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length", 0))
            if n > 2_000_000:
                self.send_error(413)
                return
            try:
                body = json.loads(self.rfile.read(n))
                out = json.dumps(completion(body)).encode()
            except Exception as e:
                self.send_error(400, str(e)[:200])
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                out = json.dumps({"object": "list", "data": [{"id": "penlogic", "object": "model"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)
            else:
                self.send_error(404)

        def log_message(self, *a):
            pass

    print(f"PenLogic chat on http://127.0.0.1:{port}/v1/chat/completions", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


ATTACH = re.compile(r"\[(image|audio):\s*([^\]]+?)\s*\]", re.I)


def attach(line):
    """Terminal chat: "[image: photo.jpg]" or "[audio: clip.wav]" in a line sends that file as an attachment,
    the same content parts the server accepts (image_url / input_audio)."""
    import base64
    found = ATTACH.findall(line)
    if not found:
        return line
    parts = [{"type": "text", "text": ATTACH.sub("", line).strip()}]
    for kind, path in found:
        data = base64.b64encode(Path(path).expanduser().read_bytes()).decode()
        if kind.lower() == "image":
            mime = "png" if path.lower().endswith(".png") else "jpeg"
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{data}"}})
        else:
            parts.append({"type": "input_audio", "input_audio": {"data": data, "format": "wav"}})
    return parts


def repl():
    from procedures import load, save
    path = sys.argv[sys.argv.index("--history")+1] if "--history" in sys.argv else None
    history, state = load(path), new_state()
    print("PenLogic chat. Ctrl-D to quit.")
    while True:
        try:
            line = input("you> ").strip()
        except EOFError:
            print()
            return
        if not line:
            continue
        try:
            content = attach(line)
        except OSError as e:
            print("penlogic> I couldn't open that file:", e)
            continue
        history.append({"role": "user", "content": content})
        text, calls = respond(history, None, state)
        save(path, line, text)
        history.append({"role": "assistant", "content": text})
        print("penlogic>", text)


if __name__ == "__main__":
    if "--compact" in sys.argv:
        table = HERE.resolve().parent / "fold-v2" / "chat.plc"
        if not table.is_file():
            sys.exit("Missing compact table at " + str(table))
        os.environ["PENLOGIC_FOLD"] = str(table)
    if "--serve" in sys.argv:
        serve(int(sys.argv[sys.argv.index("--serve") + 1]))
    else:
        repl()
