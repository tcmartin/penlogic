"""Pass typed values between the chat history, sensors and learned operations."""

import json, re, os
from pipeline import Ctx
from td_ops import execute

IMAGE = r"(?:the |this |that )?(?:image|photo|picture)(?:'s)?(?: label| class| name)?|(?:the |its )?(?:label|class name)"
AUDIO = r"(?:the |this |that )?(?:spoken |recorded |audio )?(?:digit|number)(?!s\b)|(?:the |this )?(?:audio|recording)"
CUT = r"\s*(?:;|(?:,|\.)?\s*\b(?:and then|then|after that|next|finally)\b,?|\s*->)\s*"
PREFIX = r"^(?:start(?:ing)? (?:with|from)|begin with|use|take|given|from)\s+"


def media(messages, text):
    parts = {}
    wanted = set()
    if re.search(r"\b(?:photo|picture|label|image)\b", text, re.I):
        wanted.add("image")
    if re.search(r"\b(?:spoken digit|audio|recording)\b", text, re.I):
        wanted.add("audio")
    for m in reversed(messages):
        if m.get("role") != "user" or not isinstance(m.get("content"), list):
            continue
        current = {}
        for p in m["content"]:
            if not isinstance(p, dict):
                continue
            key = {"image_url": "image", "input_audio": "audio"}.get(p.get("type"))
            if key and (m is messages[-1] or (key in wanted and key not in parts)):
                if key in current:
                    return (
                        None,
                        "Please send one photo or one spoken digit per input type.",
                    )
                current[key] = p
        parts.update(current)
        if wanted.issubset(parts):
            break
    if not parts:
        return {}, None
    try:
        from senses import read_part

        return {k: read_part(p) for k, p in parts.items()}, None
    except ImportError:
        return None, "Image and audio input need NumPy. Photos also need Pillow."
    except Exception:
        return (
            None,
            "I couldn't read that input. Try an inline JPEG, PNG or short mono PCM WAV.",
        )


def source(phrase, ctx, sensed):
    p = re.sub(PREFIX, "", phrase.strip(" ,.?"), flags=re.I)
    for name, pattern in [("image", IMAGE), ("audio", AUDIO)]:
        if name in sensed and re.fullmatch(pattern, p, re.I):
            return sensed[name][0]
    if re.fullmatch(r"-?\d{1,7}", p):
        return int(p)
    if re.fullmatch(r"\[\s*-?\d{1,6}(?:\s*,\s*-?\d{1,6}){0,40}\s*\]", p):
        return list(map(int, re.findall(r"-?\d+", p)))
    literal = re.fullmatch(r"""(?:the word )?["'“‘](.{1,120})["'”’]""", p)
    if literal:
        return literal[1]
    if re.match(r"^my\b", p, re.I):
        return ctx.memory(p)
    if re.fullmatch(r"(?:the )?(?:tool(?:[’\x27]s)? )?[\w ]+", p, re.I) and ctx.tool:
        key = re.sub(r"^(?:the )?(?:tool(?:'s)? )?", "", p.lower()).replace(" ", "_")
        return ctx.tool.get(key)
    if ctx.story and re.match(r"^(?:where|who|what|the room)\b", p, re.I):
        return ctx.story_query(p)
    return None


def plan(text, state, messages, sensed=None, table=None, expand=True):
    if len(text) > 2000:
        return None, []
    sensed = sensed or {}
    tool = {}
    for msg in reversed(messages):
        if msg.get("role") == "tool":
            try:
                obj = json.loads(msg.get("content", ""))
            except (TypeError, ValueError):
                break
            if isinstance(obj, dict):
                tool = obj
            break
    ctx = Ctx(state, state.get("story", []), tool, None, text)
    parts = [
        p.strip(" ,.!?")
        for p in re.split(CUT, text.strip(), flags=re.I)
        if p.strip(" ,.!?")
    ]
    if not parts and sensed:
        return next(iter(sensed.values()))[0], []
    if not 1 <= len(parts) <= 9:
        return None, []
    lead = parts.pop(0)
    value = source(lead, ctx, sensed)
    if sensed and re.fullmatch(
        r"(?:what(?:'s| is| do you see| do you hear)|identify|classify|name|read|recognize|recognise|tell me)(?: (?:in|on|the|this|that|a|an|shown|said|here|it|picture|photo|image|label|audio|recording|spoken|digit|number|object|class|and|is))*",
        lead,
        re.I,
    ):
        value = (sensed.get("image") or sensed["audio"])[0]
    if value is None:
        # Bind a noun phrase embedded in the first instruction.
        for m in re.finditer(r'\b(?:in|of|for|on)\s+|(?=\bmy\b|["“])', lead, re.I):
            v = source(lead[m.end() :], ctx, sensed)
            if v is not None:
                value = v
                parts.insert(0, lead[: m.start()])
                break
    if value is None and sensed:
        value = (sensed.get("image") or sensed["audio"])[0]
        parts.insert(0, lead)
    if not parts and not sensed:
        return None, []
    if type(value) not in (str, list, int) or (
        type(value) == list and (not value or not all(type(a) == int for a in value))
    ):
        return None, []
    if isinstance(value, (str, list)) and len(value) > 256:
        return None, []
    if type(value) == int and abs(value) > 10**9:
        return None, []
    if "audio" in sensed:
        parts = [
            re.sub(
                r"\b(?:the )?(?:spoken digit|spoken number|audio digit)\b",
                str(sensed["audio"][0]),
                p,
                flags=re.I,
            )
            for p in parts
        ]
    return execute(value, parts, table, expand)


def respond(text, state, messages, sensed):
    table = None
    if os.environ.get("PENLOGIC_TD_DB"):
        from teach_td import read

        table = read(os.environ["PENLOGIC_TD_DB"])
    value, steps = plan(text, state, messages, sensed, table)
    if not sensed:
        if value is None:
            return None
        return str(value) + "."
    description = " ".join(
        ("Image" if k == "image" else "Spoken digit")
        + (" looks like " if k == "image" else " sounds like ")
        + str(v)
        + ("" if confident else " (uncertain)")
        + "."
        for k, (v, confident) in sensed.items()
    )
    if value is None:
        return description + " I couldn't resolve the requested steps."
    if not steps:
        return description
    return (
        description
        + (
            " Using those guesses, I get "
            if any(not c for _, c in sensed.values())
            else " I get "
        )
        + str(value)
        + "."
    )
