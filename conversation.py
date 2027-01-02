"""Open-ended chat routes. Nothing here executes instructions in retrieved passages."""

import re, random
from reader import summarize, content, sentences, words
from reference import answer, last_source, evidence

POEM = r"(?:(?:please|could you|would you|can you) )?(?:(?:write|make|compose|give|create)(?: me)? )?(?:a |an )?(?:(?:short|little|brief|four.line|4.line|free verse) )?(?:poem|verse) (?:on|for|about) (.{1,90})"
SUM = r"(?:please )?(?:summari[sz]e|sum up|give me (?:a )?(?:brief |short )?summary of|tl;?dr)\b"
SOURCE = r"(?:passage|context|source|notes?|article|document|text)"
ASK = r"(?:who|how|when|where|why|what|which|whose|explain|describe|define|tell me|compare)\b"
FOLLOW = r"(?:it|its|that|there|they|their|he|she|him|her|his|them|this)\b"
PRIVATE = r"\b(?:my|our|your|you|me|we|i|mine|yours|tool|function|image|photo|picture|recording|audio|attachments?|grid|digits?|letters?|vowels?|consonants?|synonym|antonym|word count|uppercase|lowercase|reverse|sort|largest number|previous answer)\b"
CURRENT = r"\b(?:current(?:ly)?|latest|today|tomorrow|yesterday|tonight|recent|now|live|forecast|weather|price|safe(?:ty)?|dosage|dose|diagnose|treatment|invest|legal advice)\b"


def verse(topic, seed):
    """A small free verse grammar. Topic changes the setting, sensory detail and action."""
    rng = random.Random(seed)
    topic = topic.strip(" .?!")
    for keywords, scenes, things, acts, ends in [
        (
            "sea ocean beach tide coast shore waves water",
            ["At low tide", "Beneath the pier", "Where the harbor ends"],
            ["a green bottle", "a single white shell", "a coil of red rope"],
            [
                "rocks in a cradle of foam",
                "turns slowly in the shallows",
                "catches the last of the light",
            ],
            [
                "The next wave erases my name.",
                "Salt dries on my wrists.",
                "A gull stitches the sky to the foam.",
            ],
        ),
        (
            "night stars moon space sky sun planet",
            [
                "Above the roofs",
                "Beyond the last streetlight",
                "At the edge of the dark",
            ],
            ["a thin streak of silver", "a moth", "one small light"],
            [
                "slips past the window",
                "draws a line through the dark",
                "lingers above the trees",
            ],
            [
                "The street goes quiet again.",
                "I leave the curtains open.",
                "Somewhere a train whistles twice.",
            ],
        ),
        (
            "forest tree trees spring autumn winter flowers garden rain snow",
            ["Under the branches", "By the garden gate", "At the bend in the path"],
            ["a drop of water", "a brown sparrow", "a loose leaf"],
            [
                "trembles on a twig",
                "settles on the fence",
                "falls softly into the grass",
            ],
            [
                "The dirt smells new again.",
                "I stand still long enough to hear it.",
                "The path disappears in green.",
            ],
        ),
        (
            "",
            [
                "At the kitchen table",
                "On the evening train",
                "In the margin of a letter",
            ],
            ["your name", "a little sketch", "a question in blue ink"],
            ["waits for me", "comes back to me", "holds my attention"],
            [
                "I fold the page and carry it home.",
                "For a moment I forget the time.",
                "I put my pen down and listen.",
            ],
        ),
    ]:
        if not keywords or set(words(topic)) & set(keywords.split()):
            break
    name = topic[0].upper() + topic[1:]
    return "\n".join(
        [
            name,
            rng.choice(scenes) + ",",
            rng.choice(things),
            rng.choice(acts) + ".",
            rng.choice(ends),
        ]
    )


def textof(m):
    t = m.get("content")
    return t.strip() if isinstance(t, str) else ""


def attached(text):
    m = re.match(
        r"(?is)^(?:use (?:the following|this) |here (?:is|are) (?:the |my )?)?"
        + SOURCE
        + r"\s*[:\n]\s*(.+)",
        text,
    )
    if not m:
        return
    parts = re.split(r"(?i)\s+(?:question|q)\s*:\s*", m[1], maxsplit=1)
    return (parts[0], parts[1]) if len(parts) == 2 else (parts[0], "")


def source_reply(q, body):
    if re.match(SUM, q, re.I):
        m = re.search(r"\b(one|two|three|[123])[- ]sentence", q, re.I)
        n = (
            {"one": 1, "two": 2, "three": 3, "1": 1, "2": 2, "3": 3}[m[1].lower()]
            if m
            else 2
        )
        return summarize(body, n) or "I couldn't find a sentence to summarize."
    if not q:
        return "I've got the passage. What would you like to know?"
    match = evidence(q, body)
    if not match:
        return "I can't find that in the passage."
    return match[1]


def context(messages):
    for m in reversed(messages[:-1][-20:]):
        if m.get("role") != "user":
            continue
        text = textof(m)
        item = attached(text)
        if item:
            return item[0]
        if re.match(SUM, text, re.I) and ":" in text:
            return text.split(":", 1)[1].strip()


def explicit(messages):
    if not messages or messages[-1].get("role") != "user":
        return
    if isinstance(messages[-1].get("content"), list):
        from visual_lesson import handle
        return handle(messages[-1]["content"])
    text = textof(messages[-1])
    from practice import handle as practice_request
    response=practice_request(messages,text)
    if response:return response
    from procedures import process
    result = process(messages)
    if result:
        return result
    if text.lower().startswith(("/sense ", "define ", "what does ")):
        from sense_memory import handle
        result = handle(messages)
        if result:
            return result
    if text.startswith("/pushsim "):
        from push_control import command
        return command(messages,text)
    if re.match(
        r"(?i)(?:rules:|links:|which |what |where |is |classify |route )", text
    ):
        from category_transfer import handle

        result = handle(messages)
        if result:
            return result
    if re.match(r"(?i)(?:learn labels|add labels|classify)\s*:", text):
        from weight_space import lesson

        result = lesson(messages)
        if result:
            return result
    if text.lower().startswith("/classify ") or (
        "?" in text and ("A)" in text or "A." in text) and not attached(text)
    ):
        from weight_space import prompt

        result = prompt(text)
        if result:
            return result
    if not text or text.startswith("/"):
        return
    if any(m.get("role") == "tool" for m in messages[:-1]):
        from history_qa import recall_tool

        result = recall_tool(messages, text)
        if result:
            return result
    if re.match(
        r"(?i)^(?:who (?:was born|lived longer|was older|died)|how old was)", text
    ):
        from chronology import compare

        result = compare(messages, text)
        if result:
            return result
    m = re.fullmatch(POEM, text, re.I)
    if m and m[1].strip(" .?!"):
        return verse(m[1], text + str(len(messages)))
    item = attached(text)
    if item:
        return source_reply(item[1], item[0])
    if re.match(SUM, text, re.I):
        p = re.split("[:\n]", text, maxsplit=1)
        if len(p) == 2 and p[1].strip():
            return source_reply(p[0], p[1].strip())
        if context(messages):
            return source_reply(text, context(messages))
        if re.fullmatch(
            SUM + r"(?: (?:this|that|it|the above|the previous answer))?[.!?]*",
            text,
            re.I,
        ):
            prior = next(
                (
                    textof(m)
                    for m in reversed(messages[:-1])
                    if m.get("role") in ("assistant", "user") and textof(m)
                ),
                None,
            )
            return (
                source_reply(text, prior)
                if prior
                else "Paste the text you want me to summarize."
            )
    m = re.fullmatch(r"(?is)(.+?\?)\s*\n\s*(?:" + SOURCE + r"\s*:\s*)?(.{35,})", text)
    if m:
        return source_reply(m[1], m[2])
    if re.match(ASK, text, re.I) and not re.search(PRIVATE, text, re.I):
        body = context(messages)
        if body and (
            set(content(text)) & set(content(body))
            or re.search(r"\b(?:passage|text|document|notes|article)\b", text, re.I)
        ):
            return source_reply(text, body)


def general(messages):
    if not messages or messages[-1].get("role") != "user":
        return
    text = textof(messages[-1])
    if not text or text.startswith("/") or len(text) > 240:
        return
    text = re.sub(r"^(?:please |could you |can you |would you )+", "", text, flags=re.I)
    if re.fullmatch(
        r"(?i)(?:tell me more|go on|say more|can you elaborate|elaborate)[?!.]*", text
    ):
        from reference import lookup, cite

        prior = last_source(messages)
        if prior:
            previous = textof(messages[-2])
            for title, body in lookup(text, prior):
                return (
                    summarize(
                        " ".join(s for s in sentences(body)[:9] if s not in previous), 2
                    )
                    + "\n\n"
                    + cite(title)
                    if any(s not in previous for s in sentences(body)[:9])
                    else None
                )
        return
    if not re.match(ASK, text, re.I):
        return
    if re.search(CURRENT, text, re.I) or re.search(
        PRIVATE, text.replace("tell me", "").replace("Tell me", ""), re.I
    ):
        return
    if re.search(r";|\b(?:then|first|next|after that|finally)\b|\?.+\?", text, re.I):
        return
    from passage_store import retrieve

    prior = last_source(messages)
    other = re.fullmatch(r"(?:what|how) about (.{1,65})[?!.]?", text, re.I)
    if prior and other:
        earlier = next(
            (textof(m) for m in reversed(messages[:-1]) if m.get("role") == "user"), ""
        )
        if prior.lower() in earlier.lower():
            text = re.sub(
                re.escape(prior), lambda m: other[1].strip(" .?!"), earlier, flags=re.I
            )
            prior = None
    split = re.fullmatch(
        r"(?:compare|what(?: is|.s) the difference between) (.{2,60}?) (?:and|to|with|versus|vs\.?) (.{2,60})",
        text,
        re.I,
    )
    if split:
        replies = [answer("What is " + x.strip(" ?.")) for x in split.groups()]
        return "\n\n".join(replies) if all(replies) else None
    if prior and re.search(r"\b" + FOLLOW, text, re.I):
        return answer(text, prior)
    return retrieve(text, True) or answer(text) or retrieve(text)
