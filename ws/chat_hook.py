"""Connect chat.py to the workspace.

chat.respond calls `claims(text)` early: requests with workspace-only inputs (ARC grids, function
examples, word problems, attachments) go to the workspace first. Anything chat would otherwise
refuse also gets one try here. A workspace refusal returns None, so chat keeps its own behaviour.
"""
import base64, re


def _parts(messages):
    image = audio = None
    for m in reversed(messages):
        if m.get("role") != "user" or not isinstance(m.get("content"), list):
            continue
        for p in m["content"]:
            if not isinstance(p, dict):
                continue
            if p.get("type") == "image_url" and image is None:
                url = p["image_url"]["url"] if isinstance(p["image_url"], dict) else p["image_url"]
                head, _, data = url.partition(",")
                if head in ("data:image/jpeg;base64", "data:image/png;base64") and len(data) < 1_800_000:
                    image = base64.b64decode(data, validate=True)
            if p.get("type") == "input_audio" and audio is None:
                data = p["input_audio"].get("data", "")
                if len(data) < 1_800_000:
                    audio = base64.b64decode(data, validate=True)
    return image, audio


def claims(text):
    from ws.plan import extract_grids, extract_examples, extract_problem

    class Probe:
        inputs, state, list_demos, problem_question = {}, {"facts": {}}, None, None
    p = Probe()
    p.inputs = {}
    for ex in (extract_grids, extract_examples, extract_problem):
        try:
            ex(text, p)
        except Exception:
            return False
    return bool(p.inputs)


def respond(messages, text):
    try:
        from ws.plan import answer, REFUSAL
        image, audio = _parts(messages)
        pre = [m["content"] for m in messages[:-1] if m.get("role") == "user" and isinstance(m.get("content"), str)]
        reply, _ = answer(text, image=image, audio=audio, pre=pre)
    except Exception:
        return None
    return None if reply == REFUSAL else reply
