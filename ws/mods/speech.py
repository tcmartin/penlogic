"""Speech as a producer of values: a spoken digit (spoken.npz linear classifier on FSDD)."""
import re
from functools import lru_cache
from flow import Fail
from ws.core import op


@lru_cache(64)
def _digit(raw):
    import senses
    return senses.spoken(raw)


DIGIT_WORDS = set("the a spoken digit number numeral recording audio clip said say says in what which is does do you hear heard voice "
                  "listen to this that it of from on being".split())


@op("speech.digit", ins=("audio",), out="number",
    cues="spoken digit number recording audio said say says hear heard voice listen")
def digit(ws, phrase):
    low = phrase.lower()
    if not re.search(r"\b(?:spoken|recording|audio|said|says|hear|heard|voice|listen)\b", low):
        return None
    if re.search(r"\b(?:letters?|vowels?|words?|written|spelled|even|odd|square|cube|double)\b", low):
        return None                     # those are operations on the digit; the grammar composes them
    if set(re.findall(r"[a-z]+", low)) - DIGIT_WORDS:
        return None                     # the phrase says more than "the spoken digit"
    a = ws.inputs.get("audio")
    if a is None:
        raise Fail("no audio")
    d, confident = _digit(a.raw)
    ws.stats["speech"] = ws.stats.get("speech", 0) + 1
    if not confident:
        ws.stats["speech_unsure"] = ws.stats.get("speech_unsure", 0) + 1
    ws.trace.append(("speech", "digit", f"{d} ({'confident' if confident else 'uncertain'})"))
    return int(d)
