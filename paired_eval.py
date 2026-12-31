"""Evaluate paired images and audio from different validation sets, without using file names as features."""

from pathlib import Path
import random, sys, re
from collections import Counter
from media_chat import message
from chat import completion
from senses import NAMES


def run(images, audio):
    rng = random.Random(794)
    wavs = sorted(p for p in audio.glob("*.wav") if int(p.stem.split("_")[-1]) < 5)
    assert len(wavs) == 300 and len(list(images.glob("*/*.JPEG"))) == 3925
    rng.shuffle(wavs)
    pics = []
    for c, folder in enumerate(sorted(p for p in images.iterdir() if p.is_dir())):
        pics.extend((c, p) for p in rng.sample(sorted(folder.glob("*.JPEG")), 30))
    results = Counter()
    for i, ((c, p), wav) in enumerate(zip(pics, wavs)):
        name = NAMES[c]
        digit = int(wav.name[0])
        phrase, expected = [
            (
                "Count the letters in the label, then add the spoken digit, then double it",
                2 * (sum(a.isalpha() for a in name) + digit),
            ),
            (
                "Count the vowels in the label, then multiply by the spoken digit",
                sum(a in "aeiou" for a in name.lower()) * digit,
            ),
            (
                "Count the consonants in the label, then add the spoken digit, then square it",
                (sum(a.isalpha() and a not in "aeiou" for a in name.lower()) + digit)
                ** 2,
            ),
        ][i % 3]
        reply = completion({"messages": [message(phrase, p, wav)]})["choices"][0][
            "message"
        ]["content"]
        exact = bool(re.search(rf"I get {expected}\.$", reply))
        visual = f"Image looks like {name}" in reply
        sound = f"Spoken digit sounds like {digit}" in reply
        result = visual and sound and exact
        accepted = "uncertain" not in reply
        results.update(
            total=1,
            photo=visual,
            audio=sound,
            numeric=exact,
            strict=result,
            accepted=accepted,
            strict_accepted=accepted and result,
            both_inputs=visual and sound,
            refused="couldn't" in reply,
        )
        if i < 2:
            print(phrase, reply, flush=True)
    assert results["total"] == 300
    print(dict(results))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
