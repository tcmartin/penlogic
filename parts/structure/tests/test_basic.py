"""Smoke tests: python3 -m pytest tests/ (or run directly)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct import parse, frames, signature
from nnstruct.tokenise import words


def test_tokenise():
    assert words("Dr. Smith didn't go. It's Kim's.") == [["Dr.", "Smith", "did", "n't", "go", "."], ["It", "'s", "Kim", "'s", "."]]


def test_parse_shape():
    s = parse("Jo gave Kim 3 apples.")[0]
    assert [w.upos for w in s] == ["PROPN", "VERB", "PROPN", "NUM", "NOUN", "PUNCT"]
    assert sum(w.head == 0 for w in s) == 1


def test_invariance():
    ws = ["Jo gave Kim 3 apples.", "Kim received three apples from Jo.", "3 apples were handed to Kim by Jo.",
          "Jo gave three apples to Kim.", "Kim was given 3 apples by Jo.", "It was Jo who gave Kim three apples."]
    sigs = {signature(frames(w, main_only=True)) for w in ws}
    assert len(sigs) == 1
    ev, roles, nums, neg = sigs.pop()
    assert dict(roles) == {"agent": "jo", "recipient": "kim", "theme": "apple"} and nums == (("apple", 3.0),)


def test_commerce_and_pronoun():
    a = signature(frames("Kim bought a pen from Jo for $2.", main_only=True))
    b = signature(frames("Jo sold Kim a pen for $2.", main_only=True))
    assert a == b
    f = frames("Jo had some apples. She gave 3 of them to Kim.", main_only=True)
    assert f["roles"]["agent"]["head"] == "Jo" and f["numbers"] == {"apple": 3}


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
