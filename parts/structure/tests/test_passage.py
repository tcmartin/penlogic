"""Passage-state tests on the maths agent's own kind of sentences: python3 tests/test_passage.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct import passage_state


def ask(text):
    """The reading's answer, whether or not the confidence check lets it through (these tests check reading)."""
    st = passage_state(text)
    q = st["question"]
    return st, q["answer"] if q["answer"] is not None else q.get("unchecked_answer")


def test_give_then_find():
    st, a = ask("Maya had 12 marbles. She gave 5 to her brother Leo. Then she found 3 more. How many marbles does Maya have now?")
    assert a == 10, a


def test_rest_and_half():
    st, a = ask("Tom baked 24 cookies. He ate 4 of them and gave half of the rest to his sister. How many cookies does Tom have left?")
    assert a == 10, a


def test_initial_question():
    st, a = ask("Lia had some stickers. She gave 6 stickers to Omar and now has 9 stickers. How many stickers did Lia have at first?")
    assert a in (15, None), a       # needs solving backwards: None is an honest refusal


def test_percent_of_stock():
    st, a = ask("Dev had 40 marbles. He lost 20% of them. How many marbles does Dev have now?")
    assert a == 32, a


def test_location():
    st, a = ask("Ana put the key in the drawer. Later, Ben moved it to the shelf. Where is the key?")
    names = {e["id"]: e["name"] for e in st["entities"]}
    assert names.get(a) == "shelf", (a, names)


def test_transfer_recipient_starts_at_zero():
    st, a = ask("Rosa had 30 stamps. She gave 12 stamps to Ivan. How many stamps does Ivan have?")
    assert a == 12, a


def test_money():
    st, a = ask("Sam had $50. He spent $18 on a book. How much money does Sam have left?")
    assert a == 32, a


if __name__ == "__main__":
    ok = 0
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            try:
                v(); ok += 1; print("ok  ", k)
            except AssertionError as e:
                print("FAIL", k, e)
    print(ok, "passed")
