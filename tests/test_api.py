"""Contract tests for icl.api (version 1.0). Run: python -m pytest -q tests  (or python tests/test_api.py)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl import api


def test_version():
    assert api.API_VERSION.startswith("1.")


def test_numbers_compose():
    a = api.solve([(3, 10), (4, 17), (5, 26)], 6)
    assert a.answer == 37 and not a.refused and a.loo == (3, 3)


def test_lists_compose():
    a = api.solve([((3, 1, 2), (9, 4, 1)), ((5, 2), (25, 4))], (1, 3, 2))
    assert a.answer == [9, 4, 1] and "list:" in a.program


def test_grid_known_op():
    a = api.solve([([[1, 0], [0, 0]], [[0, 1], [0, 0]]), ([[0, 2], [3, 0]], [[2, 0], [0, 3]])], [[5, 0], [0, 6]])
    assert a.answer == [[0, 5], [6, 0]]


def test_sequence_without_examples():
    a = api.solve([], [3, 6, 12, 24])
    assert a.answer == 48 and a.kind == "sequence"


def test_refuses_nonsense():
    a = api.solve([(1, 7), (2, 3), (3, 9)], 4)
    assert a.refused or a.confidence < 0.6


def test_answer_fields():
    a = api.solve([(1, 2), (2, 4), (3, 6)], 5)
    for f in ("answer", "confidence", "refused", "program", "kind", "loo", "candidates"):
        assert hasattr(a, f)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
