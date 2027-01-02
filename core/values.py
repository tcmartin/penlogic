"""One value model for every part (CORE.md 2.1).

Kinds: number, string, list, grid, image, audio, program, other. A grid is a rectangular tuple of tuples of
ints 0-9; a list is a tuple of values. `plain()` gives JSON-safe Python data (what workers exchange), `icl()` gives
the ICL part's frozen form (tuples), `show()` writes a value the way chat answers it.
"""
from fractions import Fraction


def is_grid(v):
    if not isinstance(v, (list, tuple)) or not v or not all(isinstance(r, (list, tuple)) and r for r in v):
        return False
    w = len(v[0])
    return all(len(r) == w and all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 9 for x in r) for r in v)


def kind(v):
    k = getattr(v, "kind", None)
    if k:
        return k
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float, Fraction)):
        return "number"
    if isinstance(v, str):
        return "string"
    if is_grid(v) and len(v) > 1:
        return "grid"
    if isinstance(v, (list, tuple)):
        return "list"
    return "other"


def plain(v):
    if isinstance(v, Fraction):
        return int(v) if v.denominator == 1 else float(v)
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if hasattr(v, "item"):
        return v.item()
    return v


def icl(v):
    if isinstance(v, (list, tuple)):
        return tuple(icl(x) for x in v)
    return v


def show(v):
    """How chat writes a value: grids as rows of digits, lists in brackets, floats without noise."""
    if kind(v) == "grid":
        return "\n".join(" ".join(str(x) for x in r) for r in v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(repr(x) if isinstance(x, str) else show(x) for x in v) + "]"
    if isinstance(v, float):
        return str(int(v)) if v == int(v) else f"{v:.6g}"
    return str(v)
