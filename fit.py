"""In-context fitting: fit the search to the task's own examples *and* its
predicted properties at answer time.

The expression search normally accepts the first programs that reproduce the
examples. With one example many wrong programs fit by coincidence, and the
search stops early. Here a program is accepted only if it also satisfies, on
the examples and on the search's probe inputs, every property the
description predicts with high confidence (specs.SpecModel). A rejected
program does not stop the search, so it keeps going to deeper programs that
fit both. Only per-input properties are used (permutation, subset, member,
length, sortedness, non-negative, bounds).
"""
import verify

POINT = ("nonneg", "int_valued", "sorted_asc", "sorted_desc", "distinct", "len_eq", "len_le", "subset",
         "perm", "member", "count_le", "inrange", "substr", "gt", "ge", "le")


def is_point(p):
    return p.startswith(POINT)


def accept_maker(spec_pred, thresh=0.9):
    props = [p for p, q in spec_pred.items() if p != "__base" and q >= thresh and is_point(p)]
    if not props:
        return None

    def make(args_list):
        def accept(term):
            for k, v in enumerate(term.vals):
                if k >= len(args_list) or v is verify.ERR or type(v).__name__ == "_Err":
                    continue
                try:
                    pp = verify.point_props(args_list[k], v)
                except (OverflowError, ValueError, TypeError):
                    continue
                for p in props:
                    if pp.get(p) is False:
                        return False
            return True
        return accept
    return make


import re as _re

_IDX = _re.compile(r"\[(?:-?[2-9]|-?\d\d+)\]|\[(?:-?[2-9]|\d\d+)?:(?:-?[2-9]|\d\d+)?\]")


def shape_trust(desc_numbers):
    """A solution 'looks like a coincidence' if it indexes the input at a literal position
    other than the ends, or uses a literal number the description does not mention. Such
    solutions are kept, but they do not stop the search: it continues to deeper programs."""
    allowed = set(desc_numbers) | {"0", "1", "2"}

    def make(args_list):
        def trusted(term):
            e = term.expr
            if _IDX.search(e):
                return False
            lits = set(_re.findall(r"(?<![\w.\[])\d+(?!\w|\.\d)", e))
            return lits <= allowed
        return trusted
    return make


def both(m1, m2):
    """Trusted only if trusted by both makers (either may be None)."""
    if m1 is None or m2 is None:
        return m1 or m2

    def make(args_list):
        a, b = m1(args_list), m2(args_list)
        return lambda t: a(t) and b(t)
    return make
