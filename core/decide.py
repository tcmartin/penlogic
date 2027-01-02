"""One decision rule (CORE.md 2.5): answer when the expected utility of answering (+1 right, -2 wrong) beats
refusing (0), i.e. when P(right) > 2/3.

P(right) comes from a table of evidence patterns -> (right, wrong) counts fitted on scored blind answers only
(core/calibration.json, written by tools/calibrate.py); until a pattern has counts, each route's own calibrated
signal is used (ICL's refused flag is tuned on blind sets; leave-one-demo-out for grids; execution for code).
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = {}
try:
    TABLE = json.load(open(os.path.join(HERE, "calibration.json")))
except (OSError, ValueError):
    pass
PRIOR = 6.0       # pseudo-counts for a route's own calibrated default (each route was calibrated on hundreds of its own cases)


def p_right(pattern, default):
    r, w = TABLE.get(pattern, (0, 0))
    return (r + PRIOR * default) / (r + w + PRIOR)


LAST = {}


def answer(pattern, default):
    """The decision; the pattern asked about is kept in LAST so the caller can log it with the episode."""
    p = p_right(pattern, default)
    LAST.clear()
    LAST.update(pattern=pattern, p=round(p, 3))
    return p > 2 / 3
