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
PRIOR = 2.0       # pseudo-counts for a pattern's own default


def p_right(pattern, default):
    r, w = TABLE.get(pattern, (0, 0))
    return (r + PRIOR * default) / (r + w + PRIOR)


def answer(pattern, default):
    return p_right(pattern, default) > 2 / 3
