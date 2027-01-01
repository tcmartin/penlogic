"""Switches for measuring each structural piece with and without it.

WS_OFF is a comma-separated list of pieces to turn off:
    soft    soft word matching in retrieval through weight-derived word neighbours
    board   the shared blackboard's content-addressable retrieval (noun-phrase and clause fallback)
    chart   the span chart (typed combination of resolved spans, memoised)
    settle  the iterate-until-settled loop (deferred clauses, directives)
    icl     the in-context-learning path (nonneural-icl) beside code search and the ARC solver
    vote    agreement between readings (program search vs ICL)
    td      the TD value table in the router
    ground  rewriting references to inputs in text for text-only modules (word problems)
"""
import os


def off(piece):
    return piece in {p.strip() for p in os.environ.get("WS_OFF", "").split(",") if p.strip()}


def on(piece):
    return not off(piece)
