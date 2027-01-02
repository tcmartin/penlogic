"""Switches for measuring each structural piece with and without it.

WS_OFF is a comma-separated list of pieces to turn off:
    soft    soft word matching in retrieval through weight-derived word neighbours
    board   the shared blackboard's content-addressable retrieval (noun-phrase and clause fallback)
    chart   the span chart (typed combination of resolved spans, memoised)
    settle  the iterate-until-settled loop (deferred clauses, directives)
    icl     the in-context-learning path (nonneural-icl) beside code search and the ARC solver
    vote    agreement between readings (program search vs ICL)
    td      the TD value table in the router
    knowledge world-knowledge entries about the pictured thing (ws/wiki.py, local Wikipedia text)
    paraphrase  the shared paraphrase normaliser hook (penlogic-math/normalise; inactive until it lands)
    learned_templates  chart operator templates learned from verified development answers (ws/learn_templates.py)
    gridread  grid examples in other layouts (input/output without colons, Before/After, dots, slashes, prose)
    facts   stated facts ("Remember: red is 3, green is 9", "my lucky number is 5") posted on the board
    qa      the QA pipeline (nonneural-qa, qa-freeze-4, ws/worker_qa.py) for knowledge questions, with citations
    structure  nonneural-structure (structure-freeze-1): canonical rewording of refused clauses and word problems
    imagenet  the ImageNet-1k classifier (imagenet-freeze-1) fused with Imagenette; uncertain labels are refused
    arbiter central arbitration: refuse unless the calibrated P(right) > 2/3 (ws/arbiter.py, ws/arbiter.json)
    framereader  unread clauses read through their structure frame and the operation lexicon (ws/framereader.py)
    passage unread statements and a quantity question replayed by the structure layer's passage state (freeze-4)
    continual  (opt-in, WS_ON) the continual-learning library (nonneural-continual continual-freeze-4) when ICL refuses
    consume consumed-word accounting: reject an operation's reading that leaves content words unread
    ground  rewriting references to inputs in text for text-only modules (word problems)
    coregrid  grid demonstrations solved by the core's grid engine (verified) instead of arcsolve's first answer
    learner the workspace's in-context learning goes through the learner (parts/continual over parts/icl, core/learner.py)
"""
import os


OPT_IN = {"iclfirst", "continual"}      # off unless listed in WS_ON: iclfirst = ask nonneural-icl before program search


def off(piece):
    if piece in OPT_IN:
        return piece not in {p.strip() for p in os.environ.get("WS_ON", "").split(",") if p.strip()}
    return piece in {p.strip() for p in os.environ.get("WS_OFF", "").split(",") if p.strip()}


def on(piece):
    return not off(piece)
