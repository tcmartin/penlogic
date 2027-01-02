"""The learner at the centre (CORE.md 2.6): parts/continual's ContinualSystem in library mode over parts/icl.

Every example-bearing request (lists, strings, numbers, words, grids) is answered by it and stored as an episode in
its store, whatever skill asked. Sleep consolidates all of them together: mining, synthesis of new primitives,
lifting across kinds, cost priors, with a replay gate over every domain. It runs as a worker process (the same one
the workspace uses), so a slow search can be stopped.
"""
import os

from . import memory

DOMAIN = {"list": "lists", "string": "strings", "number": "numbers", "grid": "grids", "word": "words"}


def _worker():
    os.environ.setdefault("WS_CONTINUAL_STATE", memory.state_dir("learner"))
    from ws import workers
    return workers.get("continual")


def domain_of(v):
    from .values import kind
    k = kind(v)
    if k == "string":
        return "strings" if " " in v or len(v) > 12 else "words"
    return DOMAIN.get(k, "mixed")


def solve(examples, query, timeout=120, text=None):
    """Answer from the library plus ICL; stores the episode, with the request's own words when given (the sleep's
    program synthesiser uses them as a description). {'answer','confidence','refused','program','kind','version'}"""
    # not memoised: the same request can get a better answer after a sleep
    kw = {"text": text} if text else {}
    return _worker()._call("solve", timeout=timeout, examples=examples, query=query, domain=domain_of(query), **kw)


def note(examples, query, text=None):
    """Keep a request with examples as an unanswered episode (no search now); the next sleep works on it."""
    kw = {"text": text} if text else {}
    return _worker()._call("note", timeout=30, examples=examples, query=query, domain=domain_of(query), **kw)


def next_term(seq, timeout=120):
    return _worker()._call("next", timeout=timeout, seq=seq)


def teach(examples, query, answer):
    """A confirmed answer (the user said it was right, or a tool settled it): stored as a labelled episode that
    no later consolidation may lose."""
    return _worker()._call("episode", timeout=60, examples=examples, query=query, answer=answer, domain=domain_of(query))


def sleep(commit=True, timeout=7200):
    return _worker()._call("sleep", timeout=timeout, commit=commit)


def version():
    return _worker()._call("version", timeout=60)
