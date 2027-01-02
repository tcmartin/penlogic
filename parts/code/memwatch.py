"""Counts MemoryErrors that the solver catches and survives, by where they happened.

"search" is the expression search running into the worker's memory limit: it stops
enumerating and keeps the programs found so far (the limit acts as its memory
budget). Every other place (retrieval, sketches, mined retrieval, learned sketches,
or the whole task) loses candidates."""
COUNT = 0
WHERE = {}


def hit(where="search"):
    global COUNT
    COUNT += 1
    WHERE[where] = WHERE.get(where, 0) + 1


def reset():
    global COUNT
    COUNT = 0
    WHERE.clear()
