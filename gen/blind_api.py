"""Interface for writing ARC-style task generators (the only file a blind generator author needs).

A generator is a function gen(rng, level) -> (sampler, rule, meta) or None:
  rng     a random.Random; draw the task's fixed parameters from it (colours, directions, sizes ...)
  level   0..3, harder with level (bigger grids, more objects, distractors, noise)
  sampler(rng) -> an input grid (list of lists of ints 0-9), or None to retry
               or, with meta {"paired": True}, a pair [input, output]
  rule(grid)   -> the output grid, or None if the rule does not apply to this input (the pair is redrawn)
  meta         a dict, normally {}

Register it with the decorator @blind("concept-family-name"). make_blind_task(name, level, seed) draws the
parameters once, then 3-4 demonstration pairs and 1 test pair (inputs distinct, not all outputs equal
to inputs, grids at most 30 x 30, colours 0-9). Every rule must be decidable from the demonstrations:
a person who sees the demonstration pairs should be able to produce the test output.

Helpers available here: blank, copy, size_for, colors, rand_shape, shape_hw, place_objects, components,
components_multi, add_noise, rot90, fliplr, flipud, transpose (see their docstrings).
"""
from gen.concepts import (blank, copy, size_for, colors, rand_shape, shape_hw, place_objects, components,
                          components_multi, add_noise, rot90, fliplr, flipud, transpose, make_task)

BLIND_GENS = {}
BLIND_FAMILIES = {}


def blind(family):
    def deco(fn):
        BLIND_GENS[fn.__name__] = (family, fn)
        BLIND_FAMILIES.setdefault(family, []).append(fn.__name__)
        return fn
    return deco


def make_blind_task(name, level, seed, noise=0.0):
    return make_task(name, level, seed, noise=noise, registry=BLIND_GENS)
