"""nnstruct: language structure without a neural network.

    from nnstruct import parse, frames
    parse("Jo gave Kim 3 apples.")      # sentences of Word(i, form, lemma, upos, xpos, head, deprel)
    frames("Kim received 3 apples from Jo.")
"""


def parse(text):
    from .pipeline import parse as _p
    return _p(text)


def frames(text, main_only=False):
    """Predicate-argument frames with canonical roles. main_only: the main event of the
    last sentence only (a single frame or None)."""
    from .pipeline import parse as _p
    from .roles import Tree, frames_from_trees, main_frame
    trees = [Tree(s) for s in _p(text, repair=True) if s]
    fs = frames_from_trees(trees)
    return main_frame(fs, trees) if main_only else fs


def signature(frame, with_event=True):
    from .roles import signature as _s
    return _s(frame, with_event)


def relations(text):
    """Quantity relations in the text: more/times/rate/percent/fraction/rest (see quantity.py)."""
    from .pipeline import parse as _p
    from .roles import Tree, coref
    from .quantity import relations_in
    trees = [Tree(s) for s in _p(text, repair=True) if s]
    ants = coref(trees)
    out, ctx = [], {}
    for T in trees:
        out.extend(relations_in(T, ants, ctx))
    return out


def passage_state(text, **kw):
    """Entities, events in time order, states (owner, thing, quantity after each sentence) and the
    question's pointer and answer for a multi-sentence passage. See nnstruct/passage.py."""
    from .passage import passage_state as _ps
    return _ps(text, **kw)
