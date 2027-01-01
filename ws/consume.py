"""Consumed-word accounting: the general fix for greedy operations (round five).

An operation that matches part of a phrase ("number of shapes" inside "the gcd of 18 and the number of
shapes in the picture") used to return a value and hide the rest of the phrase. Now every reading must
account for the phrase's content words: a word is consumed if the operation's own vocabulary reads it,
if it lies inside a sub-phrase the operation resolved through the grammar (ws.sub / Flow.np, recorded
by Workspace.route), or if it is ignorable (filler, ws/board.py FILLER). A reading that leaves a content
word unexplained is rejected, so the next candidate (the grammar, the board, the chart) gets the phrase.
This is the rule the blackboard's retrieval already follows.

Operations that read their phrase with a full-match pattern consume the whole phrase by construction
(ALL). The others declare the words they read (VOCAB).
"""
from ws.board import words_of

COLOURS = "red green blue yellow orange purple black brown pink grey gray white magenta azure maroon cyan"
SHAPES = "shape shapes circle circles square squares triangle triangles object objects thing things item items"
IMG = "picture image photo photograph pic shown here there this"
ALL = {"code.setup", "arc.setup", "vision.classify", "speech.digit", "math.word_problem", "math.word_problem_guess", "math.expression",
       "math.variable", "code.write", "code.show", "seq.next", "grid.rows", "date.shift", "ref.last", "number.digits",
       "number.digit_sum", "number.combine", "word.letters", "compare.count", "word.count_its", "compare.longer",
       "compare.letters", "weekday.shift"}
VOCAB = {
    "vision.count": f"how many count number total altogether all there are in on of {COLOURS} {SHAPES} {IMG} colours colors different distinct",
    "vision.biggest_colour": f"colour color biggest largest big large of the {SHAPES} {IMG} {COLOURS}",
    "vision.main_colour": f"colour color most common main dominant appears appear {SHAPES} {IMG}",
    "code.run": "what does do will would it the function program code f return returns give gives output produce its result value "
                "run apply use evaluate call on to for at with in words word input",
    "arc.solve": "output grid rule test apply solve puzzle predict become becomes result answer task same input what does turn "
                 "turns into do it this work out finish complete show give me get grids new resulting look like happen happens happened to "
                 "change changes changed transformation pattern same way carry apply applied",
    "grid.count": f"how many count number cells cell grid output result input test {COLOURS} zero nonzero non-zero coloured colored "
                  "not are aren't is isn't that which with value colour color of equal to in it its the there all light dark 0 1 2 3 4 5 6 7 8 9 "
                  "0s 1s 2s 3s 4s 5s 6s 7s 8s 9s hold holds contain contains have has",
    "words.transform": "write spell give say tell put express show backwards reverse reversed in words word capital capitals caps "
                       "upper lower case letters spelled spelt written out as english small me it",
}
GENERIC = "name tell give say show find list state report total altogether overall in all whole entire please"
_V = {}


def vocab(name):
    if name not in _V:
        _V[name] = words_of(VOCAB.get(name, "") + " " + GENERIC)
    return _V[name]


def leftover(name, phrase, subs):
    """Content words of `phrase` that op `name` did not account for (empty set = fully consumed)."""
    if name in ALL or name not in VOCAB:
        return set()
    left = words_of(phrase) - vocab(name)
    for s in subs:
        left -= words_of(s)
    return left
