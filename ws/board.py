"""The shared blackboard: one typed store that every module writes to and every phrase can search.

This is the workspace's analogue of a transformer's residual stream plus attention (see
LLM-MECHANISMS.md, mechanisms 1 and 2). Nothing here is wired module-to-module:

* Perception modules post what they can see as soon as an input arrives ("number of circles in the
  image", "top row of the output grid", "digit spoken in the recording"), the way early layers compute
  features whether or not anyone asks. Posting is lazy: an entry's value is computed the first time a
  phrase retrieves it, then cached.
* Every clause's result is posted with the words that produced it.
* `find(phrase)` is content-addressable retrieval: each entry has a bag of normalised description
  words; the phrase's content words must all be explained by an entry's words, and the entry that
  explains them most specifically wins (IDF-weighted overlap, fewer unexplained entry words). A tie
  between different values returns nothing: the board refuses to guess.
"""
import math, re
from flow import Fail

# words that carry no content for retrieval
FILLER = set("""the a an of in on at to for is are was were be been it its this that these those and or what whats how
do does did i my me you your here there please from which one ones given shown see can could would will tell give
say me we us our value exactly just all any some has have had with by as into inside out shown currently now then
also so right actually contained contains contain containing appear appears appearing present
she he they them his her their him someone person every each per after before once when""".split())

SYN = {}
for canon, ws in {
    "image": "image picture photo photograph pic pictured depicted drawing snapshot shown",
    "audio": "audio recording clip sound voice spoken said say says hear heard listen tape speaks",
    "label": "label class category name called classify identify shows show",
    "shape": "shape object thing item",
    "number": "number digit numeral count many amount",
    "colour": "colour color coloured colored hue",
    "biggest": "biggest largest big large",
    "smallest": "smallest small tiny little",
    "different": "different distinct unique separate",
    "kind": "kind type sort",
    "common": "common frequent often",
    "output": "output result answer solved predicted transformed",
    "input": "input test original given",
    "grid": "grid board matrix array",
    "first": "first 1st",
    "second": "second 2nd",
    "third": "third 3rd",
    "last": "last final",
    "middle": "middle centre center central",
    "cell": "cell entry position spot",
    "zero": "zero black empty blank",
    "nonzero": "nonzero non-zero non-empty nonempty non-black coloured-cell filled occupied",
}.items():
    for w in ws.split():
        SYN[w] = canon
SYN["squares"] = "shape-square"      # "squares" in a shape picture are shapes; cells are "cells"
WORD_RE = re.compile(r"[a-z]+(?:-[a-z]+)?|\d+")


def stem(w):
    w = w.lower().replace("'s", "")
    if w in SYN:
        return SYN[w]
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
        w = w[:-1] if len(w) > 3 and w[-1] == w[-2] else w      # running -> run
    elif len(w) > 4 and w.endswith("ied"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("ed") and not w.endswith("eed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("es") and w[:-2].endswith(("s", "x", "ch", "sh")):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return SYN.get(w, w)


def words_of(text):
    out = set()
    for w in WORD_RE.findall(text.lower().replace("’", "'")):
        if w in FILLER:
            continue
        if "-" in w and w not in SYN:
            out |= words_of(w.replace("-", " "))
            continue
        s = stem(w)
        if s == "shape-square":
            out |= {"shape", "square"}
        elif s not in FILLER:
            out.add(s)
    return out


# contrast sets: neighbours in embedding space are often co-hyponyms ("triangles" next to "squares");
# a soft match may never swap one member of a contrast set for another
CONTRAST = [set("circle square triangle shape-square rectangle hexagon star oval diamond".split()),
            set("red green blue yellow orange purple black brown pink grey white".split()),
            set("biggest smallest".split()), set("first second third last middle".split()),
            set("top bottom left right".split()), set("row column cell".split()), set("input output".split()),
            set("more fewer less".split())]
_NB = None
MODALITY = {"image", "audio", "grid", "output", "input"}


def neighbours(w):
    """Word neighbours agreed across Qwen models' embeddings (penlogic/weights, read from weights)."""
    global _NB
    if _NB is None:
        import json
        from pathlib import Path
        p = Path(__file__).resolve().parent.parent / "weights-neighbors.json"
        _NB = json.loads(p.read_text()) if p.exists() else {}
    return [(n, sc) for n, sc in _NB.get(w, [])[:10] if sc >= 0.25]


def contrastive(a, b):
    return any(a in c and b in c for c in CONTRAST) or any(a in c for c in CONTRAST) != any(b in c for c in CONTRAST)


class Entry:
    __slots__ = ("words", "get", "kind", "source", "step", "_v", "_done", "bonus", "desc")

    def __init__(self, desc, get, kind, source, step, bonus=0.0):
        self.desc, self.words, self.get, self.kind = desc, words_of(desc), get, kind
        self.source, self.step, self.bonus = source, step, bonus
        self._v, self._done = None, False

    def value(self):
        if not self._done:
            self._done = True
            try:
                self._v = self.get() if callable(self.get) else self.get
            except Fail:
                self._v = None
        return self._v


class Board:
    def __init__(self):
        self.entries = []
        self.step = 0
        self.version = 0
        self.log = []
        self.softened = 0

    def post(self, desc, value, kind, source, bonus=0.0):
        self.entries.append(Entry(desc, value, kind, source, self.step, bonus))
        self.version += 1

    def tick(self):
        self.step += 1

    def idf(self, w):
        n = sum(w in e.words for e in self.entries)
        return math.log((len(self.entries) + 1) / (n + 0.5))

    def soften(self, q):
        """Query words no entry knows are mapped to an entry word through weight-derived neighbours
        (the shared embedding space): 'pictured' -> 'image', 'tally' -> 'number'. Never within a
        contrast set, and never a content word onto a function word."""
        known = set().union(*(e.words for e in self.entries)) if self.entries else set()
        out = set()
        for w in q:
            if w in known:
                out.add(w)
                continue
            sub = None
            for n, _ in neighbours(w):
                sn = stem(n)
                if sn in known and not contrastive(w, sn):
                    sub = sn
                    break
            if sub:
                self.softened += 1
            out.add(sub or w)
        return out

    def find(self, phrase, kind=None, exclude=()):
        from ws.settings import off, on
        if off("board"):
            return None
        q = words_of(phrase)
        if not q:
            return None
        if on("soft"):
            q0 = q
            q = self.soften(q)
            if not (q & q0):
                return None            # every word was guessed through neighbours: too weak to retrieve on
            known = set().union(*(e.words for e in self.entries)) if self.entries else set()
            unknown = {w for w in q if w not in known}
            rest = q - unknown
            # a unit noun the board has never heard of ("the number of days said in this clip") is dropped,
            # but only if what remains still names an input, and never a member of a contrast set
            if (len(unknown) == 1 and rest & MODALITY and "number" in rest and len(rest) >= 2 and not any(w.isdigit() for w in unknown)
                    and not any(w in c for w in unknown for c in CONTRAST)):
                q = rest
                self.softened += 1
        best = []
        for e in self.entries:
            if kind and e.kind != kind:
                continue
            if not q <= e.words or e.source in exclude:
                continue
            s = sum(self.idf(w) for w in q) - 0.05 * len(e.words - q) + e.bonus + 0.001 * e.step
            best.append((s, e))
        if not best:
            return None
        best.sort(key=lambda x: -x[0])
        top = best[0][0]
        vals = []
        for s, e in best:
            if s < top - 0.02:
                break
            v = e.value()
            if v is not None:
                vals.append((e, v))
        if not vals:
            return None
        if len({repr(v) for _, v in vals}) > 1:
            self.log.append(("tie", phrase, [e.desc for e, _ in vals]))
            return None
        e, v = vals[0]
        self.log.append(("find", phrase, e.desc))
        return v


# ---------------------------------------------------------------------------- what perception posts
def seed(ws, grids=True, media=True):
    """Post every fact the inputs make available (lazily computed)."""
    b = ws.board
    if media and "image" in ws.inputs:
        _seed_image(ws, b)
    if media and "audio" in ws.inputs:
        from ws.mods import speech

        def digit():
            d, conf = speech._digit(ws.inputs["audio"].raw)
            ws.stats["speech"] = ws.stats.get("speech", 0) + 1
            if not conf:
                ws.stats["speech_unsure"] = ws.stats.get("speech_unsure", 0) + 1
            ws.trace.append(("speech", "digit", f"{d} ({'confident' if conf else 'uncertain'})"))
            return int(d)
        b.post("the number digit spoken in the audio recording", digit, "number", "speech")
    if not grids:
        return
    if "grid_demos" in ws.inputs:
        from ws.mods import arc
        _seed_grid(b, lambda: arc.solved(ws), "output grid", 0.3)
        _seed_grid(b, lambda: ws.inputs["grid"], "input test grid", 0.0)
    elif "grid" in ws.inputs:
        _seed_grid(b, lambda: ws.inputs["grid"], "input test grid", 0.0)


def _seed_image(ws, b):
    from ws.mods import vision

    def label():
        ws.stats["photo_label"] = ws.stats.get("photo_label", 0) + 1
        lab, conf = vision._classify(ws.inputs["image"].raw)   # a refusal here only empties this entry
        ws.trace.append(("vision", "classify", f"{lab} ({'confident' if conf else 'uncertain'})"))
        return lab
    b.post("the label class name of what the object or thing in the image is", label, "word", "vision")
    # world knowledge about the pictured thing, from the local Wikipedia text (ws/wiki.py), lazily
    from ws.settings import on as _on
    if _on("knowledge"):
        def fact(rel):
            def g():
                from ws import wiki
                f = wiki.facts(label())
                if rel == "breed":
                    if f.get("breed_of") != "dog":
                        raise Fail("not a dog breed")
                    return label()
                if rel not in f:
                    raise Fail("no fact")
                ws.trace.append(("knowledge", rel, f[rel]))
                ws.stats["knowledge"] = ws.stats.get("knowledge", 0) + 1
                return f[rel]
            return g
        b.post("the breed of dog shown in the image", fact("breed"), "word", "knowledge")
        b.post("the kind type category of thing animal object shown in the image", fact("kind"), "word", "knowledge")
        b.post("the sport the thing in the image is used for played with belongs to", fact("sport"), "word", "knowledge")
        b.post("what the thing in the image is used for its use purpose job", fact("use"), "word", "knowledge")
        b.post("where the thing in the image is found lives place", fact("place"), "word", "knowledge")
    try:
        objs = vision.objects(ws)
    except Exception:
        objs = []
    if not objs or len(objs) > 30:
        return
    shapes = ["circle", "square", "triangle"]
    cols = sorted({o["colour"] for o in objs})
    b.post("the number of shapes in the image", len(objs), "number", "vision")
    b.post("the number of different colours in the image", len(cols), "number", "vision")
    b.post("the number of different kinds of shape in the image", len({o["shape"] for o in objs}), "number", "vision")
    for s in shapes:
        b.post(f"the number of {s} shapes in the image", sum(o["shape"] == s for o in objs), "number", "vision")
    for c in cols:
        b.post(f"the number of {c} shapes in the image", sum(o["colour"] == c for o in objs), "number", "vision")
        for s in shapes:
            b.post(f"the number of {c} {s} shapes in the image", sum(o["colour"] == c and o["shape"] == s for o in objs),
                   "number", "vision")
    big = max(objs, key=lambda o: o["area"])
    small = min(objs, key=lambda o: o["area"])
    areas = sorted(o["area"] for o in objs)
    if len(areas) < 2 or areas[-1] > 1.15 * areas[-2]:
        b.post("the kind of shape of the biggest shape in the image", big["shape"], "word", "vision")
        b.post("the colour of the biggest shape in the image", big["colour"], "word", "vision")
    if len(areas) < 2 or areas[1] > 1.15 * areas[0]:
        b.post("the kind of shape of the smallest shape in the image", small["shape"], "word", "vision")
        b.post("the colour of the smallest shape in the image", small["colour"], "word", "vision")
    from collections import Counter
    for key, what in (("colour", "colour"), ("shape", "kind of shape")):
        cnt = Counter(o[key] for o in objs).most_common()
        if len(cnt) == 1 or cnt[0][1] > cnt[1][1]:
            b.post(f"the most common {what} in the image", cnt[0][0], "word", "vision")


ROWS = {0: "first top", 1: "second", 2: "third", -1: "last bottom"}
COLS = {0: "first left leftmost", 1: "second", 2: "third", -1: "last right rightmost"}


def _seed_grid(b, getg, name, bonus):
    def lazy(f):
        def g():
            G = getg()
            if G is None:
                raise Fail("no grid")
            return f(G)
        return g
    b.post(f"the {name}", lazy(lambda G: G), "grid", "arc", bonus)
    for i, w in ROWS.items():
        b.post(f"the numbers in the {w} row of the {name}", lazy(lambda G, i=i: list(G[i])), "list", "arc", bonus)
    for j, w in COLS.items():
        b.post(f"the numbers in the {w} column of the {name}", lazy(lambda G, j=j: [r[j] for r in G]), "list", "arc", bonus)
    for (i, j), w in {(0, 0): "top left", (0, -1): "top right", (-1, 0): "bottom left", (-1, -1): "bottom right"}.items():
        b.post(f"the number in the {w} corner cell of the {name}", lazy(lambda G, i=i, j=j: G[i][j]), "number", "arc", bonus)

    def centre(G):
        if len(G) % 2 == 0 or len(G[0]) % 2 == 0:
            raise Fail("no centre")
        return G[len(G) // 2][len(G[0]) // 2]
    b.post(f"the number in the middle cell of the {name}", lazy(centre), "number", "arc", bonus)
    b.post(f"the numbers values cells of the {name}", lazy(lambda G: [v for r in G for v in r]), "list", "arc", bonus - 0.01)
    b.post(f"the number of rows of the {name}", lazy(len), "number", "arc", bonus)
    b.post(f"the number of columns of the {name}", lazy(lambda G: len(G[0])), "number", "arc", bonus)
    b.post(f"the number of cells of the {name}", lazy(lambda G: len(G) * len(G[0])), "number", "arc", bonus)
    b.post(f"the number of nonzero cells of the {name}", lazy(lambda G: sum(v != 0 for r in G for v in r)), "number", "arc", bonus)
    names = {0: "black", 1: "blue", 2: "red", 3: "green", 4: "yellow", 5: "grey", 6: "magenta pink", 7: "orange",
             8: "azure", 9: "maroon brown"}
    for c, w in names.items():
        b.post(f"the number of {w} cells of the {name}", lazy(lambda G, c=c: sum(v == c for r in G for v in r)), "number", "arc", bonus)


# ---------------------------------------------------------------------------- grounding text for other modules
MODAL = (r"(?:this|the|that|my|your) (?:(?:audio|voice|sound|spoken|shape|shapes|test|output|input|colour|color) )?"
         r"(?:picture|image|photo|photograph|pic|recording|audio|clip|sound|voice|grid|output|file|message|note)")


def ground(ws, text):
    """Replace phrases in a text that refer to an input ("every shape in this picture", "as many eggs as
    the number spoken in the audio") by the values on the board, so a module that only reads text (the
    word-problem solver) can use what perception found. Returns (text, n_replaced)."""
    from ws.settings import off
    if off("board") or off("ground"):
        return text, 0
    n = 0

    def num(span):
        v = ws.board.find(span, kind="number")
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    def as_many(m):
        nonlocal n
        v = num(m.group(3))
        if v is None:
            return m.group(0)
        n += 1
        return f"{v} {m.group(2)}"
    text = re.sub(r"\b(as many|as much) ([a-z]+(?: [a-z]+)?) as (the [\w\s-]{1,40}? (?:in|on|from|of) " + MODAL + r")", as_many, text, flags=re.I)

    def each(m):
        nonlocal n
        v = num(m.group(0))
        if v is None:
            return m.group(0)
        n += 1
        noun = m.group(2)
        plural = noun if noun.endswith("s") else noun + "s"
        return f"each of the {v} {plural}"
    text = re.sub(r"\b(every|each|per) ([a-z]+(?: [a-z]+)?) (?:in|on|of) " + MODAL, each, text, flags=re.I)

    def the_number(m):
        nonlocal n
        v = num(m.group(0))
        if v is None:
            return m.group(0)
        n += 1
        return str(v)
    text = re.sub(r"\bthe (?:number|digit|numeral|count|amount)(?: of [a-z]+(?: [a-z]+)?)?(?: (?:spoken|said|heard|read out|shown|pictured|seen))? "
                  r"(?:in|on|from|of) " + MODAL, the_number, text, flags=re.I)
    return text, n
