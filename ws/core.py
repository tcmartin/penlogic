"""Typed values, the operation registry and the router.

See WORKSPACE-MAP.md for the design. Values flow between modules as plain Python data inside
flow.py's history; the classes below mark the kinds flow.py does not know (image, audio, grid,
program, objects) so that flow's word and list rules refuse them instead of misreading them.
"""
import json, math, re
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent


# ---------------------------------------------------------------------------- value kinds
class Media:
    def __init__(self, raw, path=""):
        self.raw, self.path = raw, path

    def __str__(self):
        raise TypeError("media has no text form")


class Image(Media):
    kind = "image"


class Audio(Media):
    kind = "audio"


class Grid(tuple):
    """A grid of colours 0-9, shown as rows of digits."""
    kind = "grid"

    def __new__(cls, rows):
        return super().__new__(cls, tuple(tuple(int(v) for v in r) for r in rows))

    def __str__(self):
        return "\n".join(" ".join(map(str, r)) for r in self)


class Program:
    kind = "program"

    def __init__(self, code, name, source=""):
        self.code, self.name, self.source = code, name, source

    def __str__(self):
        body = [l for l in self.code.splitlines() if l.strip() and not l.strip().startswith("import ")]
        return "\n".join(body)


def kind_of(v):
    if hasattr(v, "kind"):
        return v.kind
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "number" if re.fullmatch(r"-?\d+(?:\.\d+)?", v.strip()) else "word"
    if isinstance(v, date):
        return "date"
    if isinstance(v, list):
        return "list"
    return "other"


# ---------------------------------------------------------------------------- registry
class Op:
    def __init__(self, name, fn, ins, out, cues, module):
        self.name, self.fn, self.ins, self.out, self.module = name, fn, tuple(ins), out, module
        self.cues = set(cues.split())

    def __repr__(self):
        return f"<{self.name} {self.ins}->{self.out}>"


OPS = {}


def op(name, ins=(), out="any", cues=""):
    """Register fn(ws, phrase) -> value (or None / raise Fail) as a workspace operation."""
    def deco(fn):
        OPS[name] = Op(name, fn, ins, out, cues, name.split(".")[0])
        return fn
    return deco


FLOW = Op("flow", None, (), "any", "", "flow")      # the PenLogic grammar as one candidate


# ---------------------------------------------------------------------------- router
STOP = set("the a an of in on at to for is are was be it its this that these those and or what how do does i my me you".split())
VERBS = set("apply run use write learn multiply add subtract divide reverse spell count take solve compute evaluate "
            "calculate find give tell classify name predict show square double halve".split())
NUMBER_HEAD = re.compile(r"^(?:how many|how much|(?:the )?(?:number|count|total|sum|product) of|count\b)", re.I)


def tokens(phrase):
    return [w for w in re.findall(r"[a-z]+", phrase.lower())]


class Router:
    """score(op) = seed + learned log-odds per (word, op).

    Seed: the PenLogic grammar first (it fails cleanly when it does not understand), then ops by
    number of cue words (capped at 2, so with no learning an op never outranks the grammar)."""
    FLOW_SEED = 3.0

    def __init__(self, table=None, learned=True):
        self.table = table if table is not None else {}
        self.learned = learned

    @classmethod
    def load(cls, path=HERE / "router_table.json", learned=True):
        t = json.loads(Path(path).read_text()) if Path(path).exists() else {}
        return cls(t, learned)

    def weight(self, word, name):
        c = self.table.get(name, {}).get(word)
        if not c:
            return 0.0
        good, bad = c
        return math.log((good + 0.5) / (bad + 0.5))

    def features(self, phrase, level):
        ws = [w for w in tokens(phrase) if w not in STOP]
        return [level + ":*"] + ws

    def rank(self, phrase, kinds, level, wants=None):
        """Candidates in try order: [(score, op)], op may be FLOW. kinds: kinds bindable now."""
        feats = self.features(phrase, level)
        words = set(feats[1:])
        head = re.match(r"\W*(?:(?:and|then|now|so|also|please|finally)\s+)*(\w+)", phrase.lower())
        verb = head.group(1) if head and head.group(1) in VERBS else None
        out = []
        for o in [FLOW] + list(OPS.values()):
            if o is not FLOW:
                if any(k not in kinds for k in o.ins):
                    continue                                  # typed signature cannot be bound
                if wants == "number" and o.out not in ("number", "any"):
                    continue
                if verb and verb not in o.cues:
                    continue                                  # a clause led by another op's verb
                seed = min(2, len(words & o.cues))
                if seed == 0:
                    continue
            else:
                seed = self.FLOW_SEED
            learned = sum(self.weight(f, o.name) for f in feats) if self.learned else 0.0
            out.append((seed + learned, o))
        out.sort(key=lambda x: -x[0])
        return out

    # counts only accumulate; halve when a row grows large (no forgetting of the sign)
    def credit(self, phrase, level, name, good):
        row = self.table.setdefault(name, {})
        for f in self.features(phrase, level):
            c = row.setdefault(f, [0, 0])
            c[0 if good else 1] += 1
            if c[0] + c[1] > 200:
                c[0], c[1] = c[0] / 2, c[1] / 2

    def save(self, path=HERE / "router_table.json"):
        Path(path).write_text(json.dumps(self.table, indent=0, sort_keys=True))
