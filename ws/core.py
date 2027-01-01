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
VERBS = set("apply run use write learn multiply add subtract divide reverse spell count solve compute evaluate "
            "calculate classify predict square double halve".split())
NUMBER_HEAD = re.compile(r"^(?:how many|how much|(?:the )?(?:number|count|total|sum|product) of|count\b)", re.I)


def tokens(phrase):
    return [w for w in re.findall(r"[a-z]+", phrase.lower())]


class Router:
    """score(op) = seed + sum of learned weights for (feature, op); features are the phrase's content words
    plus its level ("clause:*" or "np:*").

    Seed: the PenLogic grammar first (it fails cleanly when it does not understand), then ops by
    number of cue words (capped at 2, so without learning an op never outranks the grammar), then
    ops whose input kinds can be bound but which share no cue word.

    Learning (ws/train_router.py) is a margin perceptron over dev outcomes: when a different choice at
    one decision turns a wrong or refused answer into a right one, the weights of that phrase's
    features move toward the choice that worked and away from the one that failed, just enough for
    it to rank first by a margin. Updates are sparse and local, so other decisions do not change."""
    FLOW_SEED = 3.0
    MARGIN = 0.5

    TD_WEIGHT = 1.0

    def __init__(self, table=None, learned=True, td=None):
        self.table = table if table is not None else {}
        self.learned = learned
        self.td = td or {}                 # TD values Q(op | phrase features), ws/td.py

    @classmethod
    def load(cls, path=HERE / "router_table.json", learned=True, td_path=HERE / "td_table.json"):
        from ws.settings import on
        t = json.loads(Path(path).read_text()) if Path(path).exists() else {}
        td = json.loads(Path(td_path).read_text()) if (on("td") and Path(td_path).exists()) else {}
        return cls(t, learned, td)

    def q(self, name, feats):
        row = self.td.get(name)
        return sum(row.get(f, 0.0) for f in feats) if row else 0.0

    def features(self, phrase, level):
        ws = [w for w in tokens(phrase) if w not in STOP]
        return [level + ":*"] + sorted(set(ws))

    def seed(self, o, words):
        return self.FLOW_SEED if o is FLOW else min(2, len(words & o.cues))

    def score(self, o, feats):
        s = self.seed(o, set(feats[1:]))
        if self.learned:
            row = self.table.get(o.name, {})
            s += sum(row.get(f, 0.0) for f in feats)
        if self.td:
            s += self.TD_WEIGHT * self.q(o.name, feats)
        return s

    def rank(self, phrase, kinds, level, wants=None):
        """Candidates in try order: [(score, op)], op may be FLOW. kinds: kinds bindable now."""
        feats = self.features(phrase, level)
        head = re.match(r"\W*(?:(?:and|then|now|so|also|please|finally)\s+)*(\w+)", phrase.lower())
        verb = head.group(1) if head and head.group(1) in VERBS else None
        out = []
        for o in [FLOW] + list(OPS.values()):
            if o is not FLOW:
                if any(k not in kinds for k in o.ins):
                    continue                                  # typed signature cannot be bound
                if wants in ("number", "list") and o.out not in (wants, "any"):
                    continue
                if verb and verb not in o.cues:
                    continue                                  # a clause led by another op's verb
            out.append((self.score(o, feats), o))
        out.sort(key=lambda x: -x[0])
        return out

    def update(self, phrase, level, good, bad):
        """Move weights so `good` outranks `bad` on this phrase by MARGIN. Returns the step size."""
        feats = self.features(phrase, level)
        ops = {o.name: o for o in [FLOW] + list(OPS.values())}
        gap = self.score(ops[bad], feats) - self.score(ops[good], feats) + self.MARGIN
        if gap <= 0:
            return 0.0
        upd = feats[1:] or feats[:1]       # content words; the level bias only for phrases without any
        step = gap / (2 * len(upd))
        for f in upd:
            g = self.table.setdefault(good, {})
            g[f] = round(g.get(f, 0.0) + step, 4)
            b = self.table.setdefault(bad, {})
            b[f] = round(b.get(f, 0.0) - step, 4)
        return step

    def save(self, path=HERE / "router_table.json"):
        Path(path).write_text(json.dumps(self.table, indent=0, sort_keys=True))
