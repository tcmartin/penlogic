"""Non-neural answer selection. Static metrics supply features for a least-squares learner."""

import json, os, math, mmap, re
from pathlib import Path
from functools import lru_cache
from reader import words, STOP, stem

ROOT = Path(__file__).resolve().parent.parent / "glimmer-v1"
WIDTHS = (512, 256, 256, 256, 512)


def split(text):
    return list(dict.fromkeys(w for w in words(text) if w not in STOP))[:40]


def lexical(q, a):
    qs = {stem(w) for w in q}
    hits = sum(stem(w) in qs for w in a)
    return [
        len(a),
        sum(map(len, a)),
        hits,
        hits / max(1, len(a)),
        len(set(q) & set(a)),
        float(any(x.isnumeric() for x in a)),
    ]


def stats(row):
    if not row:
        return [0.0] * 6
    best = [max(r) for r in row]
    return [
        max(best),
        sum(best) / len(best),
        sum(map(sum, row)) / (len(row) * len(row[0])),
        sum(map(max, zip(*row))) / len(row[0]),
        best[-1],
        min(best),
    ]


class Space:
    widths = WIDTHS

    def __init__(self, root):
        self.kernel = (
            json.loads((root / "kernel.json").read_text())
            if (root / "kernel.json").is_file()
            else [1, 0, 0, 0, 1]
        )
        self.index = {
            w: i for i, w in enumerate(json.loads((root / "terms.json").read_text()))
        }
        self.maps = []
        for j, width in enumerate(WIDTHS):
            with (root / str(j)).open("rb") as f:
                table = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                if len(table) != len(self.index) * width:
                    raise ValueError("Wrong weight dimensions")
                self.maps.append(table)

    def ids(self, terms):
        return [self.index[w] for w in terms if w in self.index]

    def vector(self, j, i):
        n = self.widths[j]
        return memoryview(self.maps[j])[i * n : i * n + n].cast("b")

    def features(self, q, a):
        x, y = self.ids(q), self.ids(a)
        f = lexical(q, a) + [len(y), len(y) / max(1, len(a))]
        for j in range(len(WIDTHS)):
            lines = []
            if x and y:
                for v in x:
                    r = self.vector(j, v)
                    lines.append(
                        [
                            sum(map(int.__mul__, r, self.vector(j, u))) / 250000
                            for u in y
                        ]
                    )
            f.extend(stats(lines))
        return f

    def pooled(self, terms, j=4):
        rows = [self.vector(j, i) for i in self.ids(terms)]
        if not rows:
            return [0.0] * self.widths[j]
        v = list(map(sum, zip(*rows)))
        length = math.sqrt(sum(t * t for t in v)) or 1
        return [t / length for t in v]


def dot(x, y):
    from operator import mul

    return sum(map(mul, x, y))


class Selector(Space):
    def __init__(self, root):
        super().__init__(root)
        self.weights = json.loads((root / "fit.json").read_text())
        buf = memoryview((root / "bank.f32").read_bytes()).cast("f")
        if len(buf) != 512 * 512 or len(self.weights) != 39:
            raise ValueError("Incompatible metric fit")
        self.bank = [buf[i : i + 512] for i in range(0, len(buf), 512)]

    def scores(self, question, choices):
        q = split(question)
        projected = list(map(dot, zip(*self.bank), [self.pooled(q)] * 512))
        scores = []
        for text in choices:
            a = split(text)
            f = self.features(q, a) + [dot(projected, self.pooled(a))]
            scores.append(dot(f, self.weights))
        return scores


@lru_cache(1)
def selector():
    if os.environ.get("PENLOGIC_FOLD"):
        from folded_space import tiny
        return tiny()
    return Selector(Path(os.environ.get("PENLOGIC_WEIGHTS", ROOT)))


@lru_cache(1)
def label_space():
    """Share the full-coordinate tables with the relation scorer when installed."""
    if os.environ.get("PENLOGIC_FOLD"):
        from folded_space import tiny
        return tiny()
    root = Path(os.environ.get("PENLOGIC_WEIGHTS", ROOT))
    path = root / "wide" / "label-kernel.json"
    if not path.exists() or os.environ.get("PENLOGIC_COMPACT_LABELS") == "1":
        return selector()
    from category_transfer import categories

    model = categories()
    wide = Space(root)
    wide.widths = model.widths
    wide.maps = model.tables
    wide.kernel = json.loads(path.read_text())
    if len(wide.kernel) != len(wide.maps) or not all(
        math.isfinite(w) and w >= 0 for w in wide.kernel
    ):
        raise ValueError("Invalid label weights")
    return wide


def choose(text):
    """Handle explicit alternatives only. No implicit claims of calibrated confidence."""
    if len(text) > 1800:
        return
    m = re.fullmatch(r"(.{1,500}?\?)\s+(A[.)] .+)", text, re.S)
    if not m:
        return
    pieces = re.split(r"(?:^|\s)([A-F])[.)] +", m[2])
    pairs = list(zip(pieces[1::2], pieces[2::2]))
    if (
        not 2 <= len(pairs) <= 6
        or "".join(k for k, _ in pairs) != "ABCDEF"[: len(pairs)]
    ):
        return
    if any(not 0 < len(t.strip()) <= 200 or "\n" in t for _, t in pairs):
        return
    try:
        s = selector()
    except (OSError, ValueError):
        return
    answers = [v for k, v in pairs]
    if not s.ids(split(m[1])) or not any(s.ids(split(t)) for t in answers):
        return
    scores = s.scores(m[1], answers)
    if scores.count(max(scores)) != 1:
        return
    k, answer = pairs[scores.index(max(scores))]
    return f"My best guess is {k}. {answer} (Ranked by association, unverified.)"


def predict_labels(space, examples, query):
    """Fit a local kernel ridge classifier. Labels can be arbitrary strings."""
    memory = {}
    for sample, label in examples:
        term = sample.lower().strip()
        if term in memory and memory[term] != label:
            raise ValueError("Conflicting labels for " + term)
        memory[term] = label
    if query.lower().strip() in memory:
        return memory[query.lower().strip()]
    if not 2 <= len(memory) <= 48 or len(set(memory.values())) < 2:
        return

    def vector(t):
        ts = split(t)
        return [
            math.sqrt(w) * x
            for j, w in enumerate(space.kernel)
            if w > 0
            for x in space.pooled(ts, j)
        ]

    vectors = [vector(t) for t in memory]
    goal = vector(query)
    if not any(goal):
        return
    # Solve (K + lambda I) alpha = k(query). Group the coefficients by class.
    mat = [
        [dot(x, y) + (0.15 if i == j else 0) for j, y in enumerate(vectors)]
        + [dot(x, goal)]
        for i, x in enumerate(vectors)
    ]
    for i, row in enumerate(mat):
        d = row[i]
        row[:] = [t / d for t in row]
        for j, other in enumerate(mat):
            if i != j:
                c = other[i]
                other[:] = [x - c * y for x, y in zip(other, row)]
    votes = {}
    for row, label in zip(mat, memory.values()):
        votes[label] = votes.get(label, 0) + row[-1]
    ranked = sorted(votes, key=votes.get, reverse=True)
    if votes[ranked[0]] > votes[ranked[1]]:
        return ranked[0]


def prompt(text):
    if text.lower().startswith("/classify "):
        try:
            task = json.loads(text.split(" ", 1)[1])
            examples = task["examples"]
            q = task["query"]
            if (
                not isinstance(q, str)
                or len(q) > 300
                or not isinstance(examples, list)
                or not 2 <= len(examples) <= 48
                or not all(
                    isinstance(pair, list)
                    and len(pair) == 2
                    and all(isinstance(t, str) and 0 < len(t) <= 300 for t in pair)
                    for pair in examples
                )
            ):
                raise ValueError
            return (
                predict_labels(label_space(), examples, q)
                or "I can't distinguish those labels reliably."
            )
        except OSError:
            return "The local weight files are missing."
        except (TypeError, KeyError, ValueError, RecursionError):
            return "Use /classify with a JSON object containing examples as [text, label] pairs and a query. Give each text only one label."
    if "?" in text and ("A)" in text or "A." in text):
        return choose(text)


def lesson(messages):
    """Keep lessons in user turns only. An explicit new lesson resets the scope."""

    def read(m):
        t = m.get("content")
        return t.strip() if m.get("role") == "user" and isinstance(t, str) else ""

    def examples(t):
        m = re.fullmatch(r"(?is)(learn labels|add labels)\s*:\s*(.+)", t)
        if not m:
            return
        pairs = []
        for row in re.split(r"[;\n]+", m[2]):
            fields = [s.strip() for s in row.split("->")]
            if len(fields) != 2 or not all(0 < len(s) <= 180 for s in fields):
                return m[1].lower(), []
            pairs.append(fields)
        return m[1].lower(), pairs

    text = read(messages[-1])
    query = re.fullmatch(r"(?is)classify\s*:\s*(.{1,300})", text)
    if not query and not examples(text):
        return
    pending = []
    for m in reversed(messages):
        found = examples(read(m))
        if not found:
            continue
        name, pairs = found
        if not pairs:
            if m is messages[-1]:
                return "Use one example per line, like piano -> L."
            continue
        pending.append(pairs)
        if name == "learn labels":
            break
    if not pending:
        return
    memory = {}
    for batch in reversed(pending):
        if any(memory.get(x.lower(), y) != y for x, y in batch) or len(
            set((x.lower(), y) for x, y in batch)
        ) != len(set(x.lower() for x, y in batch)):
            if batch is pending[0] and not query:
                return "That batch gives a conflicting label. I kept the previous examples."
            continue
        if len(set(memory) | {x.lower() for x, y in batch}) > 48:
            if batch is pending[0] and not query:
                return "This lesson holds up to 48 examples. I skipped that batch."
            continue
        memory.update((x.lower(), y) for x, y in batch)
    if len(set(memory.values())) < 2:
        return "Give me examples of at least two labels."
    try:
        model = label_space()
    except (OSError, ValueError):
        return "The local weight files are missing."
    if not query:
        return f"I have {len(memory)} examples for {len(set(memory.values()))} labels in this chat."
    return (
        predict_labels(model, list(memory.items()), query[1])
        or "I can't distinguish those labels reliably."
    )
