"""Read-only category weights. Infer one missing link, then follow the user's stated rules."""

import hashlib, json, math, mmap, os, re
from functools import lru_cache
from pathlib import Path
from weight_space import ROOT, Space, WIDTHS, dot


class Categories:
    def __init__(self, root):
        self.space = Space(root)
        path = root / "wide"
        if (
            hashlib.sha256((root / "terms.json").read_bytes()).hexdigest()
            != (path / "vocab.sha256").read_text().strip()
        ):
            raise ValueError("Mismatched vocabulary")
        self.weights = json.loads((path / "metric.json").read_text())
        self.breadth = json.loads((root / "relations" / "model-old.json").read_text())[
            "breadth"
        ]
        self.tables = list(self.space.maps)
        self.widths = [*WIDTHS, 6656, 6656]
        for j in range(2):
            with (path / str(j)).open("rb") as f:
                if os.fstat(f.fileno()).st_size != len(self.space.index) * 6656:
                    raise ValueError("Wrong table size")
                self.tables.append(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        if len(self.breadth) != len(self.space.index) or len(self.weights) != 7:
            raise ValueError("Wrong fit size")

    @lru_cache(48)
    def vectors(self, term):
        i = self.space.index[term]
        rows = []
        for table, w in zip(self.tables, self.widths):
            row = memoryview(table)[i * w : (i + 1) * w].cast("b")
            mag = math.sqrt(dot(row, row)) or 1
            rows.append([v / mag for v in row])
        return rows

    def score(self, child, parent):
        a, b = self.vectors(child), self.vectors(parent)
        return dot([dot(x, y) for x, y in zip(a, b)], self.weights)

    def choose(self, child, parents):
        if not 2 <= len(parents) <= 24 or any(
            x not in self.space.index for x in [child, *parents]
        ):
            return
        ranked = sorted(((self.score(child, p), p) for p in parents), reverse=True)
        if ranked[0][0] > ranked[1][0]:
            return ranked[0][1]

    def broader(self, left, right):
        if left not in self.space.index or right not in self.space.index:
            return
        a, b = [self.breadth[self.space.index[t]] for t in (left, right)]
        if a != b:
            return left if a > b else right


@lru_cache(1)
def categories():
    if os.environ.get("PENLOGIC_FOLD"):
        from folded_space import tiny
        return tiny()
    return Categories(Path(os.environ.get("PENLOGIC_WEIGHTS", ROOT)))


WORD = r"[a-z]{2,32}"
ARTICLE = r"(?:(?:a|an|the) )?"


def question(text):
    q = text.lower().strip(" .?")
    m = re.fullmatch(
        r"(?:which|what) (?:is (?:the )?|term is )(?:broader|more general)(?: term| category)?[:,]? "
        + ARTICLE
        + "("
        + WORD
        + r") (?:or|and) "
        + ARTICLE
        + "("
        + WORD
        + ")",
        q,
    )
    if m:
        result = categories().broader(*m.groups())
        return (
            "My guess is that " + result + " is broader."
            if result
            else "I can't compare those terms reliably."
        )
    m = re.fullmatch(
        r"(?:which (?:category|group|action|verb) best (?:fits|describes) |what (?:kind|type) of thing is )"
        + ARTICLE
        + "("
        + WORD
        + r")[:,] (.+)",
        q,
    )
    if not m:
        m = re.fullmatch(
            r"is "
            + ARTICLE
            + "("
            + WORD
            + r") an? (?:kind|type|form|example) of (.+ or .+)",
            q,
        )
    if m:
        choices = [
            re.sub("^" + ARTICLE, "", t.strip())
            for t in re.split(r",(?: or)? | or ", m[2])
        ]
        if not all(re.fullmatch(WORD, x) for x in choices):
            return
        result = categories().choose(m[1], choices)
        return (
            "My best guess is " + result + "."
            if result
            else "I can't rank those categories reliably."
        )


def rules(body, query, history=()):
    suffix = re.search(r"(?i) using (?:my |the )?labels[.?!]*$", query)
    if suffix:
        query = query[: suffix.start()]
    lines = [x.strip() for x in re.split(r"[.;\n]", body.lower()) if x.strip()]
    if not 1 <= len(lines) <= 48:
        return
    graph = {}
    for line in lines:
        m = re.fullmatch(
            r"([a-z][a-z0-9_-]{0,31}) *-> *([a-z0-9][a-z0-9 _-]{0,50})", line
        )
        m = m or re.fullmatch(
            r"(?:every |each |a |an |the )?("
            + WORD
            + r") (?:is (?:a|an) |-> )("
            + WORD
            + r")",
            line,
        )
        if not m:
            m = re.fullmatch(
                r"(?:every |each |a |an |the )?("
                + WORD
                + r") (?:goes to|gets|receives|->) ([a-z0-9][a-z0-9 -]{0,50})",
                line,
            )
            if not m:
                return
        a, b = m.groups()
        if a in graph and graph[a] != b:
            return "The rules give conflicting destinations for " + a + "."
        graph[a] = b
    m = re.fullmatch(
        r"(?i)(?:where (?:does|should) "
        + ARTICLE
        + "("
        + WORD
        + r") (?:go|end up)|(?:classify|route) "
        + ARTICLE
        + "("
        + WORD
        + r")|what (?:is|category is) "
        + ARTICLE
        + "("
        + WORD
        + r")(?: in)?|what does "
        + ARTICLE
        + "("
        + WORD
        + r") (?:get|receive))\??",
        query.strip().rstrip(".!"),
    )
    if not m:
        return
    term = next(x.lower() for x in m.groups() if x)
    path = [term]
    guess = term not in graph
    if guess:
        if term in graph.values():
            return "The rules stop at " + term + "."
        roots = sorted(set(graph) - set(graph.values()))
        if suffix:
            from weight_space import lesson

            label = lesson([*history, dict(role="user", content="Classify: " + term)])
            if not label or label.lower() not in graph:
                return "I can't match a learned label to these rules."
            inferred = label.lower()
        else:
            inferred = categories().choose(term, roots)
        if not inferred:
            return "I can't infer a starting category from those rules."
        path.append(inferred)
    while path[-1] in graph:
        nxt = graph[path[-1]]
        if nxt in path:
            return "Those rules lead back to " + nxt + "."
        path.append(nxt)
    return (
        "My guess is " + path[-1] + ". I inferred the first step. "
        if guess
        else path[-1] + ". "
    ) + " → ".join(path)


def handle(messages):
    text = messages[-1].get("content")
    if not isinstance(text, str) or len(text) > 5000:
        return
    try:
        if not re.match(r"(?i)^(?:rules|links)\s*:", text):
            if re.match(r"(?i)^(which|what|is) ", text):
                reply = question(text)
                if reply:
                    return reply
            if not re.match(r"(?i)^(where|what|route |classify )", text):
                return
            prior = next(
                (
                    m.get("content")
                    for m in reversed(messages[:-1])
                    if m.get("role") == "user"
                ),
                None,
            )
            if (
                not isinstance(prior, str)
                or not re.match(r"(?i)^(?:rules|links)\s*:", prior)
                or len(prior) > 5000
            ):
                return
            return rules(
                re.split(r"(?i)\s+question:\s*", prior.split(":", 1)[1])[0],
                text,
                messages[:-1],
            )
        parts = re.split(r"(?i)\s+question:\s*", text.split(":", 1)[1], maxsplit=1)
        if len(parts) == 2:
            return rules(*parts, history=messages[:-1])
        if "->" in text or re.search(r"(?i)\bevery\b", text):
            return "Give me a starting word, for example “Route an eagle”."
    except (OSError, ValueError):
        return "The local category weights are unavailable."
