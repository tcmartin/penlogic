"""Reading grid examples in the many layouts people write them in (round six).

Held-out sets 4 and 5 wrote ARC-style tasks in layouts the first extractor did not know, and every one of
those requests was refused before any solver ran:

    input / output blocks with no colon, "New input:" / "Puzzle:" / "Test:" for the test grid
    Before: / After: blocks with rows as digit strings ("120"), "---" between pairs, "After: ?" for the test
    dots for empty cells ("..12.")
    one pair per line with rows separated by slashes: "10/02 => 1010/0202", test "apply ... to 501/060"
    prose: "When the input is [[1, 2], [3, 4]], the output is [[3, 1], [4, 2]]. What happens to [[...]]?"

read(text) returns (pairs, test, rest_text) or None. Grids are lists of lists of ints (dot = 0).
"""
import ast, re

ROW_SP = re.compile(r"^\s*(?:\d[ ,\t]+)+\d\s*$")           # "0 2 0", "0, 2, 0"
ROW_CMP = re.compile(r"^\s*[\d.]+\s*$")                     # "120", "..12."
LABEL = re.compile(r"^\s*(?:(?:example|pair|grid|case|demo)\s*\d+\s*[,:]?\s*)?"
                   r"(input|output|before|after|in|out|test input|test grid|test|new input|new grid|puzzle|question|your turn|now)"
                   r"\s*(?:grid)?\s*:?\s*(\?)?\s*$", re.I)


def _row(line, dots):
    s = line.strip()
    if ROW_SP.match(s):
        return [int(x) for x in re.findall(r"\d", s)]
    if ROW_CMP.match(s) and (dots or "." not in s) and len(s) <= 30:
        return [0 if ch == "." else int(ch) for ch in s]
    return None


def _grid_ok(g):
    return g and len({len(r) for r in g}) == 1


def _blocks(text):
    """Labelled blocks: [(role, grid or None, first line index, last line index)]."""
    lines = text.split("\n")
    dots = bool(re.search(r"\bdots?\b|\bperiods?\b|\"\.\"|'\.'", text, re.I))
    out, i = [], 0
    while i < len(lines):
        m = LABEL.match(lines[i])
        if not m and re.match(r"^\s*[A-Za-z][\w\s,'-]{0,40}:\s*$", lines[i]) and i + 1 < len(lines) and _row(lines[i + 1], dots):
            m = re.match(r"^\s*(.*?)\s*:()\s*$", lines[i])     # any short "...:" label over rows is the test grid
            lab = "test"
        elif m:
            lab = m.group(1).lower()
        if m:
            role = "in" if lab in ("input", "before", "in") else "out" if lab in ("output", "after", "out") else "test"
            rows, j = [], i + 1
            while j < len(lines):
                r = _row(lines[j], dots)
                if r is None:
                    break
                rows.append(r)
                j += 1
            if (m.lastindex and m.lastindex >= 2 and m.group(2)) or not rows:
                out.append((role, None, i, j - 1))          # "After: ?" : the grid to find
            elif _grid_ok(rows):
                out.append((role, rows, i, j - 1))
            i = j
            continue
        i += 1
    return out, lines


def read_blocks(text):
    blocks, lines = _blocks(text)
    if len([b for b in blocks if b[1] is not None]) < 3:
        return None
    pairs, test, used = [], None, set()
    k = 0
    while k < len(blocks):
        role, g, a, b = blocks[k]
        if role == "in" and g is not None and k + 1 < len(blocks) and blocks[k + 1][0] == "out":
            if blocks[k + 1][1] is None:                  # "After: ?"
                test = g
            else:
                pairs.append((g, blocks[k + 1][1]))
            used |= set(range(a, blocks[k + 1][3] + 1))
            k += 2
            continue
        if (role == "test" or role == "in") and g is not None and not any(r == "out" for r, *_ in blocks[k + 1:]):
            test = g
            used |= set(range(a, b + 1))
        k += 1
    if not pairs or test is None:
        return None
    rest = "\n".join(l for n, l in enumerate(lines) if n not in used and not re.fullmatch(r"\s*-{3,}\s*", l))
    return pairs, test, rest


SLASH = r"[\d.]+(?:/[\d.]+)*"


def read_slashes(text):
    """'10/02 => 1010/0202' per line; test 'apply ... to 501/060'."""
    dots = "." in re.sub(r"[.!?]\s|\.$", "", text)
    pairs, spans = [], []
    for m in re.finditer(r"(?<![\w/])(" + SLASH + r")\s*(?:=>|->|→|becomes|turns into|gives)\s*(" + SLASH + r")(?![\w/])", text):
        a, b = _slash(m.group(1), dots), _slash(m.group(2), dots)
        if a and b and ("/" in m.group(1) or "/" in m.group(2) or len(m.group(1)) > 1):
            pairs.append((a, b))
            spans.append(m.span())
    if len(pairs) < 2:
        return None
    rest = text
    for s, e in sorted(spans, reverse=True):
        rest = rest[:s] + rest[e:]
    cands = [m for m in re.finditer(r"(?<![\w/\[])([\d.]+/[\d./]+)(?![\w/])", rest)]
    if not cands:
        return None
    m = cands[-1]
    test = _slash(m.group(1).rstrip("."), dots) or _slash(m.group(1), dots)
    if not test:
        return None
    end = m.start() + len(m.group(1).rstrip("."))          # keep the sentence's full stop
    rest = rest[:m.start()] + "the test grid" + rest[end:]
    return pairs, test, rest


def _slash(s, dots):
    rows = [r for r in s.split("/") if r]
    try:
        g = [[0 if ch == "." else int(ch) for ch in r] for r in rows]
    except ValueError:
        return None
    return g if _grid_ok(g) else None


GRID_LIT = r"\[\s*\[[\d,\s\[\]]*\]\s*\]"


def read_prose(text):
    """'When the input is [[..]], the output is [[..]].' ... 'What happens to [[..]]?'"""
    pairs, spans = [], []
    for m in re.finditer(r"(?:when|if)?\s*(?:the )?input is\s*(" + GRID_LIT + r")\s*,?\s*(?:then )?(?:the )?output is\s*(" + GRID_LIT + r")",
                         text, re.I):
        a, b = _lit(m.group(1)), _lit(m.group(2))
        if a and b:
            pairs.append((a, b))
            spans.append(m.span())
    if not pairs:
        return None
    rest = text
    for s, e in sorted(spans, reverse=True):
        rest = rest[:s] + rest[e:]
    ms = list(re.finditer(GRID_LIT, rest))
    if not ms:
        return None
    test = _lit(ms[-1].group(0))
    if not test:
        return None
    m = ms[-1]
    before = re.sub(r"(?:what|how) (?:happens|will happen|would happen|changes) (?:to|with)\s*$", "what is the output for ", rest[:m.start()], flags=re.I)
    rest = before + "the test grid" + rest[m.end():]
    return pairs, test, rest


def _lit(s):
    try:
        g = ast.literal_eval(s)
    except Exception:
        return None
    if isinstance(g, list) and g and all(isinstance(r, list) and r and all(isinstance(x, int) for x in r) for r in g) and _grid_ok(g):
        return g
    return None


def read(text):
    for f in (read_blocks, read_prose, read_slashes):
        r = f(text)
        if r:
            return r
    return None
