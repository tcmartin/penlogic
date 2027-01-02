"""From a request to a plan over workspace operations, and its execution.

answer(text, image=..., audio=..., pre=[...]) -> (reply, trace)

1. extractors turn context blocks (grids, examples, word problems, attachments) into input values;
2. flow.split_clauses splits the instruction into clauses;
3. every clause and every nested noun phrase goes through the router, which ranks the PenLogic
   grammar ("flow") and the registered operations; the first candidate that returns a value wins.
"""
import ast, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import flow  # noqa: E402
from flow import Fail  # noqa: E402
from flow import show as flow_show  # noqa: E402
from ws.core import Image, Audio, Grid, Program, Router, NUMBER_HEAD, kind_of  # noqa: E402
from ws.settings import on  # noqa: E402
from ws import board as wboard, chart, consume  # noqa: E402

# ---------------------------------------------------------------------------- literals
LIT = r"(\[(?:[^\[\]]|\[[^\[\]]*\])*\]|'[^']*'|\"[^\"]*\"|-?\d+(?:\.\d+)?|True|False)"


def lit(s):
    try:
        return ast.literal_eval(s)
    except Exception:
        return None


def is_grid(v):
    return isinstance(v, list) and v and all(isinstance(r, list) and r and all(isinstance(x, int) for x in r) for r in v) \
        and len({len(r) for r in v}) == 1


# ---------------------------------------------------------------------------- extractors
def extract_grids(text, ws):
    """ARC-style demonstrations, as labelled digit rows or as [[...]] -> [[...]] pairs."""
    lines = text.split("\n")
    blocks, out_lines, i = [], [], 0
    while i < len(lines):
        m = re.match(r"\s*(?:example \d+ )?(input|output|test input|test grid)\s*:\s*$", lines[i], re.I)
        if m:
            rows, j = [], i + 1
            while j < len(lines) and re.fullmatch(r"\s*\d(?:[ ,]+\d)*\s*", lines[j]):
                rows.append([int(x) for x in re.findall(r"\d", lines[j])])
                j += 1
            if rows:
                blocks.append((m.group(1).lower(), rows))
                i = j
                continue
        out_lines.append(lines[i])
        i += 1
    text = "\n".join(out_lines)
    pairs, test = [], None
    for k, (lab, g) in enumerate(blocks):
        if lab == "input" and k + 1 < len(blocks) and blocks[k + 1][0] == "output":
            pairs.append((g, blocks[k + 1][1]))
        elif lab.startswith("test"):
            test = g
    for m in list(re.finditer(LIT + r"\s*(?:->|→|=>)\s*" + LIT, text)):
        a, b = lit(m.group(1)), lit(m.group(2))
        if is_grid(a) and is_grid(b):
            pairs.append((a, b))
            text = text.replace(m.group(0), "", 1)
    m = re.search(r"test (?:grid|input)\s*:?\s*" + LIT, text, re.I)
    if m and is_grid(lit(m.group(1))):
        test = lit(m.group(1))
        text = text.replace(m.group(0), "", 1)
    if pairs and test:
        ws.inputs["grid_demos"] = [(Grid(a), Grid(b)) for a, b in pairs]
        ws.inputs["grid"] = Grid(test)
    elif on("gridread"):
        from ws import gridread
        r = gridread.read(text)
        if r:
            pairs, test, text = r
            ws.inputs["grid_demos"] = [(Grid(a), Grid(b)) for a, b in pairs]
            ws.inputs["grid"] = Grid(test)
            ws.stats["gridread"] = ws.stats.get("gridread", 0) + 1
    return text


def read_call_examples(text):
    """f(2) = 4, f(5) = 10 ... -> [([2], 4), ([5], 10)]"""
    out, spans = [], []
    for m in re.finditer(r"\b[a-z]\(([^()]*)\)\s*(?:=|==|is|returns|gives)\s*", text):
        args = lit("[" + m.group(1) + "]")
        r = re.match(LIT, text[m.end():])
        if args is None or not r:
            continue
        out.append((args, lit(r.group(1))))
        spans.append((m.start(), m.end() + r.end()))
    return out, spans


def extract_examples(text, ws):
    ex, spans = read_call_examples(text)
    if len(ex) < 2:
        ex, spans = [], []
        mapping = re.search(r"\b(?:maps?|turns?|sends?|converts?|changes?|transforms?)\b", text, re.I)
        arrow = r"\s*(?:->|→|=>|\binto\b" + (r"|\bto\b|\bgives\b|\bbecomes\b|\breturns\b" if mapping else "") + r")\s*"
        for m in re.finditer(LIT + arrow + LIT, text):
            a, b = lit(m.group(1)), lit(m.group(2))
            if a is None or b is None or is_grid(a):
                continue
            ex.append(([a], b))
            spans.append(m.span())
    if len(ex) >= 2:
        ws.inputs["examples"] = ex
        ws.list_demos = [(tuple(a[0]), tuple(b)) for a, b in ex if isinstance(a[0], list) and isinstance(b, list)
                         and all(isinstance(x, int) for x in a[0] + b)] or None
        for s, e in sorted(spans, reverse=True):
            tail = re.match(r"\s*(?:,\s*)?(?:and\s+(?=\W|$|['\"\[\w]+\s*(?:->|into)|[a-z]\())?", text[e:])
            text = text[:s] + "\u0005" + text[e + tail.end():]
        text = re.sub(r"\s*\u0005(?:\s*\u0005)*\s*", " ", text)
        text = re.sub(r"\s+([,.?!])", r"\1", text)
        text = re.sub(r":\s*(?=[.?!]|$)", ".", text).replace("..", ".")
        text = re.sub(r",\s*(?=and\b)", " ", text)
    return text


NUMWORDS = r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|half|twice|dozen)\b"
INSTR = re.compile(r"^(?:add|multiply|subtract|divide|write|solve|compute|evaluate|calculate|find|what|how|is|are|count|take|give|"
                   r"learn|apply|run|use|square|double|halve|reverse|spell|tell|given|here|examples?|from|test|predict|on|pick|which|"
                   r"name|classify|my|i|i'm|today|then|and|also|so|now|finally|next|please|if|does|do|can|could|f\()", re.I)
MEDIA = re.compile(r"\b(?:picture|image|photo|grid|cells?|recording|audio|spoken|letters?|vowels?)\b", re.I)


QUESTION = r"how (?:many|much)\b"   # "what is the total ...?" tried: the guess op answered it wrongly (t55), so not used


def extract_problem(text, ws):
    """A word problem: statement sentences with quantities, then a How many / How much question."""
    sents = [s for s in re.split(r"(?<=[.?!])\s+|(?<=:)\s+(?=[A-Z])", text.strip()) if s.strip()]
    for i, s in enumerate(sents):                 # "If <statement>, how many ...?" -> statement + question
        m = re.fullmatch(r"(?:if|suppose|say) (.+?),\s*(how (?:many|much) .+\?)", s.strip(), re.I)
        if m and re.search(r"\d|" + NUMWORDS, m.group(1), re.I):
            sents[i:i + 1] = [m.group(1)[0].upper() + m.group(1)[1:] + ".", m.group(2)[0].upper() + m.group(2)[1:]]
    if getattr(ws, "board", None) is not None:        # "as many eggs as the number spoken in the audio" -> "4 eggs"
        for i, s in enumerate(sents):
            if not re.match(QUESTION, s, re.I):
                g, n = wboard.ground(ws, s)
                if n:
                    ws.trace.append(("ground", s, g))
                    ws.stats["ground"] = ws.stats.get("ground", 0) + n
                    sents[i] = g
    for qi, q in enumerate(sents):
        if not re.match(QUESTION, q, re.I) or MEDIA.search(q) or not q.rstrip().endswith("?"):
            continue
        st = []
        k = qi - 1
        while k >= 0 and (re.search(r"\d|" + NUMWORDS, sents[k], re.I) and not INSTR.match(sents[k])
                          and not re.search(r"\b(?:i'm|i am|my)\b", sents[k], re.I) and not sents[k].rstrip().endswith((":", "?"))):
            st.insert(0, sents[k])
            k -= 1
        if not st:
            continue
        ws.inputs["problem"] = " ".join(st + [q])
        ws.problem_question = q
        consumed = k >= 0 and re.search(r"\b(?:answer|result|solution) (?:to|of)\s*:\s*$", sents[k], re.I)
        if consumed:
            sents[k] = re.sub(r"\s*:\s*$", " the problem.", sents[k])
        keep = sents[:k + 1] + ([] if consumed else [q]) + sents[qi + 1:]
        return " ".join(keep)
    return text


def extract_age(text, ws):
    m = re.search(r"\bI(?:'m| am) (\d{1,3})(?! years)\b(?!\s*(?:[a-z]))|\b[Mm]y age is (\d{1,3})\b", text)
    if m:
        ws.state["facts"].setdefault("age", f"{m.group(1) or m.group(2)} years old")
        text = text[:m.start()] + text[m.end():]
    return text


def seed_grids(text, ws):
    """Post grid facts as soon as grids are extracted, so later extractors can ground text in them."""
    if on("board"):
        wboard.seed(ws, media=False)
    return text


EXTRACTORS = [extract_grids, seed_grids, extract_examples, extract_problem, extract_age]


# ---------------------------------------------------------------------------- the grammar, extended
def normalise(s):
    """Wording that flow.py's grammar almost covers: move it to the form flow knows."""
    s = re.sub(r"\bmultiply (.+?) by itself\b", r"square \1", s, flags=re.I)
    s = re.sub(r"\b(.+?) (?:times|multiplied by) itself\b", r"\1 squared", s, flags=re.I)
    s = re.sub(r"\s*,?\s+when (?:it is |it's |it is )?(?:written|spelled|spelt) out(?: in words)?", " written out", s, flags=re.I)
    s = re.sub(r"\s*,?\s+when (?:it is |it's )?(?:written|spelled|spelt) (?:in words|as a word)", " written out", s, flags=re.I)
    s = re.sub(r"\b(?:written|spelled|spelt) (in words|as a word)\b", r"\1", s, flags=re.I)
    s = re.sub(r"^(\W*(?:and |then |now )*)(?:tell me|say|work out) (how many .+)$", r"\1\2", s, flags=re.I)
    s = re.sub(r"\bhow many (\w+) (it|that|this|that word|that number|the word) (?:has|have|contains)\b", r"how many \1 does \2 have", s, flags=re.I)
    s = re.sub(r"\bhow many (letters|vowels|consonants) does (.+?) have written out\b", r"how many \1 are in \2 written out", s, flags=re.I)
    # "letters in X written out": the spelling applies to X, not to the count
    # only when X is a number ("that number written out"); for a word X ("the label ... as a word") the
    # spelling applies to the count, i.e. to the answer
    s = re.sub(r"\b(how many (?:letters|vowels|consonants) (?:are )?(?:there )?in|(?:the )?number of (?:letters|vowels|consonants) in) (.+?),? (?:written out|in words|as a word|spelled out)(?=\s*[?.!]?$)",
               lambda m: (m.group(1) + " the word for " + m.group(2))
               if re.search(r"\b(?:number|digit|answer|result|sum|total|product|count|it|that)\b", m.group(2), re.I)
               and not re.search(r"\b(?:label|name|word|class|colou?r|shape|thing|object)\b", m.group(2), re.I) else m.group(0),
               s, flags=re.I)
    return s


class WFlow(flow.Flow):
    """flow.py's value grammar whose noun phrases and clauses can also be answered by workspace ops."""

    def __init__(self, ws, *a):
        super().__init__(*a)
        self.ws = ws

    def np(self, s):
        try:
            return self.np0(s)
        except Fail:
            v = self.ws.fallback_np(s)
            if v is None:
                raise
            return v

    def np0(self, s):
        s2 = normalise(s.strip())
        try:
            return self.ws.route(s2, "np", lambda: flow.Flow.np(self, s2))
        except Fail:
            if s2 == s.strip():
                raise
            return self.ws.route(s.strip(), "np", lambda: flow.Flow.np(self, s.strip()))   # the reading as written

    def clause(self, raw):
        try:
            return self.clause0(raw)
        except Fail:
            r = self.ws.fallback_clause(raw)
            if r is None:
                raise
            return r

    def clause0(self, raw):
        n = normalise(raw)
        if n != raw:
            try:
                return self.clause1_routed(n)
            except Fail:
                pass                      # the normalised reading failed on types: try the reading as written
        return self.clause1_routed(raw)

    def clause1_routed(self, raw):
        raw = re.sub(r"^\s*(?:on|in) (what|which) (day|weekday|year|month)", r"\1 \2", raw, flags=re.I)
        raw = re.sub(r"^\s*(?:(?:then|and|now)\s+)*(?:tell me|say|work out|figure out)\s+what (.+?) (?:is|equals|comes to|makes)\s*([?.!]*)$",
                     r"what is \1\2", raw, flags=re.I)
        return self.ws.route(raw, "clause", lambda: flow.Flow.clause(self, raw))


class Workspace:
    def __init__(self, text, image=None, audio=None, pre=(), router=None, force=None):
        import chat
        self.state = chat.new_state()
        for t in pre:
            chat.remember(self.state, t)
        chat.remember(self.state, text)
        self.inputs, self.cache, self.trace, self.decisions = {}, {}, [], []
        self.force = dict(force or {})
        self.router = router or Router.load()
        self.list_demos = None
        self.problem_question = None
        self.names = {}
        if image:
            self.inputs["image"] = Image(image, "") if isinstance(image, bytes) else Image(Path(image).read_bytes(), image)
        if audio:
            self.inputs["audio"] = Audio(audio, "") if isinstance(audio, bytes) else Audio(Path(audio).read_bytes(), audio)
        self.stats, self.chart_memo, self.chart_off = {}, {}, 0
        self.board = wboard.Board()
        if on("board"):
            wboard.seed(self, grids=False)          # media facts first, so extractors can ground text in them
        rest = text
        for ex in EXTRACTORS:
            rest = ex(rest, self)
        self.rest = rest.strip()
        story = []
        for s in re.split(r"(?<=[.?!])\s+", text.strip()):
            if chat.EVENT.match(s) and not s.endswith("?"):
                story.append(s)
        pairs = re.findall(r"\[([\d,\s]*)\]\s*(?:->|→|=>)\s*\[([\d,\s-]*)\]", text)
        demos = self.list_demos
        if pairs:
            conv = lambda s: tuple(int(x) for x in re.findall(r"-?\d+", s))
            demos = [(conv(a), conv(b)) for a, b in pairs]
        self.flow = WFlow(self, self.state, story, None, demos, text)
        self.depth = 0
        self.attempts, self.explore, self.explore_eps = [], None, 0.0
        self.consume_stack = []
        self.probing, self.alt_log = False, []

    def probe_alternatives(self, phrase, order, chosen, v, flow_fn):
        """Measurement only (WS_PROBE_ALT=1): would another candidate also read this phrase, with a different
        value? Those are the competing readings a byte-LM ranker could choose between."""
        self.probing = True
        n_trace, n_hist = len(self.trace), len(self.flow.hist)
        try:
            for _, o in order[order.index((next(sc for sc, oo in order if oo is chosen), chosen)) + 1:]:
                try:
                    w = flow_fn() if o.fn is None else o.fn(self, phrase.strip().rstrip("?.!").strip())
                except Exception:
                    continue
                if w is not None and repr(w)[:60] != repr(v)[:60]:
                    self.stats["alt_disagree"] = self.stats.get("alt_disagree", 0) + 1
                    self.alt_log.append((phrase, chosen.name, repr(v)[:40], o.name, repr(w)[:40]))
        finally:
            del self.trace[n_trace:]
            del self.flow.hist[n_hist:]
            self.probing = False

    # ------------------------------------------------------------------ shared fallbacks (board, chart)
    def fallback_np(self, s):
        """A noun phrase nothing else read: blackboard retrieval, then the span chart."""
        if self.chart_off:
            return None
        wants = "number" if NUMBER_HEAD.match(s.strip()) else ("list" if re.match(r"(?:a|the) list\b", s.strip(), re.I) else None)
        if wants is None and chart.WH_WORD.match(s.strip()):
            wants = "word"                            # "which colour ..." asks for a word, never a number
        v = self.board.find(s, kind=wants)
        if v is not None:
            self.stats["board_np"] = self.stats.get("board_np", 0) + 1
            self.trace.append(("board", s, repr(v)[:40]))
            return v
        if on("chart"):
            return chart.read(self, s)
        return None

    def fallback_clause(self, raw):
        if self.chart_off or not on("chart"):
            return None
        r = chart.clause(self, raw)
        if r is not None:
            self.stats["chart_clause"] = self.stats.get("chart_clause", 0) + 1
            self.trace.append(("chart-clause", raw, repr(r[0])[:40]))
            return r
        return self.paraphrase_clause(raw)

    def paraphrase_clause(self, raw):
        """Hook for the shared paraphrase normaliser (penlogic-math/normalise, ws/worker_norm.py): a clause
        nothing reads is rewritten to canonical wording and read once more. Inactive until it lands."""
        if getattr(self, "in_paraphrase", False):
            return None
        from ws import workers
        t = None
        if on("framereader"):                          # the clause's frame, mapped to an operation's wording (ws/framereader.py)
            from ws import framereader
            fr = workers.get("struct").call("frames", timeout=60, text=raw, main_only=True).get("frames")
            t = framereader.rewrite(raw, fr)
            if t:
                self.in_paraphrase = True
                try:
                    out = self.flow.clause(t)
                    self.trace.append(("frame-reader", raw, t))
                    self.stats["frame_reader"] = self.stats.get("frame_reader", 0) + 1
                    return out
                except Fail:
                    t = None
                finally:
                    self.in_paraphrase = False
        if on("paraphrase"):
            w = workers.get("norm")
            if w.info is None or w.info.get("normaliser"):
                r = w.call("normalise", timeout=30, text=raw, domain="chat")
                if r.get("text") and r.get("confidence", 0) >= 0.5:
                    t = r["text"]
        if not t and on("structure"):                 # the structure layer's canonical wording of the clause
            t = workers.get("struct").call("canonical", timeout=60, text=raw).get("text")
            if t and t.strip() != raw.strip():
                self.stats["paraphrase_try"] = self.stats.get("paraphrase_try", 0) + 1
        if not t or t.strip() == raw.strip():
            return None
        self.in_paraphrase = True
        try:
            out = self.flow.clause(t)
            self.trace.append(("paraphrase", raw, t))
            self.stats["paraphrase"] = self.stats.get("paraphrase", 0) + 1
            return out
        except Fail:
            return None
        finally:
            self.in_paraphrase = False

    # ------------------------------------------------------------------ kinds and values
    def kinds(self):
        ks = {"text"} | set(self.inputs)
        ks |= {kind_of(v) for v in self.flow.hist}
        if "grid_demos" in self.inputs:
            ks.add("grid")
        if "examples" in self.inputs:
            ks.add("program")              # code.write can always make one
        return ks

    def latest(self, kind):
        for v in reversed(self.flow.hist):
            if kind_of(v) == kind:
                return v
        return None

    def last_num(self):
        return self.flow.last("num")

    def word_or_value(self, phrase):
        try:
            return self.flow.np(phrase)
        except Fail:
            return self.flow.word_np(phrase)

    def sub(self, phrase):
        """Resolve a sub-phrase through the whole grammar (flow + ops)."""
        return self.flow.np(phrase)

    # ------------------------------------------------------------------ routing
    def route(self, phrase, level, flow_fn):
        if self.depth > 25:
            raise Fail("too deep")
        if self.consume_stack:
            self.consume_stack[-1].append(phrase)      # a sub-phrase resolved by the operation running above
        wants = "number" if NUMBER_HEAD.match(phrase.strip()) else ("list" if re.match(r"(?:a|the) list\b", phrase.strip(), re.I) else None)
        cands = self.router.rank(phrase, self.kinds(), level, wants)
        k = len(self.decisions)
        self.decisions.append([level, phrase, [o.name for _, o in cands], None])
        start = self.force.get(k, 0)
        if self.force.get("only") and k in self.force:
            order = cands[start:start + 1]          # training: test exactly this alternative here
        else:
            order = cands[start:] + cands[:start] if start < len(cands) else cands
        if self.explore is not None and len(order) > 1 and self.explore.random() < self.explore_eps:
            j = self.explore.randrange(1, len(order))           # TD training: try another candidate first
            order = [order[j]] + order[:j] + order[j + 1:]
        last_err = None
        self.depth += 1
        try:
            for _, o in order:
                self.stats["tries"] = self.stats.get("tries", 0) + 1
                try:
                    if o.fn is None:
                        v = flow_fn()
                    else:
                        arg = re.sub(r"^(?:(?:then|and|now|so|also|please|finally|next|after that)\b[,\s]*)+", "",
                                     phrase.strip().rstrip("?.!").strip(), flags=re.I)
                        self.consume_stack.append([])
                        self.cur_level = level                 # the level of the phrase this op is reading
                        try:
                            v = o.fn(self, arg)
                        finally:
                            subs = self.consume_stack.pop()
                        if v is not None and on("consume"):
                            left = consume.leftover(o.name, arg, subs)
                            if left:
                                self.stats["consume_reject"] = self.stats.get("consume_reject", 0) + 1
                                self.trace.append(("consume", arg, f"{o.name} left {sorted(left)} unread"))
                                raise Fail(f"{o.name} did not read: {' '.join(sorted(left))}")
                        if v is not None and level == "clause":
                            v = (v, True, None)
                except Fail as e:
                    last_err = e
                    self.attempts.append((level, phrase, o.name, "fail"))
                    continue
                except (TypeError, ValueError, ZeroDivisionError, AttributeError, IndexError, KeyError) as e:
                    last_err = Fail(f"{type(e).__name__}: {e}")
                    self.attempts.append((level, phrase, o.name, "fail"))
                    continue
                if v is None or (level == "clause" and v[0] is None and v[2] is None):
                    self.attempts.append((level, phrase, o.name, "none"))
                    continue
                self.attempts.append((level, phrase, o.name, "ok"))
                self.decisions[k][3] = o.name
                self.trace.append((level, phrase, o.name))
                if os.environ.get("WS_PROBE_ALT") and level == "np" and not self.probing:
                    self.probe_alternatives(phrase, order, o, v, flow_fn)
                return v
        finally:
            self.depth -= 1
        raise last_err or Fail(f"no operation for: {phrase}")


def passage_reading(ws, pending, outs):
    """Statements nothing read and a quantity question nothing read are replayed together by the structure layer's
    passage state (who has what after each sentence); if it answers the question with every stated number used,
    the statements become facts of the discourse and the question gets that answer. Marked 'passage' for the arbiter."""
    import chat as _chat
    qs = [(cl, slot) for cl, slot in pending if re.match(r"\s*how (?:many|much)\b", cl, re.I) and cl.rstrip().endswith("?")]
    st = [(cl, slot) for cl, slot in pending if not cl.rstrip().endswith("?")]
    if len(qs) != 1 or not st:
        return
    from ws import workers
    q = qs[0][0].strip()
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", ws.flow.text or ws.rest) if x.strip()]
    story = [x for x in sents[:next((i for i, x in enumerate(sents) if x.rstrip("?.! ") == q.rstrip("?.! ")), len(sents))]
             if not x.endswith("?")]
    text = " ".join(story) + " " + q                   # the whole story before the question, not only unread parts
    r = workers.get("struct").call("passage", timeout=60, text=text)
    ws.trace.append(("passage", text[:80], {k: r.get(k) for k in ("answer", "asks", "numbers_unused", "error")}))
    if r.get("error") or r.get("answer") is None or r.get("numbers_unused"):
        return
    from flow import clean as _clean
    v = r["answer"]
    if isinstance(v, str) and re.fullmatch(r"-?\d+(?:\.\d+)?", v):
        v = float(v) if "." in v else int(v)
    qs[0][1][:] = [v, True, None]
    ws.flow.hist.append(v)
    for _, slot in st:
        outs[:] = [o for o in outs if o is not slot]
        slot[:] = [None, True, "__fact__"]
    ws.stats["passage"] = ws.stats.get("passage", 0) + 1


def show(v):
    if isinstance(v, (Grid, Program)):
        return str(v)
    return flow_show(v)


VERB = r"(?:run|apply|use|evaluate|write|learn|solve|classify|predict|give|tell|show|count|compute|find|multiply|add|subtract)"


def clauses(text):
    out = []
    for cl in flow.split_clauses(text):
        out += [p for p in re.split(r",?\s+and\s+(?=" + VERB + r"\b)|,\s+(?:then\s+)?(?=" + VERB + r"\b)", cl) if p.strip(" ,.")]
    return out


def run(ws):
    """flow.run, with the workspace grammar."""
    import chat
    fl = ws.flow
    todo = []
    for cl in clauses(ws.rest):
        if any(re.search(p, cl, 0 if i in (3, 4) else re.I) for i, p in enumerate(flow.CONTEXT)):
            continue
        if chat.EVENT.match(cl) and not cl.rstrip().endswith("?") and not re.match(r"(?:what|where|who|which|how|is|does|do|are)\b", cl, re.I):
            continue
        if any(re.search(p, cl, 0 if k in ("name", "home", "origin") else re.I) for p, k in chat.FACTS) and not re.search(r"\b(?:what|how|which|who|where|count|multiply|add|subtract)\b", cl, re.I):
            continue
        if re.fullmatch(r"\W*(?:thanks|thank you|ok(?:ay)?|cool|great|hi|hello|hey|here are (?:some )?examples|examples)\W*", cl, re.I):
            continue
        todo.append(cl)
    outs, pending, formats = [], [], []

    def attempt(cl):
        v, is_out, verdict = fl.clause(cl)
        if verdict == "__skip__":
            return "skip"
        if v is None and verdict is None:
            raise Fail("empty clause")
        if v is not None:
            fl.hist.append(flow.clean(v) if isinstance(v, float) else v)
            if on("board") and not isinstance(v, (Image, Audio)):
                ws.board.post(cl, v, kind_of(v), "clause")
        ws.board.tick()
        return [v, is_out, verdict]

    skip_next = False
    for cl in todo:
        if skip_next:                                  # the branch of a condition that is false
            skip_next = False
            ws.trace.append(("settle", cl, "skipped: its condition is false"))
            continue
        if on("knowledge"):
            from ws.mods.knowledge import condition
            c = condition(ws, cl) if re.match(r"\s*(?:if|when|in case)\b", cl, re.I) else None
            if c is not None:
                ws.trace.append(("settle", cl, f"condition {c}"))
                skip_next = not c
                continue
        try:
            r = attempt(cl)
        except Fail:
            if not on("settle"):
                raise
            ws.stats["settle"] = ws.stats.get("settle", 0) + 1
            d = chart.directive(ws, cl)
            if d and d[0] == "format":
                formats.append(d[1])
                continue
            if d and d[0] == "bind":                     # "Let n be the number of squares", "Call that n"
                binds = [(d[1], d[2])]
                if d[2] and re.search(r"\s+and\s+([a-z])\s*(?:=|be\b|equals?\b)", d[2]):
                    first, var2, rest2 = re.split(r"\s+and\s+([a-z])\s*(?:=|be\b|equals?\b)\s*", d[2], 1)
                    binds = [(d[1], first), (var2, rest2)]
                done = True
                for var, txt in binds:
                    try:
                        v = fl.last("num") if txt is None else fl.np(txt)
                    except Fail:
                        v = None
                    if v is None or isinstance(v, (Image, Audio)):
                        done = False
                        break
                    ws.names[var] = v
                    fl.hist.append(v)
                    ws.board.post(f"{var} the variable {var}", v, kind_of(v), "clause")
                    ws.trace.append(("settle", cl, f"bind {var} = {v!r}"[:60]))
                if done:
                    continue
            if d and d[0] == "facts":                    # stated facts go on the board, found later by their words
                from ws.chart import literal
                for subj, vtxt in d[1]:
                    v = literal(vtxt.strip()) if literal(vtxt.strip()) is not None else vtxt.strip("'\"")
                    ws.board.post(f"{subj} {subj}'s value number", v, kind_of(v), "memory")
                    ws.memory_facts = getattr(ws, "memory_facts", {})
                    ws.memory_facts[subj] = v
                ws.trace.append(("settle", cl, f"facts {d[1]}"[:80]))
                ws.stats["facts"] = ws.stats.get("facts", 0) + 1
                continue
            if d and d[0] == "fact":
                ws.names[d[1]] = d[2]
                ws.trace.append(("settle", cl, f"context: {d[1]} = {d[2]}"))
                continue
            if d and d[0] == "value":                    # "Start from March 3, 2026": the value becomes "it"
                try:
                    v = fl.np(d[1])
                except Fail:
                    v = None
                if v is not None:
                    fl.hist.append(v)
                    ws.board.post(cl, v, kind_of(v), "clause")
                    ws.trace.append(("settle", cl, "context value"))
                    continue
            if d and d[0] == "skip":
                ws.trace.append(("settle", cl, "skipped: only points at an input"))
                continue
            r = [None, False, None]
            pending.append((cl, r))
            ws.trace.append(("settle", cl, "deferred"))
        if r != "skip":
            outs.append(r)
    passes = 0
    while pending and passes < 4:                  # iterate until settled: retry deferred clauses on the richer board
        passes += 1
        left = []
        for cl, slot in pending:
            try:
                r = attempt(cl)
            except Fail:
                left.append((cl, slot))
                continue
            if r == "skip":
                outs[:] = [o for o in outs if o is not slot]
            else:
                slot[:] = r
                ws.trace.append(("settle", cl, f"resolved on pass {passes}"))
        if len(left) == len(pending):
            break
        pending = left
    if pending and on("passage"):
        passage_reading(ws, pending, outs)
        pending = [(cl, slot) for cl, slot in pending if slot[0] is None and slot[2] is None and slot[1] is not True]
    if pending:
        raise Fail("unresolved: " + pending[0][0])
    if formats:
        from ws.mods.words import apply as tf
        tgt = next((o for o in reversed(outs) if o[0] is not None), None)
        if tgt is None:
            raise Fail("nothing to format")
        for name in formats:
            tgt[0] = tf(name, tgt[0])
        tgt[1], tgt[2] = True, None
    ws.stats["n_out"] = len(outs)
    ws.stats["resolved_late"] = sum(1 for t in ws.trace if t[0] == "settle" and "resolved on pass" in str(t[2]))
    fin = next((o for o in reversed(outs) if o[0] is not None or o[2]), None)
    if fin is not None:
        ws.stats["final_" + ("verdict" if fin[2] else kind_of(fin[0]))] = 1
    outs = [(show(v) if v is not None else None, is_out, verdict) for v, is_out, verdict in outs]
    if getattr(ws, "photo_refused", False) and "image" in ws.inputs and re.search(
            r"\b(?:photo|picture|image|pic|photograph|pictured|shown|class|label|object|thing)\b", ws.rest, re.I):
        from ws.settings import on as _on
        if _on("imagenet"):
            raise Fail("the photo's label is too uncertain to use")   # a reading that skipped the photo is not trusted
    if not outs:
        raise Fail("nothing to answer")
    parts = []
    for k, (v, is_out, verdict) in enumerate(outs):
        last = k == len(outs) - 1
        if verdict:
            parts.append(verdict)
        elif last or is_out:
            nxt = outs[k + 1][2] if k + 1 < len(outs) else None
            if v is not None and v not in parts and not (nxt and nxt.startswith(v + " ")):
                parts.append(v)
    out = "; ".join(parts) + "."
    unsure = [w for mod, what, how in ws.trace if mod in ("vision", "speech") and isinstance(how, str) and "uncertain" in how
              for w in [{"classify": "the photo's label", "digit": "the spoken digit"}.get(what)] if w]
    if unsure:
        out += " (" + " and ".join(sorted(set(unsure))).capitalize() + " may be wrong: the classifier was unsure.)"
    if getattr(ws, "citations", None):                 # the QA pipeline's answers are shown with their sources
        out += " (Source: " + "; ".join(dict.fromkeys(ws.citations)) + ".)"
    return out


REFUSAL = "I can't answer that: I couldn't work out every part of the request."


def answer(text, image=None, audio=None, pre=(), router=None, force=None, explore=None, eps=0.0):
    import ws.mods  # noqa: F401  (registers the operations)
    w = None
    try:
        w = Workspace(text, image, audio, pre, router, force)
        w.explore, w.explore_eps = explore, eps
        try:
            text = run(w)
        finally:
            w.stats["board_hits"] = sum(1 for e in w.board.log if e[0] == "find")
            w.stats["soft"] = w.board.softened
        if on("arbiter"):                            # central arbitration (ws/arbiter.py)
            from ws import arbiter
            bad = arbiter.vetoed(w.stats)
            if bad:
                w.stats["arbiter_veto"] = 1
                w.withheld = text                     # kept for calibration: the answer the arbiter refused
                w.trace.append(("arbiter", "low-precision paths: " + ", ".join(bad), text[:80]))
                return REFUSAL, w
        return text, w
    except Fail as e:
        if w is not None:
            w.trace.append(("fail", str(e), None))
        return REFUSAL, w
    except Exception as e:  # a bug in a module must not crash the chat
        if w is not None:
            w.trace.append(("error", f"{type(e).__name__}: {e}", None))
        return REFUSAL, w
