"""Value readers (Flow.np: memory, tool fields, story, puzzle, list rule, dates, references) and run(),
which parses each clause with spot.py and declines the request if any asking clause fails."""

import re
from datetime import date

import asks

from pipeline import Ctx, words, as_num, clean, parse_date, neighbors, anto, MON, TAB
S = dict(TAB["S"])


NEG = ("hate", "dislike", "detest", "loathe", "can't stand", "cannot stand", "don't like")
POS = ("like", "love", "enjoy", "adore", "prefer")


class Fail(Exception):
	pass


ERRS = (Fail, TypeError, ValueError, ZeroDivisionError, AttributeError, IndexError, KeyError)



REFTYPE = {
	"place": str, "room": str, "location": str, "weekday": str, "day": str, "word": str, "name": str, "synonym": str, "one": None, "answer": None,
	"result": None, "value": None, "number": "num", "count": "num", "total": "num", "sum": "num", "figure": "num", "amount": "num", "list": list, "letters": None,
}
TOOLFRAME, FILLER = set(TAB["TOOLFRAME"][0][0].split()), set(TAB["FILLER"][0][0].split())
REF = (r"(?:it|that|this|them|those|the (?:resulting|new|final) (?:list|number|word|value|figure|total|answer|count)|"
	   r"(?:the|that|this|the same) (?:" + "|".join(REFTYPE) + r")|the result(?:ing list)?)")


def todate(v):
	return date(*map(int, v.split("-"))) if isinstance(v, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", v) else v


def is_num(v):
	return as_num(v) is not None and not isinstance(v, (list, date, dict))


def show(v):
	if isinstance(v, tuple) and len(v) == 2:
		return date(2000, *v).strftime("%B %-d")
	if isinstance(v, date):
		return v.strftime("%A, %B %-d, %Y")
	if isinstance(v, list):
		return "[" + ", ".join(show(x) for x in v) + "]"
	if isinstance(v, float):
		v = clean(v)
		return f"{v:g}" if isinstance(v, float) else str(v)
	return str(v)


def letters(v):
	if isinstance(v, (list, dict, date)):
		raise Fail("letters of non-word")
	return sum(c.isalpha() for c in str(v))


class Flow:
	def pieces(self, raw):
		"""One clause: a list of (value, is_output, verdict), one per request in it."""
		import spot
		if not hasattr(self, "ctx"):
			self.ctx = spot.context_values(self.text or "")
		return spot.parse(self, raw, self.text, self.ctx)

	def clause(self, raw):  # the workspace's contract (ws/plan.py): one (value, is_output, verdict)
		self.xv, w = None, getattr(self, "ws", 0)
		try:
			r = self.pieces(raw)
		except Fail:
			try:
				v = w.fallback_np(raw.strip(" ?.!")) if w and re.match(r"\W*(?:which|what)\b", raw, re.I) else None
			except ERRS:
				v = None
			if v is None:
				raise
			return v, True, None  # a question no reading covers, answered from the host's board
		for v, *_ in r[:-1]:
			self.hist += [v] if v is not None else []
		if not r and w and self.xd != raw and re.search(r"\w", raw):  # nothing to ask here: let a host operation read the clause
			self.xd = raw
			try:
				return w.route(raw, "clause", self.no)
			except Fail:
				if self.xv is None:
					raise
				return self.xv, False, None  # a host value of its own kind (a program, a picture) named here
			finally:
				self.xd = None
		return r[-1] if r else (None, False, "__skip__")

	clause1, xd, inp, xv = clause, None, frozenset(), None

	def no(self):
		raise Fail("host only")

	def ext(self, s, whole=0):  # a host's own operations read a span (the workspace: board, perception, modules)
		w = getattr(self, "ws", 0)
		if not w or s.strip().lower() in self.inp:
			return
		try:
			return w.route(s, "np", self.no)
		except ERRS:
			return w.fallback_np(s) if whole else None

	def word_np(self, t):  # workspace compatibility
		try:
			return self.np(t)
		except Fail:
			if re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z]+)?", t.strip("?.!,;:'\" ")):
				return t.strip("?.!,;:'\" ")
			raise

	def __init__(self, state, story, tool, demos, text):
		self.c = Ctx(state, story, tool, demos, text)
		self.facts = state.get("facts", {})
		self.tool = tool or {}
		self.tool_name = (state.get("last_tool") or "")
		self.hist = []
		self.used = set()
		self.text = text

	# --- references
	def last(self, kind=None):
		for i in range(len(self.hist) - 1, -1, -1):
			v = self.hist[i]
			if kind == "num" and is_num(v):
				v = as_num(v)
			elif kind is date and isinstance(v, (date, tuple)):
				pass
			elif not (kind is None or kind is str and isinstance(v, str) and not re.fullmatch(r"-?\d+(?:\.\d+)?", v.strip())
					  or kind is list and isinstance(v, list)):
				continue
			self.used.add(i)
			return v
		raise Fail("no earlier value")

	def ref(self, s):
		m = re.fullmatch(REF, s)
		if not m:
			return None
		noun = s.split()[-1]
		return self.last(REFTYPE.get(noun) if noun in REFTYPE else None)

	# --- noun phrases
	def np(self, s):
		s = s.strip().strip("?.!,;:").strip()
		s = re.sub(r"^(?:the value of|the answer to|exactly)\s+", "", s, flags=re.I)
		s = re.sub(S["Q51"], "", s, flags=re.I)
		s = re.sub(r"^(?:the result of|the answer to|the value of|the outcome of)\s+(?=.*[\d\[])", "", s, flags=re.I)
		if not s:
			raise Fail("empty phrase")
		low = s.lower()
		m = re.fullmatch(r"(?:the )?number (\d+)", low)
		if m:
			return int(m.group(1))
		if asks.wnum(low) is not None and not low.isdigit():
			return asks.wnum(low)
		r = self.ref(low)
		if r is not None:
			return r
		if re.fullmatch(S["Q50"], low):
			return self.last(str)
		m = re.fullmatch(r"['\"‘“]([^'\"’”]+)['\"’”]", s)
		if m:
			return m.group(1)
		m = re.fullmatch(r"(?:the )?(?:word|name) ['\"‘“]?([A-Za-z]+)['\"’”]?", s)
		if m and m.group(1).lower() not in ("i", "that", "it"):
			return m.group(1)
		if re.fullmatch(r"-?\d+(?:\.\d+)?", low.replace(",", "")):
			return as_num(low.replace(",", ""))
		m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", low)
		if m:
			return date(*map(int, m.groups()))
		m = re.fullmatch(r"(.+?) (?:(?:comes? (?:round|around|up)|falls|lands) )?in (\d{4})", low)
		if m and not re.match(r"\d", m.group(1)):
			try:
				v = self.last(date) if re.fullmatch(r"(?:it|that(?: day| date)?|then|the same day|that birthday)", m.group(1)) else self.np(s[:m.end(1)])
			except Fail:
				v = None
			if isinstance(v, (date, tuple)):
				return date(int(m.group(2)), v.month, v.day) if isinstance(v, date) else date(int(m.group(2)), *v)
		m = re.fullmatch(r"(\w+(?:-\w+)?) (days?|weeks?) (after|before|from) (.+)", low)
		if m and asks.wnum(m.group(1)) is not None:
			v = self.np(s[m.start(4):])
			if isinstance(v, date):
				from datetime import timedelta
				return v + timedelta(asks.wnum(m.group(1)) * (7 if m.group(2)[0] == "w" else 1) * (-1 if m.group(3) == "before" else 1))
		if re.fullmatch(r"then|that (?:day|date)", low):
			return self.last(date)
		low = re.sub(r"^the (?=\d)", "", low)
		if re.fullmatch(r"(?:" + MON + r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{4}|\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + MON + r",?\s*\d{4})", low):
			d = parse_date(low)
			if isinstance(d, date):
				return d
		m = re.fullmatch(r"(?:the )?name of (.+)", low)
		if m:
			return self.np(s[m.start(1):])
		for f in (self.memory, self.listrule, self.toolref, self.logicref):
			v = f(s, low)
			if v is not None:
				return v
		if getattr(self, "ws", 0) and low not in self.inp:
			return self.sub(s, low)
		raise Fail(f"unknown phrase: {s}")

	def sub(self, s, low):  # in a host, a phrase nothing above reads is parsed as an expression by spot
		import spot
		try:
			if s[0] in "[(":
				return __import__("ast").literal_eval(s)
		except (ValueError, SyntaxError):
			pass
		K = "asked cur ctx chatter start qt strict".split()
		keep, self.inp, self.strict = [getattr(self, k, None) for k in K], self.inp | {low}, 0
		self.ctx = self.ctx if hasattr(self, "ctx") else ()
		try:
			t = spot.tokens(self, s, self.text)
			r = [(t[0][3],)] if len(t) == 1 and t[0][2] == "v" and t[0][1] - t[0][0] == len(s) else spot.parse(self, s, self.text, self.ctx)
		finally:
			self.inp -= {low}
			for k, v in zip(K, keep):
				setattr(self, k, v)
		r = [x[0] for x in r if x[0] is not None]
		if not r:
			raise Fail("no value")
		return r[-1]

	def memory(self, s, low):
		f = self.facts
		low = re.sub(r"'s name$| title$", "", low)
		def need(k):
			k = k if k in f else {"home": "origin", "origin": "home"}.get(k, k)
			if k not in f:
				raise Fail(f"no memory of {k}")
			return f[k]
		for p, k in ((r"my name|what i'?m called", "name"), (r"my (?:current )?age|how old i am", "age"),
					 (S["Q49"], "origin"),
					 (S["Q48"], "home"),
					 (r"my (?:job|work|occupation|profession|career)", "work")):
			if re.fullmatch(p, low):
				v = need(k)
				return as_num(v) if k == "age" else re.sub(r"^(?:as|at) (?:an? )?", "", v)
		m = re.fullmatch(r"my birthday(?: in (\d{4}))?", low)
		if m:
			d = parse_date(need("birthday"), int(m.group(1)) if m.group(1) else None)
			return d if d is not None else need("birthday")
		m = re.fullmatch(S["Q47"], low)
		if m and (m.group(1) or asks.kind(m.group(2)) in f.get("favorite", {})):
			fav = f.get("favorite", {})
			k = asks.kind(m.group(1) or m.group(2))
			if k not in fav:
				raise Fail("no such favourite")
			v = fav[k]
			n = asks.wnum(v)
			return n if n is not None else as_num(v) if is_num(v) else v
		m = re.fullmatch(S["Q46"], low)
		if m:
			tastes = f.get("taste", [])
			want = m.group(1)
			for k, v in reversed(tastes):
				if k == want or (want in NEG and k in NEG) or (want in POS and k in POS):
					w = v[-1] if isinstance(v, list) else v
					return re.sub(r"^the word ", "", w)
			raise Fail("no such taste")
		return None

	def holder(self, what):
		for p in self.people():
			got = self.ask(f"What is {p} carrying?")
			if got and str(what).lower() in got.split(","):
				return p
		raise Fail("nobody holds it")

	def people(self):
		return sorted({w for line in self.c.story for w in re.findall(r"\b([A-Z][a-z]+)\b", line)} - {"The", "Then", "After", "Afterwards", "Later", "Next", "Finally"})

	def ask(self, q):
		if any(" UNKNOWN " in line for line in self.c.story):
			raise Fail("a story event I cannot read")
		from events import reason
		return reason(" ".join(self.c.story + [q]))[0]

	def where(self, what):
		if not self.c.story:
			raise Fail("no story")
		w = str(what)
		if w.lower() in ("i", "me") and "name" in self.facts:
			w = self.facts["name"]
		q = f"Where is {w.capitalize()}?" if (w[:1].isupper() or w.capitalize() in self.people()) and not w.lower().startswith("the ") else f"Where is the {w.lower().removeprefix('the ')}?"
		a = self.ask(q)
		if not a or a == "Unknown":
			raise Fail("story does not say")
		return a

	def listrule(self, s, low):
		m = (re.fullmatch(r"(?:what )?(\[.*\]) (?:becomes|would become|turns into)", low)
			 or re.fullmatch(r"(?:the )?(?:result|output) for (\[.*\])", low))
		if m:
			return self.apply_rule(self.np(s[m.start(1):m.end(1)]))
		return None

	def apply_rule(self, lst):
		if not isinstance(lst, list):
			raise Fail("rule needs a list")
		v = self.c.list_rule("[" + ", ".join(str(int(x)) for x in lst) + "]")
		if v is None:
			raise Fail("no rule fits")
		return v

	def toolref(self, s, low):
		if not self.tool:
			return None
		keys = {k.lower().replace("_", " "): v for k, v in self.tool.items()}
		m = (re.fullmatch(S["Q45"], low))
		cands = []
		for k, v in keys.items():
			for pat in (rf"(?:the |my |its |his |her |their |this )?{re.escape(k)}(?: (?:from|in|of|on|for) (?:the |my |that |this )?[\w ]+)?",
						rf"[\w]+'s {re.escape(k)}", rf"(?:the )?{re.escape(k)} of [\w ]+"):
				if re.fullmatch(pat, low):
					cands.append((len(k), v))
		if cands:
			return todate(max(cands)[1])
		words_ = set(re.findall(r"[a-z]+", low))
		if getattr(self, "strict", 0) or words_ & {"plus", "minus", "times", "divided", "and", "over", "multiplied"} or re.search(r"\d", low):
			return None
		fuzzy = [(len(k), v) for k, v in keys.items() if set(k.split()) <= words_ and len(words_ - set(k.split()) - FILLER) <= 3 and not re.search(asks.OPWORDS, low)]
		if fuzzy:
			return todate(max(fuzzy)[1])
		d = self.derived(low, keys)
		if d is not None:
			return d
		# field names by stem or word neighbours (two hops)
		flat = {" ".join(k): v for k, v in __import__("spot").flat(self.tool)}
		ns = neighbors()
		S1 = lambda x: {x[:4]} | {y[:4] for y in ns.get(x, [])}
		S2 = lambda x: S1(x).union(*[S1(y) for y in ns.get(x, [])[:6]])
		ws = [w for w in re.findall(r"[a-z]+", low) if w not in TOOLFRAME]
		score = {}
		for k in flat:
			for w in ws:
				r = max((3 if w[:4] == t[:4] else 2 if t[:4] in S1(w) or w[:4] in S1(t) else 1 if t[:4] in S2(w) or w[:4] in S2(t) else 0) for t in k.split())
				score[k] = score.get(k, 0) + r
		top = sorted(score.items(), key=lambda x: -x[1])
		hit = [w for w in ws if any(w[:4] == t[:4] or t[:4] in S2(w) or w[:4] in S2(t) for k in flat for t in k.split())]
		if top and top[0][1] >= 1 and (len(top) == 1 or top[1][1] < top[0][1]) and len(ws) - len(hit) <= min(1, len(hit)):
			v = flat[top[0][0]]
		elif re.search(r"\b(?:date|day|when|then|event)\b", low) and len([k for k in flat if isinstance(todate(flat[k]), date)]) == 1 and len([w for w in ws if w not in hit and not re.match(r"date|day|when|then|event|calendar|leave|depart|join|start|happen", w)]) <= 1:
			v = next(flat[k] for k in flat if isinstance(todate(flat[k]), date))
		elif re.search(r"\bhow much\b|\bcost\b", low) and any("price" in k for k in flat):
			v = next(flat[k] for k in flat if "price" in k)
		else:
			return None
		return todate(v)

	def derived(self, low, keys):
		num = {" ".join(k): as_num(v) for k, v in __import__("spot").flat(self.tool) if is_num(v)}
		q = [v for k, v in num.items() if re.search(r"\b(?:quantity|items|count|qty|units|hours|days|nights|visits|sessions|kg|litres)$", k)]
		p = [v for k, v in num.items() if re.search(r"\b(?:price|rate|fee)(?: (?:per|each) \w+)?$", k) and not re.search(r"express|shipping|discount", k)]
		if re.search(r"\b(?:total|cost|price|bill|charge|owe|pay)\b", low) and len(q) == len(p) == 1 and not re.search(r"\bunit\b", low):
			return clean(q[0] * p[0] + sum(num.get(k, 0) for k in ("shipping", "tax")) - num.get("discount", 0) * bool(re.search(r"discount|after", low)))
		dates = {k: todate(v) for k, v in keys.items() if isinstance(todate(v), date)}
		if re.search(r"\b(?:nights?|days?|long|length|stay|duration)\b", low) and len(dates) == 2:
			a, b = sorted(dates.values())
			return (b - a).days
		return None

	# --- truth-teller puzzles (asks.py)
	def logicref(self, s, low):
		if not hasattr(self, "_puzzle"):
			self._puzzle = asks.puzzle(self.text, self.facts.get("name", "Me"), self.tool)
		return asks.pq(low, self._puzzle, self.facts.get("name", "Me"))

	def pick_synonym(self, target, opts):
		target = str(target).lower()
		ns = neighbors()
		best, score = None, -1
		for o in opts:
			ol = o.lower()
			s = 0
			if ol in ns.get(target, []):
				s = max(s, 100 - ns[target].index(ol))
			if target in ns.get(ol, []):
				s = max(s, 100 - ns[ol].index(target))
			s += 3 * len(set(ns.get(target, [])) & set(ns.get(ol, [])))
			pair = [sorted((target, ol))]
			s = 999 if pair[0] in LEX["syn"] else -1 if pair[0] in LEX["ant"] or anto(target, ol) else s
			if s > score:
				best, score = o, s
		if score <= 0:
			raise Fail("no synonym evidence")
		return best


CONTEXT = [x[0] for x in TAB["CONTEXT"]]  # setup sentences, for the workspace (ws/plan.py)


def split_clauses(q):
	prot = re.sub(r"\[[^\]]*\]", lambda m: m.group(0).replace(",", "\u0001"), q.strip())
	prot = re.sub(r"(?<=\d),(?=\d{3}\b)", "", prot)
	prot = re.sub(r":\s*([a-z-]+(?:,\s*[a-z-]+)+,?\s*(?:or|and)\s+[a-z-]+)", lambda m: ": " + m.group(1).replace(",", "\u0002").replace(" or ", " \u0003 ").replace(" and ", " \u0004 "), prot)
	prot = re.sub(S["Q44"], lambda m: m.group(1).replace(",", "\u0002").replace(" or ", " \u0003 ").replace(" and ", " \u0004 "), prot)
	verbs = S["Q43"]
	prot = re.sub(r"(?:^|(?<=[.;?!] ))(\[[^\]]*\])\s*(?:->|→|=>)(?!\s*\[)", r"the output for \1 then", prot)
	prot = re.sub(r"\s*(?:->|→|=>)\s*", ". ", prot)
	parts = re.split(S["Q42"] + verbs + r"\b)|\s+(?:and then|then|and)\s+(?=" + verbs + r"\b)|,\s*and\s+(?=(?:the (?:sum|number|digit|count|total|product|digits)|its|their)\b)"
					 r"|,?\s*(?:and\s+)?(?:also\s+)?(?<!\w)\((?:\d|i{1,3}|iv)\)\s*|(?:[,;]\s*(?:and\s+)?|\s+and\s+)\([a-e]\)\s*|,\s*(?:and\s+)?(?:also\s+)?(?=[a-z]+\s+(?:me|us|whether|if|how|what|which|who|where)\b)", prot, flags=re.I)
	out = []
	for p in parts:
		if p and p.strip():
			out.append(p.replace("\u0001", ",").replace("\u0002", ",").replace("\u0003", "or").replace("\u0004", "and").strip())
	return out


import json, pathlib
LEX = json.loads(__import__("pipeline").J["learned_lexicon.json"])
LAST_FAIL = [None, False]
LAST_VALUES, LAST_PARTS = [], [0]


MODE = {"multi": False, "hard": bool(__import__("os").environ.get("HARDCOV"))}


def run(question, state, story, tool, demos, text, story_re=None, fact_res=(), prev=()):
	LAST_FAIL[0] = None
	fl = Flow(state, story, tool, demos, text)
	fl.hist = list(prev)
	outs = []
	import spot
	marks, fl.ctx = any(spot.marked(c) for c in split_clauses(question)), spot.context_values(text)
	for cl in split_clauses(question):
		if story_re is not None and story_re.match(cl) and not cl.rstrip().endswith("?") and not re.search(r"(?i)^(?:is|does|do|are)\b|\b(?:what|where|who|which|how|whether)\b", cl):
			continue
		if any(re.search(p, cl, 0 if k in ("name", "home", "origin") else re.I) for p, k in fact_res) and not re.search(r"(?i)\b(?:what|how|which|who|where|whether|count|multiply|add|subtract)\b", cl):
			continue
		cl = re.sub(r"^\W*(?:\(?\d\)|\d\.|q\d?:|first(?:ly)?,|second(?:ly)?,|third(?:ly)?,|finally,)\s*", "", cl, flags=re.I)
		try:
			res = fl.pieces(cl)
		except ERRS as e:
			if not spot.asks_for(cl, fl) and (asks.filler(cl) or marks):
				continue
			LAST_FAIL[0] = f"{cl!r}: {type(e).__name__} {e}"
			return None
		for v, is_out, verdict in res:
			if v is not None:
				fl.hist.append(clean(v) if isinstance(v, float) else v)
			outs.append((show(v) if v is not None else None, is_out, verdict, len(fl.hist) - 1 if v is not None else None))
	if not outs:
		return None
	# report: every verdict, the answers to questions along the way, and the final value
	parts = []
	LAST_VALUES[:] = fl.hist[len(prev):]
	LAST_PARTS[0] = 0
	for k, (v, is_out, verdict, i) in enumerate(outs):
		last = k == len(outs) - 1
		LAST_PARTS[0] += bool(verdict or last or is_out or i not in fl.used)
		if verdict:
			parts.append(verdict)
		elif last or is_out or i not in fl.used:
			nxt = outs[k + 1][2] if k + 1 < len(outs) else None
			if v is not None and v not in parts and not (nxt and nxt.startswith(v + " ")):
				parts.append(v)
	return "; ".join(parts) + "." if parts else None
