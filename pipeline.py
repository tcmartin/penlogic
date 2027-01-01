"""Helpers: number words, dates, word neighbours, list-rule induction, arithmetic, open synonyms."""

import json, re
from datetime import date
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).parent
NUMW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}
MON = r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\w*\.?"


def words(n):
	n = int(n)
	if n < 0:
		return "minus " + words(-n)
	if n < 20:
		return NUMW[n]
	if n < 100:
		return TENS[n // 10] + ("-" + NUMW[n % 10] if n % 10 else "")
	if n < 1000:
		return NUMW[n // 100] + " hundred" + (" and " + words(n % 100) if n % 100 else "")
	if n < 1_000_000:
		return words(n // 1000) + " thousand" + (" " + words(n % 1000) if n % 1000 else "")
	return str(n)


def as_num(v):
	if isinstance(v, bool):
		return None
	if isinstance(v, (int, float)):
		return v
	if isinstance(v, str):
		s = v.strip().lower().replace(",", "")
		if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
			f = float(s)
			return int(f) if f == int(f) else f
		if s in NUMW:
			return NUMW.index(s)
		m = re.match(r"(\d+)", s)
		if m and re.fullmatch(r"\d+ (?:years? old|days?|objects?|people)", s):
			return int(m.group(1))
	if isinstance(v, list) and len(v) == 1:
		return as_num(v[0])
	return None


def clean(x):
	if isinstance(x, float) and x == int(x):
		return int(x)
	return x


def parse_date(s, year=None):
	s = s.lower()
	m = re.search(r"(?<!\d\s)" + MON + r"\s+(\d{1,2})(?!\d)(?:st|nd|rd|th)?,?\s*(\d{4})?", s)
	m2 = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + MON + r",?\s*(\d{4})?", s)
	if m2 and (not m or m2.start() < m.start()):
		d, mon, y = int(m2.group(1)), m2.group(2), m2.group(3)
	elif m:
		mon, d, y = m.group(1), int(m.group(2)), m.group(3)
	else:
		return None
	mon = next(v for k, v in MONTHS.items() if k.startswith(mon[:3]))
	y = int(y) if y else year
	if y is None:
		return (mon, d)
	try:
		return date(y, mon, d)
	except ValueError:
		return None


def tables():
	t = {}
	for l in __import__("zlib").decompress((HERE / "tables.z").read_bytes()).decode().split("\n"):
		if l[:1] == "=":
			k = t[l[1:]] = []
		elif l:
			k.append(l.split("\t"))
	return t


TAB = tables()  # tables.z: regex and word tables (tables.txt, build_tables.py)
J = dict(TAB.get("J", []))
RULES = json.loads(J.get("learned_rules.json", "{}"))
CHOOSE, TRACE = None, []
shape = lambda prog: re.sub(r"\d+", "N", " + ".join(prog))


@lru_cache(None)
def neighbors():
	p = HERE / "weights-neighbors.json"
	return {w: [v for v, _ in ns[:12]] for w, ns in json.loads(p.read_text()).items()} if p.exists() else {}


@lru_cache(None)
def rel():
	R = {}
	for l in __import__("zlib").decompress((HERE / "relations.z").read_bytes()).decode().split("\n"):
		if l[:1] == "=":
			r = R[l[1:]] = {}
		elif l:
			w = l.split()
			r[w[0]] = w[1:]
	return R


def anto(a, b):
	A = rel()["ant"]
	return b in A.get(a, ()) or a in A.get(b, ())


def relword(k, w):
	R, w = rel(), w.lower()
	if k == "pl":
		return R["pl"].get(w, [w + "es" if re.search("(s|x|z|ch|sh)$", w) else w[:-1] + "ies" if re.search("[^aeiou]y$", w) else w + "s"])[0]
	if k == "pa":
		return R["past"].get(w, [w + "d" if w[-1] == "e" else w[:-1] + "ied" if re.search("[^aeiou]y$", w) else w + "ed"])[0]
	return (R["ant"].get(w) or [a for a, v in R["ant"].items() if w in v] or [None])[0]


# --- argument sources

class Ctx:
	def __init__(self, state, story, tool, demos, text):
		self.facts = state.get("facts", {})
		self.story = story
		self.tool = tool or {}
		self.demos = demos
		self.text = text

	def list_rule(self, s):
		if not self.demos:
			return None
		m = re.search(r"\[([\d,\s-]*)\]", s)
		if not m:
			return None
		from fragments import fragmented
		from learned import TEMPLATES
		from induction import run, pieces
		q = tuple(int(t) for t in re.findall(r"-?\d+", m.group(1)))
		prog = fragmented(tuple(self.demos), TEMPLATES, 6)
		# several one-piece rules fit the examples but disagree here: choose by the learned value of
		# each rule shape (learn_rules.py, TD(lambda) on training outcomes); else keep the search order
		fits = [(p,) for p in pieces(self.demos) if all(run((p,), x) == y for x, y in self.demos)]
		if len({run(f, q) for f in fits}) > 1:
			prog = max(fits, key=lambda f: RULES.get(shape(f), 0)) if not CHOOSE else CHOOSE(fits)
			TRACE.append(shape(prog))
		if prog:
			out = run(prog, q)
			return list(out) if out is not None else None
		import recurrence
		rule = recurrence.learn(tuple(self.demos))
		return list(recurrence.apply(rule, tuple(int(t) for t in re.findall(r"-?\d+", m.group(1))))) if rule else None

	def arithmetic(self, s):
		for m in re.finditer(r"[(\s]*-?\d+(?:\.\d+)?(?:[\s()]*[-+*/x×]\*?[\s(]*-?\d+(?:\.\d+)?[\s)]*)+", s):
			e = m.group(0).replace("x", "*").replace("×", "*").strip()
			if e.count("(") != e.count(")"):
				continue
			try:
				v = eval(e, {"__builtins__": {}}) if not re.search(r"\*\*\s*\d{3}", e) else None
				return clean(v) if v is not None and abs(v) < 1e15 else None
			except Exception:
				continue
		return None

	def synonym(self, s):
		m = re.search(r"\b(?:synonym|another word|other word|similar word)s? (?:for|of|to) (.+?)(?:[,.?!]|$)", s, re.I)
		if not m:
			return None
		target = m.group(1).strip()
		w = target.strip("'\" ").lower().split()[-1]
		ns = neighbors().get(w, [])
		good = [v for v in ns if not v.startswith(w[:3]) and not re.match(r"(?:un|in|im|dis|non)" + re.escape(w[:4]), v) and not anto(w, v)]
		return good[0] if good else None


SC, SP = {}, {}


def st(t, op="main"):  # the structure layer's frames (nnstruct, a separate process; its models are data outside the budget)
	import os, subprocess, sys
	if (op, t) not in SC:
		try:
			if os.getpid() not in SP:  # one server per process (the evaluators fork)
				SP[os.getpid()] = (subprocess.Popen([sys.executable, "-B", "-m", "nnstruct", "serve"], cwd=os.environ.get("NNSTRUCT", str(HERE.parent.parent / "penlogic-data/nnstruct-freeze2")), stdin=-1, stdout=-1, stderr=-3, text=True))
			p = SP[os.getpid()]
			p.stdin.write(json.dumps({"op": op, "text": t}) + "\n")
			p.stdin.flush()
			SC[op, t] = json.loads(p.stdout.readline())["result"]
		except Exception:
			SC[op, t] = None
	return SC[op, t]
