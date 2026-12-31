"""Value spotting and typed search (SYSTEM-MAP section 7).

For a clause the grammar in flow.py cannot parse: find operation cues and typed values anywhere in it,
drop every other word, and search for compositions that use them all. Arguments come from the spans
beside an operation, or implicitly from the running value or values spotted elsewhere in the
conversation. The cheapest plan is answered only if no plan of near cost gives a different value.
"""
import json, pathlib, re
from datetime import date
import asks, flow as F
from pipeline import words, as_num, clean, parse_date, relword, MON

U = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
T = "twenty thirty forty fifty sixty seventy eighty ninety".split()
O = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split()
NW = r"\b(?:" + "|".join(U[1:] + T + ["hundred", "thousand"]) + r")\b"
re._MAXCACHE = max(re._MAXCACHE, 4096)     # many patterns are built at run time; avoid recompiling them
COST = {"imp": 1.0, "ctx": 1.5, "piece": 0.8, "lit": 3.0, "weak": 0.3, "conn": 0.1, "qtype": 1.0, "max": 2.5, "ref": 0.6, "side": 0.2, "margin": 0.5}
P = pathlib.Path(__file__).parent / "learned_spot.json"
COST.update(json.loads(P.read_text()) if P.exists() else {})


# ------------------------------------------------------------------ message normalisation
def chunks(ws):
	"""Number words -> numbers; 'three eight one' gives three chunks, 'twenty twenty eight' one year."""
	out, cur, big = [], None, 0
	for w in ws:
		if w == "and":
			continue
		if w in ("hundred", "thousand"):
			cur = (cur or 1) * (100 if w == "hundred" else 1000)
			big = 1
			continue
		v = U.index(w) if w in U else 20 + 10 * T.index(w)
		if cur is not None and (big and cur % 100 == 0 or cur >= 20 and cur % 10 == 0 and v < 10 and cur < 100):
			cur += v
		else:
			out += [] if cur is None else [cur]
			cur = v
	out.append(cur)
	if len(out) == 2 and out[0] in (19, 20) and 10 <= out[1] < 100:
		return [out[0] * 100 + out[1]]
	return out


def norm(s):
	"""Spoken numbers, ordinal dates and lists to digits; self-repairs ('42 um no 43') applied."""
	s = re.sub(r"\s+comma\s+", ", ", s)
	s = re.sub(r"\b([A-Za-z][a-z]+):\s*['\"‘“]([^'\"’”]+)['\"’”]", lambda m: m.group(0) if m.group(1).lower() in asks.STOPN else f"{m.group(1)} says {m.group(2)}", s)
	s = re.sub(r"\s+&\s+", " and ", s)
	s = re.sub(r"(?<=\w)\s*=\s*(?=[a-z])", " is ", s)
	s = re.sub(r"\b(" + "|".join(T[:2]) + r")[\s-](" + "|".join(O[:9]) + r")\b", lambda m: str(20 + 10 * T.index(m.group(1)) + O.index(m.group(2)) + 1), s, flags=re.I)
	od = lambda w: {"thirtieth": 30, "thirty-first": 31}.get(w.lower()) or O.index(w.lower()) + 1
	OR = r"(" + "|".join(O) + r"|thirtieth|thirty-first)"
	s = re.sub(r"\b" + OR + r"( of)? (?=" + MON + r")", lambda m: f"{od(m.group(1))} ", s, flags=re.I)
	s = re.sub(r"\b(" + MON + r") " + OR + r"\b", lambda m: f"{m.group(1)} {od(m.group(3))}", s, flags=re.I)

	def run(m):
		ws = re.split(r"[\s-]+", m.group(0).lower())
		c = chunks(ws)
		return str(c[0]) if len(c) == 1 else "[" + ", ".join(map(str, c)) + "]"
	s = re.sub(NW + r"(?:[\s-]+(?:and\s+)?" + NW + r")+", run, s, flags=re.I)
	s = re.sub(r"\[[^\]]*\]|(?<![\d,])\b(?:\d+|" + NW + r")(?:,\s*(?:\d+|" + NW + r")){2,}\b(?![\d])", lambda m: m.group(0) if m.group(0)[0] == "[" else "[" + ", ".join(str(chunks([w.lower()])[0]) if not w.isdigit() else w for w in re.split(r",\s*", m.group(0))) + "]", s, flags=re.I)
	V = r"\s+(?:goes to|turns into|becomes|gives)\b"

	def digits(m):
		pre, post, k = m.string[:m.start()], m.string[m.end():], len(m.group(0).split())
		if re.search(r"[\[,]\s*$", pre) or re.match(r"\s*[\],]", post) or not (k > 2 or re.match(V, post) or re.search(V[3:] + r"\s+$", pre)):
			return m.group(0)
		return "[" + ", ".join(m.group(0).split()) + "]"
	s = re.sub(r"\b\d+(?: \d+)+\b", digits, s)
	s = re.sub(r"\b(?:\d+|the (?:(?:um|uh|er) )?\w+)( years old)?,? (?:(?:um|uh|er|oh)\s+)*(?:actually,? |wait,? )*(?:no|sorry|i mean)[,\s]+(?:(?:it'?s|i'?m|the) )?(\d+|the \w+)(?: sorry)?\b", lambda m: m.group(2) + (m.group(1) or ""), s, flags=re.I)
	s = re.sub(r"(?:(?<=goes to )|(?<=turns into )|(?<=becomes ))(?:\d+|" + NW + r")(?:,\s*(?:\d+|" + NW + r"))+\b|\b(?:\d+|" + NW + r")(?:,\s*(?:\d+|" + NW + r"))+(?= (?:goes to|turns into|becomes)\b)", lambda m: "[" + ", ".join(str(chunks([w.lower()])[0]) if not w.isdigit() else w for w in re.split(r",\s*", m.group(0))) + "]", s, flags=re.I)
	return s


# ------------------------------------------------------------------ operations
class Y(str):
	"""A yes/no verdict; .v is the value it is about (kept as the running value)."""


def yes(v, ok, text):
	y = Y(f"{text}, so {'yes' if ok else 'no'}")
	y.v = v
	return y


def num(v):
	n = as_num(v) if F.is_num(v) else None
	if n is None:
		raise F.Fail("not a number")
	return n


def wd(v):
	if not isinstance(v, str) or not re.fullmatch(r"[A-Za-z][A-Za-z' -]*", v):
		raise F.Fail("not a word")
	return v


def lst(v):
	if not isinstance(v, list) or not all(F.is_num(x) for x in v):
		raise F.Fail("not a list")
	return v


def prime(n):
	n = num(n)
	ok = n == int(n) and n > 1 and all(n % k for k in range(2, int(n ** .5) + 1))
	return yes(n, ok, f"{F.show(n)} is {'' if ok else 'not '}prime")


def holder(f, w):
	return f.holder(wd(w).lower().removeprefix("the "))


def carry(f, w):
	return as_num(f.ask(f"How many objects is {wd(w).capitalize()} carrying?").replace("none", "0"))


def puz(f, q, *a):
	v = f.logicref(q, q % a if a else q)
	if v is None:
		raise F.Fail("puzzle")
	return v


def days(a, b):
	if not (isinstance(a, date) and isinstance(b, date)) or a == b:
		raise F.Fail("not two dates")
	return abs((b - a).days)


TW = r"(?:honest|truth ?-?tellers?|knights?|truthful|tell(?:s|ing)? the truth)"
FW = r"(?:liars?|lying|knaves?|dishonest|lie|lies)"
# (cue, signature "args:out", function(flow, *args)); several entries may share a cue
OPS = [
	(r"(?:letter|character|char) ?count|(?:the )?(?:number of |how many |count (?:of )?(?:the )?)?(?:letters|characters|chars)|how long|length", "w:n", lambda f, w: F.letters(wd(w))),
	(r"(?:the )?(?:number of |how many )?vowels", "w:n", lambda f, w: sum(c in "aeiou" for c in wd(w).lower())),
	(r"(?:in |all |big |block )*(?:caps|capitals|capital letters|upper ?case|capitali[sz]ed|block letters|big letters)", "w:w", lambda f, w: wd(w).upper()),
	(r"backwards?|reversed?|in reverse(?: order)?|mirrored|flipped|flip", "w:w", lambda f, w: wd(w)[::-1].lower()),
	(r"in words|as (?:a )?words?|(?:written|spelled|spelt) out|spell(?: it)? out|write(?: it)? out|in english|words?", "n:w", lambda f, n: words(num(n)) if num(n) == int(num(n)) else None),
	(r"(?:the )?digit ?sum|(?:the )?sum of (?:the |its |all )?digits|digits(?: \w+)? add up|add (?:up )?(?:the |its )?digits|digits", "n:n", lambda f, n: sum(int(c) for c in F.show(num(n)) if c.isdigit())),
	(r"squared|square(?: of)?", "n:n", lambda f, n: num(n) ** 2), (r"cubed|cube(?: of)?", "n:n", lambda f, n: num(n) ** 3),
	(r"doubled?|twice", "n:n", lambda f, n: num(n) * 2), (r"tripled?", "n:n", lambda f, n: num(n) * 3), (r"halved?|half(?: of)?", "n:n", lambda f, n: num(n) / 2),
	(r"(?:a )?prime(?: numbers?)?", "n:y", lambda f, n: prime(n)),
	(r"even or odd|odd or even|odd/even|even/odd|even|odd", "n:y", lambda f, n: Y(f"{F.show(num(n))} is {('even', 'odd')[int(num(n)) % 2]}") if num(n) == int(num(n)) else None),
	(r"divisible by|div by|(?:a )?multiple of|divides? (?:evenly )?by|divide evenly by", "nn:y", lambda f, a, b: yes(num(a), num(a) % num(b) == 0, f"{F.show(num(a))} is {'' if num(a) % num(b) == 0 else 'not '}divisible by {F.show(num(b))}")),
	(r"(?:greater|more|bigger|larger|higher) than", "nn:y", lambda f, a, b: yes(num(a), num(a) > num(b), F.show(num(a)))),
	(r"(?:smaller|less|lower|fewer) than", "nn:y", lambda f, a, b: yes(num(a), num(a) < num(b), F.show(num(a)))),
	(r"first letter|initial", "w:w", lambda f, w: wd(w)[0]), (r"last letter", "w:w", lambda f, w: wd(w)[-1]),
	(r"syn(?:onyms?)?(?: (?:of|for))?|means? the same(?: thing)?(?: as)?|(?:has |have |shares |carries |with )?(?:the )?same meaning(?: as)?|shares the meaning of|synonymous (?:with|to)|(?:closest|nearest|similar) (?:in meaning )?to|another word for|means?|meaning", "wo:w",
	 lambda f, w, o: f.pick_synonym(wd(w), [x for x in o if x.lower() != w.lower()])),
	(r"(?:the )?(?:opposite|antonym)(?: of)?", "w:w", lambda f, w: relword("op", wd(w))),
	(r"output(?:s)?(?: for| of| from)?|out for|comes? out(?: of| for| from)?|becomes?|turns? into|goes to|do (?:that|it|the same(?: thing)?) (?:to|on|with)|feed(?: it)?|through it|machine makes|gives? back|(?:the )?rule|(?:you|we)(?:'d| would)? get(?: from)?|get from|you end up with|produced|comes? out", "l:l",
	 lambda f, l: f.apply_rule(lst(l))),
	(r"(?:the )?(?:sum|total)(?: of)?|add(?:ed)? (?:up|together)|add up|added", "l:n", lambda f, l: sum(lst(l))),
	(r"how many(?: numbers| values| items| elements| entries)?|(?:the )?(?:number|count) of (?:numbers|values|items|elements|entries)|length", "l:n", lambda f, l: len(lst(l))),
	(r"(?:the )?(?:largest|biggest|max(?:imum)?|highest|greatest|winning|top|best)(?: one| number| value| score)?", "l:n", lambda f, l: max(lst(l))),
	(r"(?:the )?(?:smallest|min(?:imum)?|lowest|least)(?: one| number| value)?", "l:n", lambda f, l: min(lst(l))),
	(r"(?:the )?first(?: number| entry| one| element| value| item)?", "l:n", lambda f, l: lst(l)[0]),
	(r"(?:the )?(?:last|final)(?: number| entry| one| element| value| item)?", "l:n", lambda f, l: lst(l)[-1]),
	(r"(?:the )?(?:weekday|day of (?:the )?week|day name|dow)|what day|which day", "d:w", lambda f, d: d.strftime("%A") if isinstance(d, date) else None),
	(r"(?:how many |number of |count (?:the )?)?days?(?: (?:are )?(?:there )?(?:between|from|until|till|since|apart|in between|inbetween))?", "dd:n", lambda f, a, b: days(a, b)),
	(r"where(?:abouts)?|which room|what room|(?:the )?room|location|located", "w:w", lambda f, w: f.where(f.np_or_text(wd(w)))),
	(r"who(?:'s| has| is)? (?:got|has|holding|carrying)|who has|holder|whose hands|who ended up with", "w:w", holder),
	(r"(?:how many |number of )?(?:things|items|objects)(?: is| does)?", "w:n", carry),
	(r"(?:how many |number of |the )?(?:of them |people |ones )?" + TW + r"(?: people| ones| individuals| ppl| are there)?", ":n", lambda f: puz(f, "how many t")),
	(r"(?:how many |number of |the )?(?:of them |people |ones )?" + FW + r"(?: people| ones| individuals| ppl| are there)?", ":n", lambda f: puz(f, "how many f")),
	(r"(?:the )?(?:one |only one )?" + TW + r"(?: one| person| individual)?", ":w", lambda f: puz(f, "the t one")),
	(r"(?:the )?(?:one |only one )?" + FW + r"(?: one| person| individual)?", ":w", lambda f: puz(f, "the f one")),
	(r"(?:an? |the )?" + TW, "w:y", lambda f, w: Y(puz(f, "is %s t", wd(w).lower()))),
	(r"(?:an? |the )?" + FW, "w:y", lambda f, w: Y(puz(f, "is %s f", wd(w).lower()))),
	(r"plus|\+|added to|add|more than|sum of", "nn:n", lambda f, a, b: num(a) + num(b)),
	(r"minus|less|subtract(?:ed)?|take away|taken away|take off|take|−|-", "nn:n", lambda f, a, b: num(a) - num(b)),
	(r"times|multiplied by|multiply|x|×|\*|product of", "nn:n", lambda f, a, b: num(a) * num(b)),
	(r"divided by|divide|over|/|÷", "nn:n", lambda f, a, b: num(a) / num(b)),
]
OPS = [(re.compile(r"(?<![\w'])(?:" + c + r")(?![\w'])", re.I), s, fn) for c, s, fn in OPS]
CONN = {"by", "to", "from", "and", "with", "into", "than", "of", "in", "for", "on"}
NOISE = set("a an the so um uh er like okay ok then if you we i is are was were be been to by from of in on at for with what how which who whose where when do does did can could would will please me us tell give find "
			"count compute calculate work out figure get let know want need just it's its it that this also now next finally well oh lol tbh rn pls plus and or but there here about "
			"say write show state provide confirm advise establish determine kindly much many number answer result value question".split())
REFS = r"(?:it|that|this|them|those|its|their|his|her|whatever (?:that|it) (?:gives|makes|is)|what (?:you|we) get|(?:the|that|this) (?:result|answer|number|word|day|room|place|name|total|sum|figure|value|count|list)|the resulting \w+)"
QTYPE = [(r"how (?:many|much|long)|count|number of", "n"), (r"who|whose|where|which (?:room|word|one|person)", "w"), (r"is|are|does|do|whether|if", "y")]
MARK = r"(?:what|whats|how|which|who|whose|where|when|is|are|does|do|did|can|could|would|will|whether|please|kindly|tell|give|find|pick|choose|name|state|provide|confirm|let me|i want|i need|so:)\b"


def kind(v):
	if isinstance(v, Y):
		return "y"
	if isinstance(v, bool) or v is None:
		return None
	if F.is_num(v):
		return "n"
	if isinstance(v, list):
		return "l" if all(F.is_num(x) for x in v) else "o" if all(isinstance(x, str) for x in v) and len(v) > 1 else None
	return "d" if isinstance(v, date) else "m" if isinstance(v, tuple) else "w" if isinstance(v, str) else None


def marked(cl):
	s = re.sub(asks.FRAME, "", cl.strip(), flags=re.I)
	s = re.sub(r"^(?:(?:so|and|then|okay|ok|um|uh|like|also|now|next|finally|lol|right|well|oh|cool)\b[\s,]*)+", "", s, flags=re.I)
	return "?" in cl or bool(re.match(MARK, s, re.I) or re.search(r"\b(?:what|which|who|whose|where|how many|how much)\b", s, re.I) or any(p.match(s) for p, _, _ in OPS) or re.search(r"\b(?:want(?:s)? to know|need to know|tell me|let me know|i'?d like|could you|can you|would you|please|kindly)\b|^so:", cl, re.I))


# ------------------------------------------------------------------ tokens
def clean_clause(s):
	s = re.sub(r"\s*\((?:no|not counting|ignore|ignoring|without)[^)]*\)|,?\s*\b(?:y/n|yes or no|or not|or nah|lol|tbh|rn|pls|plz)\b", "", s, flags=re.I)
	s = re.sub(r"#\s*", "number of ", s)
	s = re.sub(r"(?<=[a-z])\s+x\s+(?=\w)", " times ", s)
	s = re.sub(r"\s*&\s*", " and ", s)
	s = re.sub(r"(?<=\w)\s*=\s*(?=\w)", " is ", s)
	s = re.sub(r"\b(?:div|divisible) by\b", "divisible by", s, flags=re.I)
	s = re.sub(r"\bdow\b", "day of the week", s, flags=re.I)
	s = re.sub(r"\b(?:fav|fave)\b", "favorite", s, flags=re.I)
	s = re.sub(r"(?<!my )\b(?:bday|birthday)\b", "my birthday", s, flags=re.I)
	s = re.sub(r"\bppl\b", "people", s, flags=re.I)
	return s.replace("’", "'")


def tokens(f, s, text):
	"""(start, end, kind, payload): kind 'op' (list of entries), 'v' (value, strong), 'w' (weak word), 'r' (reference), 'c' (connector)."""
	low = s.lower()
	spans = []
	for m in re.finditer(r"\[[-\d,\s]*\]", s):
		spans.append((m.start(), m.end(), "v", [as_num(x) for x in re.findall(r"-?\d+", m.group(0))], "comp" if any(a <= m.start() and m.end() <= b for a, b in f.spot_lits) else "lit"))
	for m in re.finditer(r"(?:(?<=\s)|^)(?:\(?[a-e]\)\s*)?['\"]?[a-z-]+['\"]?(?:(?:\s*[,/]\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+)(?:\(?[a-e]\)\s*)?['\"]?[a-z-]+['\"]?){2,6}"
						 r"|(?<=is it )[a-z-]+(?: [a-z-]+)* or [a-z-]+", low):
		o = [x.strip("'\"") for x in re.split(r"\s*[,/]\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+|\s+|\(?[a-e]\)", m.group(0)) if x.strip("'\"")]
		if len(o) >= 2 and not any(x in NOISE or any(p.fullmatch(x) for p, _, _ in OPS) for x in o):
			spans.append((m.start(), m.end(), "v", o, "lit"))
	for m in re.finditer(r"(?<![\w'])" + REFS + r"(?![\w'])", low):
		spans.append((m.start(), m.end(), "r", m.group(0).split()[-1], ""))
	ops = []
	for p, sig, fn in OPS:
		for m in p.finditer(low):
			ops.append((m.start(), m.end(), (sig, fn)))
	ops.sort(key=lambda x: (x[0], x[0] - x[1]))
	taken = lambda a, b: any(a < y and x < b for x, y, *_ in spans)
	for a, b, e in sorted(ops, key=lambda x: x[0] - x[1]):
		same = [x for x in spans if x[0] == a and x[1] == b and x[2] == "op"]
		if same:
			same[0][3].append(e)
		elif not taken(a, b):
			spans.append((a, b, "op", [e], ""))
	# values: the longest piece flow.np can evaluate, in the gaps
	f.logicref("x", "x")
	people = {w.lower() for w in f.people()} | {w.lower() for w in f._puzzle or {}}
	things = {w.lower() for l in f.c.story for w in re.findall(r"\bthe ([a-z]+)", l)}
	wl = [(m.start(), m.end()) for m in re.finditer(r"[\w'-]+|'[^']+'|\"[^\"]+\"", s)]
	i = 0
	while i < len(wl):
		a = wl[i][0]
		if taken(a, wl[i][1]):
			i += 1
			continue
		got = None
		for j in range(min(len(wl), i + 7), i, -1):
			b = wl[j - 1][1]
			if taken(a, b) or low[a:b].split()[0] in NOISE - {"the", "my"} or re.search(r"(?<![\w'])(?:it|its|that|this|them|those|their)(?![\w'])", low[a:b]):
				continue
			try:
				v = f.np(s[a:b])
			except F.ERRS:
				continue
			if kind(v):
				got = (a, b, "v", v, "lit" if re.fullmatch(r"[-\d.,\s]+|['\"].*['\"]", s[a:b]) and not any(x <= a and b <= y for x, y in f.spot_lits) else "np")
				break
		w = low[a:wl[i][1]].strip("'\"").removesuffix("'s")
		if got:
			spans.append(got)
			i = next((k for k in range(i, len(wl)) if wl[k][0] >= got[1]), len(wl))
			continue
		if w in CONN:
			spans.append((a, wl[i][1], "c", w, ""))
		elif w in people or w in things:
			spans.append((a, wl[i][1], "v", w.capitalize() if w in people else w, "ent"))
		elif w not in NOISE and re.fullmatch(r"[a-z][a-z-]+", w):
			spans.append((a, wl[i][1], "w", s[a:wl[i][1]].strip("'\"").removesuffix("'s"), ""))
		i += 1
	return sorted(spans, key=lambda x: x[0])


# ------------------------------------------------------------------ typed search
def apply(f, e, args):
	try:
		v = e[1](f, *args)
	except F.ERRS:
		return None
	return None if v is None else clean(v) if isinstance(v, float) else v


def parse_tokens(f, toks, hist, ctx):
	"""Chart over the tokens: C[i][j] maps (kind, value) to the cheapest cost of a plan covering i..j."""
	n = len(toks)
	C = [[{} for _ in range(n + 1)] for _ in range(n + 1)]

	def add(i, j, v, c):
		k = kind(v)
		if k is None:
			return
		key = (k, repr(v))
		if key not in C[i][j] or C[i][j][key][0] > c:
			C[i][j][key] = (c, v)

	def implicit(t):
		out = [(COST["imp"] + COST["ref"] * r, v) for r, v in enumerate(x for x in reversed(hist) if kind(x) == t)][:2]
		return out + [(COST["ctx"] + COST["ref"] * r, v) for r, v in enumerate(x for x in ctx if kind(x) == t)][:2]

	def unv(v):
		return v.v if isinstance(v, Y) and hasattr(v, "v") else v

	EMPTY = {}
	for i, (a, b, k, p, *_) in enumerate(toks):
		if k in "vw":
			add(i, i + 1, p, 0 if k == "v" else COST["weak"])
		elif k == "r":
			want = {"number": "n", "total": "n", "sum": "n", "figure": "n", "count": "n", "word": "w", "day": "w", "room": "w", "place": "w", "name": "w", "list": "l"}.get(p)
			for r, v in enumerate(x for x in reversed(hist) if want is None or kind(x) == want or want == "n" and kind(x) == "y"):
				add(i, i + 1, unv(v), COST["ref"] * r)
				if r > 1:
					break
		elif k == "op":
			for e in p:
				sig = e[0].split(":")[0]
				if not sig:
					v = apply(f, e, [])
					if v is not None:
						add(i, i + 1, v, 0)
				elif len(sig) == 1:
					for c, x in implicit(sig):
						v = apply(f, e, [unv(x)])
						if v is not None:
							add(i, i + 1, v, c)
				elif len(sig) == 2:
					for c, x in implicit(sig[0]):
						for c2, y in implicit(sig[1]):
							if x is not y and c + c2 < 3.2:
								v = apply(f, e, [unv(x), unv(y)])
								if v is not None:
									add(i, i + 1, v, c + c2 + .5)
		EMPTY[i] = {"w": 0, "c": 0}.get(k)
	for L in range(1, n + 1):
		for i in range(0, n - L + 1):
			j = i + L
			if L > 1:
				for k in range(i + 1, j):
					for key, (c, v) in list(C[i][k].items()):
						if all(EMPTY.get(m) is not None for m in range(k, j)):
							add(i, j, v, c + sum(EMPTY[m] for m in range(k, j)))
					if all(EMPTY.get(m) is not None for m in range(i, k)):
						for key, (c, v) in list(C[k][j].items()):
							add(i, j, v, c + sum(EMPTY[m] for m in range(i, k)))
					# juxtaposition: a month and day with a year
					for (k1, _), (c1, v1) in list(C[i][k].items()):
						for (k2, _), (c2, v2) in list(C[k][j].items()):
							if k1 == "m" and k2 == "n" and 1900 < v2 < 2200:
								try:
									add(i, j, date(v2, *v1), c1 + c2 + .1)
								except ValueError:
									pass
			# operations at the edges (unary prefix/postfix, binary prefix) and inside (binary infix)
			for o in {i, j - 1} if L > 1 else ():
				if toks[o][2] != "op":
					continue
				rest = (i + 1, j) if o == i else (i, j - 1)
				for e in toks[o][3]:
					sig = e[0].split(":")[0]
					if len(sig) == 1:
						for (k1, _), (c, v) in list(C[rest[0]][rest[1]].items()):
							if k1 == sig or sig == "w" and k1 == "y":
								r = apply(f, e, [unv(v)])
								if r is not None:
									add(i, j, r, c + (COST["side"] if o == i and sig != "w" else 0))
					elif len(sig) == 2:
						for m in range(rest[0] + 1, rest[1]):
							for (k1, _), (c1, v1) in list(C[rest[0]][m].items()):
								for (k2, _), (c2, v2) in list(C[m][rest[1]].items()):
									for x, y, extra in ((v1, v2, 0), (v2, v1, 0)) if sig[0] != sig[1] else ((v1, v2, 0),):
										if kind(unv(x)) == sig[0] and kind(unv(y)) == sig[1] or sig == "wo" and kind(x) == "y" and kind(y) == "o":
											fr = any(toks[q][2] == "c" and toks[q][3] == "from" for q in range(rest[0], rest[1]))
											r = apply(f, e, [unv(y), unv(x)] if fr and o == i and extra == 0 and sig == "nn" else [unv(x), unv(y)])
											if r is not None:
												add(i, j, r, c1 + c2 + extra + (COST["side"] if o == j - 1 else 0))
						for (k1, _), (c, v) in list(C[rest[0]][rest[1]].items()):
							for c2, x in implicit(sig[0]) if o == i else ():
								if k1 == sig[1] or sig[1] == "n" and k1 == "y":
									r = apply(f, e, [unv(x), unv(v)])
									if r is not None:
										add(i, j, r, c + c2)
							if sig == "wo" and k1 == "o":
								for c2, x in implicit("w"):
									r = apply(f, e, [unv(x), v])
									if r is not None:
										add(i, j, r, c + c2)
			for k in range(i + 1, j - 1):
				if toks[k][2] != "op":
					continue
				for e in toks[k][3]:
					sig = e[0].split(":")[0]
					if len(sig) != 2:
						continue
					for (k1, _), (c1, v1) in list(C[i][k].items()):
						for (k2, _), (c2, v2) in list(C[k + 1][j].items()):
							for x, y, extra in ((v1, v2, 0), (v2, v1, 0)) if sig[0] != sig[1] else ((v1, v2, 0),):
								if kind(unv(x)) == sig[0] and kind(unv(y)) == sig[1]:
									r = apply(f, e, [unv(x), unv(y)])
									if r is not None:
										add(i, j, r, c1 + c2 + extra)
			if len(C[i][j]) > 8:
				C[i][j] = dict(sorted(C[i][j].items(), key=lambda x: x[1][0])[:8])
	return C


def pieces(f, toks, hist, ctx, qt):
	"""Split the tokens into consecutive complete plans (each extra piece costs more); return
    [(cost, [values])], cheapest first."""
	memo = {}

	def go(i, h, n):
		if i == len(toks):
			return [(0, [])]
		key = (i, repr(h[len(hist):]))
		if key not in memo:
			memo[key] = go1(i, h, n)
		return memo[key]

	def go1(i, h, n):
		C = parse_tokens(f, toks[i:], h, ctx)
		out = []
		for j in range(len(toks) - i, 0, -1):
			seg = toks[i:i + j]
			if all(t[2] in "wc" for t in seg):          # nothing asked here: chatter between requests
				out += go(i + j, h, n) if j == len(toks) - i or toks[i + j][2] not in "wc" else []
				continue
			bare = not any(t[2] in ("op", "r") or t[2] == "v" and t[4] in ("np", "comp") for t in seg)
			for (k, _), (c, v) in sorted(C[0][j].items(), key=lambda x: x[1][0])[:3]:
				c += COST["piece"] * (n > 0 and not (j == 1 and seg[0][2] == "r")) + COST["lit"] * bare + COST["qtype"] * (n == 0 and qt is not None and k != qt)
				if c < 5:
					out += [(c + c2, [v] + rest) for c2, rest in go(i + j, h + [v], n + 1)]
		seen, uniq = set(), []
		for c, v in sorted(out, key=lambda x: x[0]):
			if repr(v) not in seen:
				seen.add(repr(v))
				uniq.append((c, v))
		return uniq[:6]
	return go(0, list(hist), 0)


def parse(f, cl, text, ctx=()):
	"""Values for a clause the grammar could not parse, as [(value, is_out, verdict)]; raises Fail."""
	s = clean_clause(cl)
	lits = []
	for _ in range(6):            # skill phrases to literals; remember where the computed values sit
		try:
			t = f.reduce1(s)
		except F.ERRS:
			break
		if t == s:
			break
		p = next((k for k in range(min(len(s), len(t))) if s[k] != t[k]), min(len(s), len(t)))
		q = next((k for k in range(min(len(s), len(t)) - p) if s[-1 - k] != t[-1 - k]), min(len(s), len(t)) - p)
		d = len(t) - len(s)
		lits = [(a + d * (a >= len(s) - q), b + d * (b >= len(s) - q)) for a, b in lits if b <= p or a >= len(s) - q] + [(p, len(t) - q)]
		s = t
	f.spot_lits = lits
	s = s.strip().rstrip("?.!")
	low = re.sub(asks.FRAME, "", s.lower())
	qt = next((t for p, t in QTYPE if re.match(r"\W*(?:so |and |okay |um |like )*(?:" + p + r")\b", low)), None)
	toks = tokens(f, s, text)
	wop = [k for k, t in enumerate(toks) if t[2] == "op" and any("w" in e[0].split(":")[0] for e in t[3])]
	toks = [t for k, t in enumerate(toks) if t[2] not in "wc" or t[2] == "c" and t[3] == "from" or t[2] == "w" and any(abs(k - q) == 1 for q in wop)]
	if len(toks) > 16:
		raise F.Fail("too long")
	if not any(t[2] in ("op", "v", "r") for t in toks):
		raise F.Fail("nothing asked")
	plans = pieces(f, toks, f.hist, list(ctx), qt)
	plans = [p for p in plans if p[1] and p[0] < COST["max"]]
	if not plans:
		raise F.Fail("no plan")
	c0, v0 = plans[0]
	for c, v in plans[1:]:
		if c < c0 + COST["margin"] and {repr(x) for x in v} != {repr(x) for x in v0}:
			raise F.Fail("plans disagree")
	out = []
	for v in v0:
		v = date(2000, *v).strftime("%B %-d") if kind(v) == "m" else v
		if isinstance(v, Y):
			out.append((getattr(v, "v", None), False, str(v)))
		else:
			out.append((v, True, None))
	return out


def context_values(text, keep):
	"""Lists, dates and option lists spotted in the conversation outside the request, nearest last."""
	out = []
	pairs = [m.span() for m in asks.PAIR.finditer(text)]
	for m in re.finditer(r"\[[-\d,\s]+\]", text):
		if not any(a <= m.start() < b for a, b in pairs):
			out.append([as_num(x) for x in re.findall(r"-?\d+", m.group(0))])
	for m in re.finditer(r"\b\d{4}-\d\d-\d\d\b|\b(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + MON + r",?\s*\d{4}|" + MON + r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{4})", text, re.I):
		d = parse_date(m.group(0)) if "-" not in m.group(0) else date(*map(int, m.group(0).split("-")))
		if isinstance(d, date):
			out.append(d)
	for m in re.finditer(r"(?:are|is|were|:|list|options?|choices?|between|from)\s+((?:'?[a-z-]+'?,\s*){1,5}'?[a-z-]+'?,?\s+(?:and|or)\s+'?[a-z-]+'?)", text):
		out.append([x.strip("'") for x in re.split(r",\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+", m.group(1))])
	return out[::-1]
