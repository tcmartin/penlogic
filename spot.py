"""Value spotting and typed search (SYSTEM-MAP section 7): find operation cues and typed values anywhere in a
clause, drop other words, and search for compositions that use them all; refuse when near plans disagree."""
import json, pathlib, re
from itertools import product
from datetime import date
import asks, flow as F
from pipeline import words, as_num, clean, parse_date, relword, MON, NUMW, TENS

U, T = NUMW, TENS[2:]
O = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split()
NW = r"\b(?:" + "|".join(U[1:] + T + ["hundred", "thousand"]) + r")\b"
re._MAXCACHE = max(re._MAXCACHE, 4096)
COST = {"imp": 1.0, "ctx": 2.0, "piece": 0.8, "lit": 3.0, "weak": 0.3, "qtype": 1.0, "max": 2.5, "drop": 0.3, "scope": 0.6, "skipref": 0.7, "ref": 0.6, "side": 0.2, "margin": 0.5}
P = pathlib.Path(__file__).parent / "learned_spot.json"
COST.update(json.loads(P.read_text()) if P.exists() else {})


# --- message normalisation
def chunks(ws):
	"""'three eight one' -> [3, 8, 1]; 'twenty twenty eight' -> [2028]."""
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
	"""Spoken numbers, dates and lists to digits; self-repairs ('42 um no 43'); terse story lines."""
	s = re.sub(r"\s+comma\s+", ", ", s)
	for v, p in (("went to", r"goes|heads|walks|moves|runs|travels|over"), ("took", r"takes|grabs|snags|picks up|gets"), ("dropped", r"drops|puts down|sets down|discards"), ("gave", r"gives|hands|passes")):
		s = re.sub(r"(?m)((?:^|[.;:] )[A-Za-z][a-z]+) (?:" + p + r")(?: to| into)? (?!the |to )", rf"\1 {v} the ", s)  # terse story lines
	s = re.sub(r"(?m)((?:^|[.;:] )[A-Za-z][a-z]+) (?:to|into) (?!the )(?=\w+[.;])", r"\1 went to the ", s)
	s = re.sub(r"\b([A-Za-z][a-z]+):\s*['\"‘“]([^'\"’”]+)['\"’”]", lambda m: m.group(0) if m.group(1).lower() in asks.STOPN else f"{m.group(1)} says {m.group(2)}", s)
	s = re.sub(r"\s+&\s+", " and ", re.sub(r"\$\s?(?=\d)", "", s))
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
	s = re.sub(NW + r"(?:[\s-]+(?:(?<=hundred )and\s+|(?<=thousand )and\s+)?" + NW + r")+", run, s, flags=re.I)
	L = lambda m: m.group(0) if m.group(0)[0] == "[" else "[" + ", ".join(w if w.isdigit() else str(chunks([w.lower()])[0]) for w in re.split(r",\s*", m.group(0))) + "]"
	s = re.sub(r"\[[^\]]*\]|(?<![\d,])\b(?:\d+|" + NW + r")(?:,\s*(?:\d+|" + NW + r")){2,}\b(?![\d])", L, s, flags=re.I)
	V = r"\s+(?:goes to|turns into|becomes|gives)\b"

	def digits(m):
		pre, post, k = m.string[:m.start()], m.string[m.end():], len(m.group(0).split())
		if re.search(r"[\[,]\s*$", pre) or re.match(r"\s*[\],]", post) or not (k > 2 or re.match(V, post) or re.search(V[3:] + r"\s+$", pre)):
			return m.group(0)
		return "[" + ", ".join(m.group(0).split()) + "]"
	s = re.sub(r"\b\d+(?: \d+)+\b", digits, s)
	s = re.sub(r"\b(?:\d+|the (?:(?:um|uh|er) )?\w+)( years old)?,? (?:(?:um|uh|er|oh)\s+)*(?:actually,? |wait,? )*(?:no|sorry|i mean)[,\s]+(?:(?:it'?s|i'?m|the) )?(\d+|the \w+)(?: sorry)?\b", lambda m: m.group(2) + (m.group(1) or ""), s, flags=re.I)
	s = re.sub(r"(?:(?<=goes to )|(?<=turns into )|(?<=becomes ))(?:\d+|" + NW + r")(?:,\s*(?:\d+|" + NW + r"))+\b|\b(?:\d+|" + NW + r")(?:,\s*(?:\d+|" + NW + r"))+(?= (?:goes to|turns into|becomes)\b)", L, s, flags=re.I)
	return s


# --- operations
class Y(str):
	"""A verdict; .v is the value it is about."""


def yes(v, ok, text):
	y = Y(f"{text}, so {'yes' if ok else 'no'}")
	y.v = v
	return y


def num(v):
	n = as_num(v) if F.is_num(v) or isinstance(v, list) and len(v) == 1 else None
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


def puz(f, q):
	v = f.logicref(q, q)
	if v is None:
		raise F.Fail("puzzle")
	return v


def parity(n, q=None):
	if n != int(n):
		return None
	p = ("even", "odd")[int(n) % 2]
	y = Y(f"{F.show(n)} is {p}" + (f", so {'yes' if p == q else 'no'}" if q else ""))
	y.v = n
	return y


def same(f, a, b):
	if a.lower() == b.lower():
		return None
	try:
		return Y("yes" if f.pick_synonym(a, [b, "zzzz"]) == b else "no")
	except F.Fail:
		return Y("no")


CNT = r"(?:how many|(?:the )?number of|count of|count)(?: the)?(?: of them| people| persons| ones| individuals)?(?: who| that)?(?: always)? "
SYN = r"(?:(?:is|are) )?(?:a |the )?syn(?:onyms?)?(?: (?:of|for))?|means? the same(?: thing)?(?: as)?|(?:has |have |shares |carries |with )?(?:the )?same meaning(?: as)?|shares the meaning of|(?:is )?synonymous (?:with|to)|(?:is )?(?:closest|nearest|similar) (?:in meaning )?to|another word for|means?|meaning"
CAPS = r"(?:in |all |big |block )*(?:caps|capitals|capital letters|upper ?case|capitali[sz]ed|block letters|big letters)"
REV = r"backwards?|reversed?|in reverse(?: order)?|mirrored|flipped|flip"
WDAY = r"(?:the )?(?:weekday|day of (?:the )?week|day name|dow)|what day|which day|(?:the )?(?:name of the )?day(?= (?:[a-z]+ )?\d)"
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
TW = r"(?:honest|truth ?-?tellers?|knights?|truthful|tell(?:s|ing)? the truth)"
FW = r"(?:liars?|lying|knaves?|dishonest|lie|lies)"
# (cue, "args:out", function)
DIFF = r"(?:the )?(?:number of|how many) cells(?: that)? (?:change|changed|differ|are different)(?: between| from)?"
CELL = lambda g: [x for r in g for x in r]
dif = lambda a, b: sum(x != y for x, y in zip(CELL(a), CELL(b))) if len(a) == len(b) and a != b else None
OF = r"(?: of| in)?"
NC, IN = r"(?:the )?(?:number of|how many) ", r"(?: (?:are |does )?(?:there )?(?:in|of|have))?"
OPS = [
	(r"(?:the )?(?:(top|first|upper)|bottom|last|lowest) row" + OF, "g:l", lambda f, a, g: g[-(not a)]),
	(r"(?:the )?(?:(first|left(?:most)?)|last|right(?:most)?) column" + OF, "g:l", lambda f, a, g: [r[-(not a)] for r in g]),
	(r"(?:the )?(top|bottom|upper|lower)[ -](left|right)(?: corner)?(?: cell| number| value)?" + OF, "g:n", lambda f, a, b, g: g[-(a in "bottomlower")][-(b[0] == "r")]),
	(NC + r"(rows|columns)" + IN, "g:n", lambda f, a, g: len(g if a[0] == "r" else g[0])),
	(NC + r"cells(?: that are| equal to| with| containing| are| equal| contain| have)?(?: colou?r| the value)? (\d+)" + OF + r"|how many (empty|blank) cells", "g:n", lambda f, a, b, g: CELL(g).count(int(a or 0))),
	(NC + r"cells" + IN, "g:n", lambda f, g: len(CELL(g))),
	(r"(?:the )?(?:sum|total) of (?:all )?(?:the )?(?:cells|values)" + OF, "g:n", lambda f, g: sum(CELL(g))),
	(r"(?:flipped|mirrored|reflected) (?:horizontally|left to right|left-right)|(?:the )?mirror image of", "g:g", lambda f, g: [r[::-1] for r in g]),
	(r"(?:flipped|turned|reflected) (?:vertically|upside down|top to bottom)|upside down", "g:g", lambda f, g: g[::-1]),
	(DIFF, "gg:n", lambda f, a, b: dif(a, b)), (DIFF, "g:n", lambda f, a: next(filter(None.__ne__, (dif(a, b) for b in f.ctx if kind(b) == "g")), None)),
	(r"(?:letter|character|char) ?count|(?:the )?(?:number of |how many |count (?:of )?(?:the )?)?(?:letters|characters|chars)|how long|length", "w:n", lambda f, w: F.letters(wd(w))),
	(r"(?:how many times (?:does |do )?|(?:the )?number of (?:times )?|count (?:of )?(?:the )?)?(?:(?:the )?letter ['\"]?([a-z])['\"]?|['\"]([a-z])['\"]|([a-z])'s)(?:s)?(?: appears?| occurs?| shows? up)?", "w:n", lambda f, a, b, c, w: wd(w).lower().count(a or b or c)),
	(r"(?:number of |how many )?vowels|vowel ?count", "w:n", lambda f, w: sum(c in "aeiou" for c in wd(w).lower())),
	(CAPS, "w:w", lambda f, w: wd(w).upper()), (CAPS, "n:w", lambda f, n: F.show(num(n))),
	(REV, "w:w", lambda f, w: wd(w)[::-1].lower()), (REV, "n:w", lambda f, n: F.show(num(n))[::-1]), (REV, "l:l", lambda f, l: lst(l)[::-1]),
	(r"(?:in|into) words|as (?:a )?words?|(?:written|spelled|spelt) out|spell(?: it)? out|write(?: it)? out|in english|(?:the )?(?:english )?(?:word|name) for", "n:w", lambda f, n: words(num(n))),
	(r"digit ?sum|sum of (?:the |its |all )?digits|digits(?: \w+)? add up|add (?:up )?(?:the |its )?digits|digits", "n:n", lambda f, n: sum(int(c) for c in F.show(num(n)) if c.isdigit())),
	(r"squared|square(?! root)(?: of)?", "n:n", lambda f, n: num(n) ** 2), (r"cubed|cube(?: of)?", "n:n", lambda f, n: num(n) ** 3),
	(r"doubled?|twice", "n:n", lambda f, n: num(n) * 2), (r"tripled?", "n:n", lambda f, n: num(n) * 3), (r"halved?|half(?: of)?", "n:n", lambda f, n: num(n) / 2),
	(r"(?:a )?prime(?: numbers?)?", "n:y", lambda f, n: prime(n)),
	(r"even or odd|odd or even|odd/even|even/odd|(even|odd)", "n:y", lambda f, q, n: parity(num(n), q)),
	(r"divisible by|div by|(?:a )?multiple of|divides? evenly (?:by|into)|divide evenly by", "nn:y", lambda f, a, b: yes(num(a), num(a) % num(b) == 0, f"{F.show(num(a))} is {'a' if num(a) % num(b) == 0 else 'not a'} multiple of {F.show(num(b))}")),
	(r"(?:greater|more|bigger|larger|higher) than|over|above", "nn:y", lambda f, a, b: yes(num(a), num(a) > num(b), F.show(num(a)))),
	(r"(?:smaller|less|lower|fewer) than|under|below", "nn:y", lambda f, a, b: yes(num(a), num(a) < num(b), F.show(num(a)))),
	(r"(" + "|".join(O[:5]) + r"|last|final) letter|(initial)|(?:begins?|starts) with|(ends?) with", "w:w", lambda f, k, i, e, w: wd(w)[-1 if e or k in ("last", "final") else O.index(k) if k else 0]),
	(r"(?:the )?square root(?: of)?", "n:n", lambda f, n: num(n) ** .5),
	(SYN, "wo:w",
	 lambda f, w, o: f.pick_synonym(wd(w), [x for x in o if x.lower() != w.lower()])),
	(SYN, "ww:y", lambda f, a, b: same(f, wd(a), wd(b)) if f.qt == "y" else None),
	(r"(?:an?|another|some|one) (?:synonym|other word|word)s? (?:for|of|meaning)|synonyms? for|another word for", "w:w", lambda f, w: None if "o" in map(kind, f.ctx) else f.c.synonym(f"synonym for {wd(w)}")),
	(r"(?:opposite|antonym)(?: of)?", "w:w", lambda f, w: relword("op", wd(w))),
	(r"(?:the )?(plural|past tense)(?: form)?(?: of| for)?", "w:w", lambda f, k, w: relword(k[:2], wd(w))),
	(r"what (?:do|would|will|did) (?:you|we|i) get (?:for|from|with)|what about|output(?:s)?(?: for| of| from)?|(?:the )?results? (?:for|from)|out for|comes? out(?: of| for| from)?|becomes?|turns? into|goes to|do (?:that|it|the same(?: thing)?) (?:to|on|with)|feed(?: it)?|through it|machine makes|gives? back|(?:the )?rule|apply|applied to|(?:you|we)(?:'d| would) get|(?:you|we) get (?:from|for|out of)|get from|you end up with|produced|comes? out", "l:l",
	 lambda f, l: f.apply_rule(lst(l))),
	(r"(?:the )?(?:sum|total)(?: of)?|add(?:ed)? (?:up|together)|add up|added", "l:n", lambda f, l: sum(lst(l))),
	(r"how many (?:numbers|values|items|elements|entries)|(?:the )?(?:number|count) of (?:numbers|values|items|elements|entries)|length", "l:n", lambda f, l: len(lst(l))),
	(r"(?:largest|biggest|max(?:imum)?|highest|greatest|winning|top|best)(?: one| number| value| score)?", "l:n", lambda f, l: max(lst(l))),
	(r"(?:smallest|min(?:imum)?|lowest|least)(?: one| number| value)?", "l:n", lambda f, l: min(lst(l))),
	(r"first(?: number| entry| one| element| value| item)?", "l:n", lambda f, l: lst(l)[0]),
	(r"(?:last|final)(?: number| entry| one| element| value| item)?", "l:n", lambda f, l: lst(l)[-1]),
	(WDAY, "d:w", lambda f, d: d.strftime("%A") if isinstance(d, date) else None), (WDAY, "w:w", lambda f, w: w if w.lower() in DAYS else None),
	(r"(?:in|after) (\d+) days?(?: time)?|(\d+) days? (?:later|after(?: that)?|from (?:now|then|today))", "w:w", lambda f, a, b, w: DAYS[(DAYS.index(wd(w).lower()) + int(a or b)) % 7].capitalize()),
	(r"(?:how many |number of |count (?:the )?)?days(?: (?:are )?(?:there )?(?:between|from|until|till|since|apart|in between|inbetween))?|day count", "dd:n", lambda f, a, b: abs((b - a).days) if a != b and isinstance(a, date) and isinstance(b, date) else None),
	(r"where(?:abouts)?|which room|what room|(?<='s )room|(?:the )?(?:room|place)(?= (?:where|that|in which|with|of|\w+ (?:is|was|ended up) in))|location|located", "w:w", lambda f, w: f.where(wd(w))),
	(r"who(?:'s| has| is)? (?:got|has|holding|carrying)|who has|holder|whose hands|who ended up with|whoever (?:has|holds|is holding|got)|(?:the )?(?:person|one) (?:who has|holding|with)", "w:w", lambda f, w: f.holder(wd(w).lower().removeprefix("the "))),
	(r"(?:how many |number of )?(?:things|items|objects)(?: is| does)?", "w:n", lambda f, w: as_num(f.ask(f"How many objects is {wd(w).capitalize()} carrying?").replace("none", "0"))),
	(r"(?:the )?(?:things|items|objects) (?:held|carried) by", "w:w", lambda f, w: f.ask(f"What is {wd(w).capitalize()} carrying?").replace(",", ", ")),
	(r"(?:how many|the number of) (?:people|persons)(?: are)? (?:in|at)", "w:n", lambda f, w: sum(f.ask(f"Where is {p}?") == wd(w).lower().removeprefix("the ") for p in f.people())),
] + [x for W, t in ((TW, "t"), (FW, "f")) for x in (  # the truth-teller puzzle, for each kind
	(CNT + W + r"(?: people| ones| individuals| ppl| are there)?|" + W, ":n", lambda f, t=t: puz(f, "how many " + t)),
	(r"(?:the )?(?:name of the )?(?:one |only one |person |only person |individual )?(?:who |that |whoever )?(?:is |always )?" + W + r"(?: one| person| individual)?(?:'s name| name)?", ":w", lambda f, t=t: puz(f, f"the {t} one")),
	(r"(?:how many )?(?:of )?" + W, "o:n", lambda f, o, t=t: puz(f, f"how many of {', '.join(o)} are {t}")),
	(r"(?:an? |the )?" + W, "w:y", lambda f, w, t=t: Y(puz(f, f"is {wd(w).lower()} {t}"))))] + [
	(r"plus|\+|added to|add|(?:more|greater) than", "nn:n", lambda f, a, b: num(a) + num(b)),
	(r"(?:less|fewer) than", "nn:n", lambda f, a, b: num(b) - num(a)),
	(r"minus|less|subtract(?:ed)?|take away|taken away|take off|−|-(?= ?\d)", "nn:n", lambda f, a, b: num(a) - num(b)),
	(r"(?:the )?(?:difference|gap) (?:between|of)", "nn:n", lambda f, a, b: abs(num(a) - num(b))),
	(r"(?:raised )?to the power of|\^", "nn:n", lambda f, a, b: num(a) ** num(b)),
	(r"times|multiplied by|multiply|x|×|\*|product of", "nn:n", lambda f, a, b: num(a) * num(b)),
	(r"divided by|divide|/(?= ?\d)|÷|quotient of", "nn:n", lambda f, a, b: num(a) / num(b)),
]
ANY = re.compile(r"(?<![\w'])(?:" + "|".join(c for c, sig, _ in OPS) + r")(?![\w'])", re.I)
INFIX = re.compile(r"(?<![\w'])(?:" + "|".join(c for c, sig, _ in OPS if len(sig.split(":")[0]) == 2) + r")(?![\w'])", re.I)
OPS = [(re.compile(r"(?<![\w'])(?:" + c + r")(?!(?<=\w)[\w'])", re.I), s, fn) for c, s, fn in OPS]
LOW, HIGH = {OPS[-7][2], OPS[-6][2], OPS[-5][2]}, {OPS[-3][2], OPS[-2][2], OPS[-1][2]}  # plus, minus bind looser than powers, times, divided by
POST = re.compile(r"(?:in words|as a word|written out|spelled out|spelt out|out in words|squared|cubed|doubled|halved|tripled|reversed|backwards?|in reverse|in (?:all )?(?:caps|capitals|capital letters|upper ?case)|prime|even|odd)\W*$")
TOOLQ = set("it there its is are was does do did the a an of i me my you so and also ok okay please what which where who now one more".split())
ENDBAN = set("a an the of in on at for with to by and or but so if then is are was were be do does did can could would will please you we me".split())
CONN = {"by", "to", "from", "and", "with", "into", "than", "of", "in", "for", "on"}
QW = set("what whats how which who whose where when is are was do does did can could would will please tell give find so okay ok um q".split())
NOISE = (ENDBAN | QW | CONN | TOOLQ) - {"into", "my", "q", "than", "whats"} | set("about advise among answer appear appears been between calculate check cheers choose come comes compute confirm contain contains cool count day determine ended er establish fall falls figure finally get got great haha has have hello here hey hi hmm it's just kindly know land lands leave leaves let letters like list lol make makes many much name need next ngl nice number oh out pick place pls plus provide question quick result right rn room say select show sorry state sum take takes tbh thank thanks that this together total uh us value want well whichever word work write yeah yes".split())
AFTER = r"(?=\s*(?:$|[,.?!;:)]|(?:take|takes|contain|appear|odd|even|prime|divisible|by|plus|minus|times|in|to|and|is|was|from|squared|cubed|reversed|backwards|into|divided|multiplied|has|have|contains?|does|do|spelled|written|out|as|then|now|again|together|up|over)\b))"
RN = r"(?:result|answer|number|word|day|room|place|name|person|total|sum|square|cube|figure|value|count|list|grid|synonym|weekday|location|amount|product|difference|outcome|results)"
REFS = (r"(?:what (?:is|was) (?:the )?(?:left|result|answer|total)(?=\W*$| and\b| so\b)|what (?:do|did|would) (?:you|we) (?:conclude|think|say)|what number (?:(?:do|did|would) )?(?:you|we) get"
		r"|(?:that|this) " + RN + r"(?:'s(?: name)?)?|(?<!of )the(?= " + RN + AFTER + r") " + RN + r"|the resulting \w+|the final (?:figure|result|answer|total|value)"
		r"|(?<!do )it|(?<!do )(?:that|this)" + AFTER + r"|(?<!of )them|(?<!of )those|its|their|his|her|whatever (?:that|it) (?:gives|makes|is)|what (?:(?:do|did|would) )?(?:you|we) (?:get|have)(?! (?:for|from|with|if|when)\b))")
QTYPE = [(r"how (?:many|much|long)|count|number of", "n"), (r"who|whose|where|which", "w"), (r"is|are|does|do|whether|if", "y"), (r"what", "nwldmo")]
OSTOP = ENDBAN | QW | {"these", "those", "them", "it", "from", "of", "among", "between", "means", "mean"}
MARK = r"(?:what|whats|how|which|who|whose|where|when|is|are|does|do|did|can|could|would|will|whether|please|kindly|tell|give|find|pick|choose|name|state|provide|confirm|let me|i want|i need|so:|spell|write|count|take|start|begin|work out|use|convert|put|compute|calculate)\b"


def kind(v):
	if isinstance(v, Y):
		return "y"
	if isinstance(v, bool) or v is None:
		return None
	if F.is_num(v) and not (isinstance(v, str) and not re.fullmatch(r"-?\d+(?:\.\d+)?", v.strip())):
		return "n"
	if isinstance(v, list):
		return "l" if all(F.is_num(x) for x in v) else "g" if all(kind(x) == "l" for x in v) and len({len(x) for x in v}) == 1 else "o" if all(isinstance(x, str) for x in v) and len(v) > 1 else None
	return "d" if isinstance(v, date) else "m" if isinstance(v, tuple) else "w" if isinstance(v, str) else None


def asks_for(cl, f=None):
	"""A request marker or any operation word: the clause may not be skipped."""
	return re.search(r"\b(?:what|which|who|whose|where|how)\b", cl, re.I) or "?" in cl and len(cl.split()) > 2 or any(p.search(cl) for p, _, _ in OPS) or f is not None and not f.chatter


def marked(cl):
	s = re.sub(asks.FRAME, "", cl.strip(), flags=re.I)
	s = re.sub(r"^(?:(?:so|and|then|okay|ok|um|uh|like|also|now|next|finally|lol|right|well|oh|cool)\b[\s,]*)+", "", s, flags=re.I)
	return "?" in cl or bool(re.match(MARK, s, re.I) or re.search(r"\b(?:what|which|who|whose|where|how many|how much)\b", s, re.I) or any(p.match(s) for p, _, _ in OPS) or re.search(r"\b(?:want(?:s)? to know|need to know|tell me|let me know|i'?d like|could you|can you|would you|please|kindly)\b|^so:", cl, re.I))


# --- tokens
REWRITE = [(r"^\W*\+\s*(?!\d)|^\W*(?:and |also,? )?(?:use |using )?(?:the )?same rule\W*$", ""), (r",?\s*\(?(?:ignor\w*|not counting|excluding|without(?: counting)?|no) (?:any |the )?(?:spaces?|hyphens?|punctuation)(?:,? (?:and|or) (?:any |the )?(?:spaces?|hyphens?|punctuation))*\)?|,?\s*\b(?:y/n|yes or no|or not|or nah|lol|tbh|rn|pls|plz)\b|\s*\(a, e, i, o,? (?:and )?u\)", ""),
		   (r"\b(what|where|who|that|it|there|here|how)'s\b", r"\1 is"), (r"\bwhat (?:do|does|would) (.+?) add up to\b", r"what is the sum of \1"),
		   (r"\btake (.+?) (?:away|off) from\b|\btake (\d+|[a-z]+(?:-[a-z]+)?) from\b(?=.*\d|.*\bmy\b)", r"subtract \1\2 from"),
		   (r"\bwhat (?:do|would|will|did) (?:you|we|i) get (?:if|when) (?:you |we |i )?", ""), (r"\b(?:the )?(?:sum|total) of (its|their|the) digits(?: (?:of|in))?", r"\1 digit sum of"), (r"^\W*words?\W*$", "in words"),
		   (r"\bhow old will i be in (\d+) years|\bmy age in (\d+) years", r"my age plus \1\2"),
		   (r"\b(?:in )?how many (?:more )?years (?:until|till|before|will (?:it take for )?i|do i have (?:left )?(?:until|before)) (?:i )?(?:turn|be|reach|hit) (\d+)", r"\1 minus my age"),
		   (r"\bwhere am i\b", "where is my name"), (r"\bthe name i (?:gave|told) you\b", "my name"),
		   (r"\b(?:write|spell|say) (it|that|this|the result|the answer) out\b", r"\1 written out"),
		   (r"\badd (?:up )?(the results?|them|those|the numbers)(?: all)?(?: up| together)", r"the sum of \1"), (r"#\s*", "number of "), (r"\breverse the digits of\b", "reverse"), (r"\bto the (?:third|3rd) power\b", "cubed"), (r"\bto the (?:second|2nd) power\b", "squared"), (r"^\W*(?:(?:(?:best|kind|warm)(?:est)? )?regards|yours (?:faithfully|sincerely|truly)|with (?:many )?thanks|many thanks|thanks again|cheers)\b[,\s]*\w*\W*$|^\W*(?:(?:here are|i have|got) )?(?:two|three|a few|a couple of) (?:things|questions)\b[^?]*$|^\W*(?:can|could) you (?:answer|do) (?:all|both)(?: (?:three|two|of them|of these))?\W*$", ""), (r"\b(?:the )?(?:sum|total) of ([^,;.]+?) and ", r"\1 plus "),
		   (r"(?<=[a-z])\s+x\s+(?=\w)", " times "), (r"\b(?:fav|fave)\b", "favorite"), (r"\b(\d+) more\b", r"plus \1"),
		   (r"(?<!my )\b(?:bday|birthday)\b", "my birthday")]


B = P.with_name("learned_block.json")  # words naming operations we lack, learned by learn_block.py
BLOCK = set(json.loads(B.read_text()) if B.exists() else [])
Q = P.with_name("learned_cues.json")  # phrase -> canonical phrase, learned by learn_cues.py
REWRITE[:0] = [(r"\b" + re.escape(p) + r"\b", c) for p, c in (json.loads(Q.read_text()) if Q.exists() else [])]


def clean_clause(s):
	for p, r in REWRITE:
		s = re.sub(p, r, s, flags=re.I)
	return s.replace("’", "'")


def flat(t, pre=()):
	for k, v in t.items():
		ks = pre + tuple(re.findall(r"[a-z]+", k.lower()))
		yield from flat(v, ks) if isinstance(v, dict) else [(ks, v)]


def tokens(f, s, text):
	"""(start, end, kind, payload, source); kinds: op, v(alue), w(eak word), r(eference), c(onnector)."""
	low = s.lower()
	spans = []
	for m in re.finditer(GRID + r"|\[[-\d,\s]*\]", s):
		spans.append((m.start(), m.end(), "v", grid(m.group(0)) if m.group(0)[1:2] == "[" else [as_num(x) for x in re.findall(r"-?\d+", m.group(0))], "lit"))
	for m in re.finditer(r"(?:(?<=[\s(])|^)(?:\(?[a-e]\)\s*)?['\"]?[a-z-]+['\"]?(?:(?:\s*[,/]\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+|\s+(?=\([a-e]\)))(?:\(?[a-e]\)\s*)?['\"]?[a-z-]+['\"]?){2,6}"
						 r"|(?:(?<=is it )|(?<=out of )|(?<=among ))[a-z-]+(?: [a-z-]+)* (?:or|and) [a-z-]+|(?:(?<=of )|(?<=among ))[a-z]+ (?:and|or) [a-z]+(?= (?:are|is|tell|lie))", low):
		o = [x for x in re.finditer(r"['\"]?([a-z-]+)['\"]?", m.group(0)) if not re.fullmatch(r"or|and|[a-e]", x.group(1))]
		while o and o[0].group(1) in OSTOP:
			o.pop(0)
		while o and o[-1].group(1) in OSTOP:
			o.pop()
		if len(o) >= 2 and not any(x.group(1) in OSTOP or any(p.fullmatch(x.group(1)) for p, _, _ in OPS) for x in o):
			spans.append((m.start() + o[0].start(), m.start() + o[-1].end(), "v", [x.group(1) for x in o], "lit"))
	for m in re.finditer(r"[(\d][\d\s+*/x×().-]*[\d)]", s):
		v = f.c.arithmetic(m.group(0)) if re.search(r"\d\s*[-+*/x×]\s*[\d(]", m.group(0)) and m.group(0).count("(") == m.group(0).count(")") else None
		if v is not None:
			spans.append((m.start(), m.end(), "v", v, "np"))
	for m in re.finditer(r"(?<![\w'])" + REFS + r"(?![\w'])", low):
		spans.append((m.start(), m.end(), "r", m.group(0).split()[-1], ""))
	f.logicref("x", "x")
	people = {w.lower() for w in f.people()} | {w.lower() for w in f._puzzle or {}}
	things = {w for l in f.c.story for w in re.findall(r"\b[a-z]{3,}\b", l) if not re.search(r"ed$|^(?:went|took|got|put|left|gave|ran|came|to|the|and|then|after|that|down|back|over|into|later|next)$", w)}
	wl = [(m.start(), m.end()) for m in re.finditer(r"[\w'-]+|'[^']+'|\"[^\"]+\"|\[[^\]]*\]", s)]
	tw = {w for k in f.tool for w in re.split(r"[_\s]+", k.lower())} - CONN - ENDBAN
	ops = []
	for p, sig, fn in OPS:
		for m in filter(None, (p.match(low, q.start()) for q in re.finditer(r"(?<![\w'])\S", low))):
			ops.append((m.start(), m.end(), (sig, (lambda g, fn: lambda f, *a: fn(f, *g, *a))(m.groups(), fn) if p.groups else fn)))
	cues = [(x, y) for x, y, _ in ops if not re.fullmatch(r"(?:the |a )?(?:\w+)", low[x:y]) or y - x > 6]
	cut = lambda a, b: any(a < y and x < b and (k == "r" or not (a <= x and y <= b)) for x, y, k, *_ in spans) or not f.strict and any(a < y and x < b and not (a <= x and y <= b) for x, y in cues)
	i = 0
	while i < len(wl):  # values: the longest piece flow.np reads
		a, got = wl[i][0], None
		for j in range(min(len(wl), i + 14), i, -1):
			b = wl[j - 1][1]
			w0 = low[a:b].split()[0]
			if cut(a, b) or not (w0 in ("a", "the", "my", "his", "her", "their", "today's", "where", "how", "what") or re.match(r"-?[\d'\"\[]", w0) or w0 in tw or re.search(r"\w", w0) and asks.wnum(w0) is not None or re.match(MON, w0)) or low[a:b].split()[-1] in ENDBAN or any(not low[:a + m.start()].endswith("of ") for m in re.finditer(r"(?<![\w'])" + REFS + r"(?![\w'])", low[a:b])) or re.fullmatch(r"'\w'", low[a:b]):
				continue
			if j > i + 1 and (POST.search(low[a:b]) or INFIX.search(low[a:b], 1) or not f.strict and set(low[a:b].split()) & CONN - {"of", "in"}):
				continue
			if re.fullmatch(r"(?:the |only |which )*one", low[a:b]) or re.search(r"\w\W*[()]\W*\w", low[a:b]):
				continue
			key = (s[a:b], len(f.hist), getattr(f, "strict", 0))
			if key not in f.npc:
				try:
					f.npc[key] = f.memory(s[a:b], low[a:b]) or f.logicref(s[a:b], low[a:b]) or f.derived(low[a:b], {k.lower().replace("_", " "): v for k, v in f.tool.items()}) if set(low[a:b].split()) & QW or ANY.search(low[a:b]) else f.np(s[a:b])
				except F.ERRS:
					f.npc[key] = None
			v = f.npc[key]
			v = None if isinstance(v, str) and v.lower() in (NOISE | OSTOP) & set(low[a:b].split()) else v
			if not kind(v) and f.strict:
				ws = set(re.findall(r"[a-z]+", low[a:b])) - {"the", "of", "in", "my", "its", "from"}
				v = next((x for k, x in flat(f.tool) if ws and ws == set(k)), None)
			if kind(v) and not (j == i + 1 and s[a:b][0] == "["):
				got = (a, b, "v", v, "lit" if (re.fullmatch(r"[-\d.,\s]+|['\"].*['\"]", s[a:b]) or asks.wnum(s[a:b]) is not None) else "np")
				break
		if got:
			spans[:] = [x for x in spans if not (a <= x[0] and x[1] <= got[1])] + [got]
			i = next((k for k in range(i, len(wl)) if wl[k][0] >= got[1]), len(wl))
		else:
			i += 1
	taken = lambda a, b: any(a < y and x < b for x, y, *_ in spans)
	for a, b, e in sorted(ops, key=lambda x: (x[0] - x[1], x[0])):
		same = [x for x in spans if x[0] <= a and re.fullmatch(r"(?:(?:is|are|a|an|the) )*", low[x[0]:a]) and b == x[1] and x[2] == "op" and e[0] not in [g[0] for g in x[3]]]
		if same:  # another reading of the same words
			same[0][3].append(e)
		elif not taken(a, b):
			spans.append((a, b, "op", [e], ""))
	ops = sorted((x for x in spans if x[2] == "op"), key=lambda x: x[0])
	for x, y in zip(ops, ops[1:]):  # "apply the rule": one operation
		if [e[1] for e in x[3]] == [e[1] for e in y[3]] and not re.search(r"\w", low[x[1]:y[0]].replace("the", "")):
			spans.remove(y)
	for a, b in wl:
		w = low[a:b].strip("'\"").removesuffix("'s")
		if taken(a, b):
			continue
		if w in CONN:
			spans.append((a, b, "c", w, ""))
		elif w in people or w in things:
			spans.append((a, b, "v", w.capitalize() if w in people else w, "ent"))
		elif (w not in NOISE or re.search(r"\b(?:of|for) $", low[:a]) and w not in OSTOP) and re.fullmatch(r"[a-z][a-z-]+", w) and not (a == wl[0][0] and re.match(r"\s+(?:the|my|its|a|an|how|what|this|that|it)\b", low[b:])):
			spans.append((a, b, "w", s[a:b].strip("'\"").removesuffix("'s"), ""))
	return sorted(spans, key=lambda x: x[0])


# --- typed search
def apply(f, e, args):
	try:
		v = e[1](f, *args)
	except F.ERRS:
		return None
	return None if v is None else clean(v) if isinstance(v, float) else v


def fits(v, t):
	return kind(v) == t or t == "n" and kind(v) == "l" and len(v) == 1 or isinstance(v, Y) and kind(getattr(v, "v", None)) == t


def unv(v):
	return getattr(v, "v", v) if isinstance(v, Y) else v


def parse_tokens(f, toks, hist, ctx):
	"""Chart: C[i][j] maps (kind, value) to (cost, value) for tokens i..j-1."""
	n = len(toks)
	C = [[{} for _ in range(n + 1)] for _ in range(n + 1)]
	cell = lambda i, j: list(C[i][j].values())

	def add(i, j, v, c):
		key = (kind(v), repr(v))
		if key[0] and (key not in C[i][j] or C[i][j][key][0] > c):
			C[i][j][key] = (c, v)

	def imp(t):  # implicit: running value, then context
		h, x = [(r, v) for r, v in enumerate(reversed(hist[-3:])) if fits(v, t)], [v for v in ctx if kind(v) == t][:2]
		return [(COST["imp"] + COST["ref"] * r, v) for r, v in h] + [(COST["ctx"] + COST["ref"] * r, v) for r, v in enumerate(x)]

	def use(i, j, e, slots, c=0, rev=False):
		sig = e[0].split(":")[0]
		for sl in [slots[::-1] if rev else slots] + ([slots[::-1]] if len(set(sig)) > 1 else []):
			for combo in product(*sl):
				if all(fits(v, t) for (_, v), t in zip(combo, sig)):
					r = apply(f, e, [unv(v) for _, v in combo])
					if r is not None:
						add(i, j, r, c + sum(x for x, _ in combo))

	for i, (a, b, k, p, *_) in enumerate(toks):
		if k in "vw":
			add(i, i + 1, p, 0 if k == "v" else COST["weak"])
		elif k == "r":
			want = {"number": "n", "total": "n", "sum": "n", "figure": "n", "count": "n", "word": "w", "room": "w", "place": "w", "name": "w", "list": "l", "grid": "g"}.get(p)
			for r, v in enumerate([sum(v) if kind(v) == "l" and p in ("sum", "total") else v for v in reversed(hist)][:4] or ctx[:1]):
				if want is None or fits(v, want):
					add(i, i + 1, unv(v), COST["ref"] * r)
		elif k == "op":
			for e in p:
				sig = e[0].split(":")[0]
				use(i, i + 1, e, [imp(t) for t in sig], .5 * (len(sig) > 1) + .5 * bool(re.search(r" (?:of|in|for)$", f.cur[a:b]) or re.match(r"\s+(?:of|in|for)\b", f.cur[b:])))  # "X of" wants the value after it
	skip = lambda q: toks[q][2] in "wcr"
	comma = lambda q: "," in f.cur[toks[q - 1][1]:toks[q][0]]
	for L in range(2, n + 1):
		for i in range(0, n - L + 1):
			j = i + L
			for c, v in cell(i + 1, j) if skip(i) else ():
				add(i, j, v, c + COST["skipref"] * (toks[i][2] == "r"))
			for c, v in cell(i, j - 1) if skip(j - 1) else ():
				add(i, j, v, c + COST["skipref"] * (toks[j - 1][2] == "r"))
			for k in range(i + 1, j):  # a date with a year
				for c1, v1 in cell(i, k):
					for c2, v2 in cell(k, j):
						if kind(v1) in "md" and kind(v2) == "n" and 1900 < v2 < 2200:
							try:
								add(i, j, date(v2, *v1) if kind(v1) == "m" else date(v2, v1.month, v1.day), c1 + c2 + .1)
							except ValueError:
								pass
			fr = any(toks[q][2] == "c" and toks[q][3] == "from" for q in range(i, j))
			for o, (x, y) in ((i, (i + 1, j)), (j - 1, (i, j - 1))):  # prefix and postfix
				for e in toks[o][3] if toks[o][2] == "op" else ():
					sig, side = e[0].split(":")[0], COST["side"] * (o == j - 1)
					if len(sig) == 1:
						late = COST["scope"] * (o == j - 1 and (i > 0 and (comma(o) or j == n) and sig != "l" or not comma(o) and any(toks[q][2] == "op" and any(g[1] in LOW for g in toks[q][3]) for q in range(i, o))))
						wide = o == i and (toks[y - 1][2] == "op" and y - x > 1 and "l:l" not in [g[0] for g in toks[y - 1][3]]) or o == i and any(toks[q][2] == "op" and any(len(g[0].split(":")[0]) == 2 for g in toks[q][3]) for q in range(x + 1, y - 1))
						use(i, j, e, [cell(x, y)], (side * (sig != "w") if o == i else late) + COST["scope"] * wide)
					elif len(sig) == 2:
						for m in range(x + 1, y) if o == i or sig != "nn" else ():
							use(i, j, e, [cell(x, m), cell(m, y)], side, fr and o == i and sig == "nn")
						if o == i or sig[0] != sig[1]:
							use(i, j, e, [imp(sig[0]), cell(x, y)], .2 * (o != i))
						if o != i or sig[0] != sig[1]:
							use(i, j, e, [cell(x, y), imp(sig[1])], .2 * (o != i))
			for k in range(i + 1, j - 1):  # infix
				for e in toks[k][3] if toks[k][2] == "op" else ():
					if len(e[0].split(":")[0]) == 2:
						loose = e[1] in HIGH and any(g[1] in LOW for q in range(i, j) if q != k and toks[q][2] == "op" for g in toks[q][3])
						use(i, j, e, [cell(i, k), cell(k + 1, j)], COST["scope"] * (i > 0 and comma(k) or loose and not comma(k)))
			if len(C[i][j]) > 8:
				C[i][j] = dict(sorted(C[i][j].items(), key=lambda x: x[1][0])[:8])
	return C


def pieces(f, toks, hist, ctx, qt):
	"""Plans as consecutive pieces: [(cost, [values])], cheapest first."""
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
			if all(t[2] in "wc" for t in seg):  # nothing asked here: chatter between requests
				out += go(i + j, h, n) if j == len(toks) - i or toks[i + j][2] not in "wc" else []
				continue
			bare = not any(t[2] == "op" or t[2] == "v" and t[4] == "np" for t in seg) and any(t[2] == "v" for t in seg)
			for (k, _), (c, v) in sorted(C[0][j].items(), key=lambda x: x[1][0])[:3]:
				only = not any(t[2] in ("op", "r") for t in seg)
				c += COST["piece"] * (n > 0 and not (j == 1 and seg[0][2] == "r")) + COST["piece"] * (only and k == "d") + COST["lit"] * bare * (qt is not None or n > 0 or j < len(toks) or f.asked or not f.start) + COST["qtype"] * (n == 0 and qt is not None and k not in qt)
				if c < 5:
					out += [(c + c2, [v] + rest) for c2, rest in go(i + j, h + [v], n + 1)]
		return sorted({repr(v): (c, v) for c, v in sorted(out, key=lambda x: -x[0])}.values(), key=lambda x: x[0])[:6]
	return go(0, list(hist), 0)


def parse(f, cl, text, ctx=()):
	"""A clause as [(value, is_out, verdict)]; raises Fail."""
	m = re.search(r",?\s*\b(?:if|given that|assuming) i(?:'m| am) (\d+)(?: years old)?,?", cl, re.I)
	if m:  # "if I am 40"
		f.facts["age"], cl = f"{m.group(1)} years old", cl[:m.start()] + " " + cl[m.end():]
	s = clean_clause(cl).strip().rstrip("?.!")
	if re.fullmatch(r"(?:\W*(?:(?:the )?(?:input|output|example|test|grid)\s*\d*\s*(?:grid)?\s*(?:is|:|=|->)?)?\s*" + GRID + r"\W*)+", s, re.I):
		return []  # grids given: context for later
	G = {m.group(1).lower(): m.group(2) for m in re.finditer(r"\b(input|output)(?: grid)?\s*(?:is|:|=)?\s*(" + GRID + ")", text, re.I)}
	s = re.sub(r"\bthe (input|output)(?: grid)?\b", lambda m: G.get(m.group(1).lower(), m.group(0)), s, flags=re.I)
	if ":" in s and not asks_for(s.rsplit(":", 1)[0]):
		s = s.rsplit(":", 1)[1].strip()  # a preamble
	ctx = list(ctx) + [date(*map(int, v.split("-"))) for _, v in flat(f.tool) if isinstance(v, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", v)]
	f.npc, f.asked, f.cur, f.ctx, f.chatter = getattr(f, "npc", {}), "?" in cl, s, ctx, False
	f.start = re.match(r"\W*(?:(?:ok|okay|so|now|then|and|first)\W+)*(?:take|start with|begin with|use|the word|the number|think of)\b", s, re.I)
	low = re.sub(asks.FRAME, "", s.lower())
	f.qt = qt = next((t for p, t in QTYPE if re.match(r"\W*(?:so |and |okay |um |like )*(?:" + p + r")\b", low)), None)
	for f.strict in (1, 0):  # tool fields by name, then by neighbours
		toks = tokens(f, s, text)
		toks = [t for t in toks if t[2] != "c" or t[3] == "from"]
		wop = [k for k, t in enumerate(toks) if t[2] == "op" and any("w" in e[0].split(":")[0] for e in t[3])]
		dw = [t[0] for k, t in enumerate(toks) if t[2] == "w" and len(t[3]) > 3 and not any(abs(k - q) == 1 for q in wop)]
		drop = len(dw)
		if any(t[2] == "w" and t[3].lower() in BLOCK for t in toks):
			raise F.Fail("an operation we do not know")  # learned_block.json
		toks = [t for k, t in enumerate(toks) if t[2] != "w" or any(abs(k - q) == 1 for q in wop)]
		if len(toks) > 16:
			raise F.Fail("too long")
		if [kind(t[3]) if t[2] == "v" else t[2] for t in toks if t[2] in ("v", "r", "op")] == ["o"]:
			return []  # options given alone: context for later
		f.chatter = not any(t[2] == "op" for t in toks)
		if not any(t[2] in "opvr" for t in toks) and not re.search(r"\b(?:what|which|who|whose|where|how|when|why)\b", s, re.I):
			if f.strict:
				continue
			return []  # nothing asked: "can you help?", "same rule"
		if drop and not (f.start and max(dw) < f.start.end()) and not any(t[2] == "op" for t in toks) and (drop > 1 or any(t[4] == "lit" for t in toks)):
			toks = []  # values alone, with words left unexplained: not understood
		plans = [] if not any(t[2] in ("op", "v", "r") for t in toks) else [(c + COST["drop"] * drop, v) for c, v in pieces(f, toks, f.hist, list(ctx), qt) if v and c + COST["drop"] * drop < COST["max"]]
		if plans:
			break
	f.strict = 0
	head = re.search(r"\b(?:which|what) ([a-z]+)", s.lower())
	if plans and head and head.group(1) not in NOISE | {"day", "room"} and all(t[2] == "r" for t in toks):
		plans = []  # "which warehouse is it?": not a reference to the last answer
	if not plans and f.tool and qt != "y" and (f.asked or head) and not any(t[2] == "op" and not re.fullmatch(r"where|what|which", s[t[0]:t[1]], re.I) for t in toks):  # a question about a tool field
		ws = [w for w in re.findall(r"[a-z]+", s.lower()) if w not in TOOLQ]
		v = f.toolref(" ".join(ws), " ".join(ws)) if ws else None
		v = v.get("name") if isinstance(v, dict) else v
		if kind(v):
			return [(v, True, None)]
	if not plans:
		raise F.Fail("no plan")
	c0, v0 = plans[0]
	near = [v for c, v in plans if c < c0 + COST["margin"]]
	if any(repr(v[-1]) != repr(v0[-1]) for v in near):
		raise F.Fail("plans disagree")
	v0 = max(near, key=len)  # agreeing plans: the one that says most
	return [(getattr(v, "v", None), False, str(v)) if isinstance(v, Y) else (v, True, None) for v in v0]


GRID = r"\[\s*\[[-\d,\s\[\]]*\]\s*\]"
grid = lambda t: [[as_num(x) for x in re.findall(r"-?\d+", r)] for r in re.findall(r"\[([^\[\]]*)\]", t)]


def context_values(text):
	"""Grids, lists, dates and option lists anywhere in the conversation, nearest first."""
	out = [grid(m.group(0)) for m in re.finditer(GRID, text)]
	pairs = [m.span() for m in asks.PAIR.finditer(text)] + [m.span() for m in re.finditer(GRID, text)]
	for m in re.finditer(r"\[[-\d,\s]+\]", text):
		if not any(a <= m.start() < b for a, b in pairs):
			out.append([as_num(x) for x in re.findall(r"-?\d+", m.group(0))])
	for m in re.finditer(r"\b\d{4}-\d\d-\d\d\b|\b(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + MON + r"(?:,?\s*\d{4})?|" + MON + r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?)\b", text, re.I):
		d = parse_date(m.group(0)) if "-" not in m.group(0) else date(*map(int, m.group(0).split("-")))
		if d:
			out.append(d)
	for m in re.finditer(r"(?:are|is|were|:|list|options?|choices?|between|from|these|of|among)\s*:?\s+((?:'?[a-z-]+'?,\s*){1,5}'?[a-z-]+'?(?:,?\s+(?:and|or)\s+'?[a-z-]+'?|(?=\s*[.?!,:]|$)))", text, re.I):
		out.append([x.strip("'") for x in re.split(r",\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+", m.group(1))])
	out += [m.group(1).capitalize() for m in re.finditer(r"\btoday is (\w+day)\b", text, re.I)]
	return out[::-1]
