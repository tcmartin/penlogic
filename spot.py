"""Value spotting and typed search (SYSTEM-MAP section 7).

For a clause the grammar in flow.py cannot parse: find operation cues and typed values anywhere in it,
drop every other word, and search for compositions that use them all. Arguments come from the spans
beside an operation, or implicitly from the running value or values spotted elsewhere in the
conversation. The cheapest plan is answered only if no plan of near cost gives a different value.
"""
import json, pathlib, re
from itertools import product
from datetime import date
import asks, flow as F
from pipeline import words, as_num, clean, parse_date, relword, MON

U = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
T = "twenty thirty forty fifty sixty seventy eighty ninety".split()
O = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split()
NW = r"\b(?:" + "|".join(U[1:] + T + ["hundred", "thousand"]) + r")\b"
re._MAXCACHE = max(re._MAXCACHE, 4096)     # many patterns are built at run time; avoid recompiling them
COST = {"imp": 1.0, "ctx": 1.5, "piece": 0.8, "lit": 3.0, "weak": 0.3, "qtype": 1.0, "max": 2.5, "scope": 0.6, "skipref": 0.7, "ref": 0.6, "side": 0.2, "margin": 0.5}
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


def carry(f, w):
	return as_num(f.ask(f"How many objects is {wd(w).capitalize()} carrying?").replace("none", "0"))


def puz(f, q, *a):
	v = f.logicref(q, q % a if a else q)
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


def days(a, b):
	if not (isinstance(a, date) and isinstance(b, date)) or a == b:
		raise F.Fail("not two dates")
	return abs((b - a).days)


CNT = r"(?:how many|(?:the )?number of|count of|count)(?: the)?(?: of them| people| persons| ones| individuals)?(?: who| that)?(?: always)? "
SYN = r"(?:(?:is|are) )?(?:a |the )?syn(?:onyms?)?(?: (?:of|for))?|means? the same(?: thing)?(?: as)?|(?:has |have |shares |carries |with )?(?:the )?same meaning(?: as)?|shares the meaning of|(?:is )?synonymous (?:with|to)|(?:is )?(?:closest|nearest|similar) (?:in meaning )?to|another word for|means?|meaning"
TW = r"(?:honest|truth ?-?tellers?|knights?|truthful|tell(?:s|ing)? the truth)"
FW = r"(?:liars?|lying|knaves?|dishonest|lie|lies)"
# (cue, signature "args:out", function(flow, *args)); several entries may share a cue
OPS = [
	(r"(?:letter|character|char) ?count|(?:the )?(?:number of |how many |count (?:of )?(?:the )?)?(?:letters|characters|chars)|how long|length", "w:n", lambda f, w: F.letters(wd(w))),
	(r"(?:how many times (?:does |do )?|(?:the )?number of (?:times )?|count (?:of )?(?:the )?)?(?:(?:the )?letter ['\"]?([a-z])['\"]?|['\"]([a-z])['\"]|([a-z])'s)(?:s)?(?: appears?| occurs?| shows? up)?", "w:n", lambda f, a, b, c, w: wd(w).lower().count(a or b or c)),
	(r"(?:the )?(?:number of |how many )?vowels|vowel ?count", "w:n", lambda f, w: sum(c in "aeiou" for c in wd(w).lower())),
	(r"(?:in |all |big |block )*(?:caps|capitals|capital letters|upper ?case|capitali[sz]ed|block letters|big letters)", "w:w", lambda f, w: wd(w).upper()),
	(r"backwards?|reversed?|in reverse(?: order)?|mirrored|flipped|flip", "w:w", lambda f, w: wd(w)[::-1].lower()),
	(r"in words|as (?:a )?words?|(?:written|spelled|spelt) out|spell(?: it)? out|write(?: it)? out|in english|(?:the )?(?:english )?(?:word|name) for", "n:w", lambda f, n: words(num(n)) if num(n) == int(num(n)) else None),
	(r"(?:the )?digit ?sum|(?:the )?sum of (?:the |its |all )?digits|digits(?: \w+)? add up|add (?:up )?(?:the |its )?digits|digits", "n:n", lambda f, n: sum(int(c) for c in F.show(num(n)) if c.isdigit())),
	(r"squared|square(?: of)?", "n:n", lambda f, n: num(n) ** 2), (r"cubed|cube(?: of)?", "n:n", lambda f, n: num(n) ** 3),
	(r"doubled?|twice", "n:n", lambda f, n: num(n) * 2), (r"tripled?", "n:n", lambda f, n: num(n) * 3), (r"halved?|half(?: of)?", "n:n", lambda f, n: num(n) / 2),
	(r"(?:a )?prime(?: numbers?)?", "n:y", lambda f, n: prime(n)),
	(r"even or odd|odd or even|odd/even|even/odd|(even|odd)", "n:y", lambda f, q, n: parity(num(n), q)),
	(r"divisible by|div by|(?:a )?multiple of|divides? evenly (?:by|into)|divide evenly by", "nn:y", lambda f, a, b: yes(num(a), num(a) % num(b) == 0, f"{F.show(num(a))} is {'a' if num(a) % num(b) == 0 else 'not a'} multiple of {F.show(num(b))}")),
	(r"(?:greater|more|bigger|larger|higher) than", "nn:y", lambda f, a, b: yes(num(a), num(a) > num(b), F.show(num(a)))),
	(r"(?:smaller|less|lower|fewer) than", "nn:y", lambda f, a, b: yes(num(a), num(a) < num(b), F.show(num(a)))),
	(r"first letter|initial", "w:w", lambda f, w: wd(w)[0]), (r"last letter", "w:w", lambda f, w: wd(w)[-1]),
	(SYN, "wo:w",
	 lambda f, w, o: f.pick_synonym(wd(w), [x for x in o if x.lower() != w.lower()])),
	(SYN, "ww:y", lambda f, a, b: same(f, wd(a), wd(b))),
	(r"(?:an?|another|some|one) (?:synonym|other word|word)s? (?:for|of|meaning)|synonyms? for|another word for", "w:w", lambda f, w: f.c.synonym(f"synonym for {wd(w)}")),
	(r"(?:the )?(?:opposite|antonym)(?: of)?", "w:w", lambda f, w: relword("op", wd(w))),
	(r"what (?:do|would|will|did) (?:you|we|i) get (?:for|from|with)|what about|output(?:s)?(?: for| of| from)?|(?:the )?results? (?:for|from)|out for|comes? out(?: of| for| from)?|becomes?|turns? into|goes to|do (?:that|it|the same(?: thing)?) (?:to|on|with)|feed(?: it)?|through it|machine makes|gives? back|(?:the )?rule|apply|applied to|(?:you|we)(?:'d| would) get|(?:you|we) get (?:from|for|out of)|get from|you end up with|produced|comes? out", "l:l",
	 lambda f, l: f.apply_rule(lst(l))),
	(r"(?:the )?(?:sum|total)(?: of)?|add(?:ed)? (?:up|together)|add up|added", "l:n", lambda f, l: sum(lst(l))),
	(r"how many (?:numbers|values|items|elements|entries)|(?:the )?(?:number|count) of (?:numbers|values|items|elements|entries)|length", "l:n", lambda f, l: len(lst(l))),
	(r"(?:the )?(?:largest|biggest|max(?:imum)?|highest|greatest|winning|top|best)(?: one| number| value| score)?", "l:n", lambda f, l: max(lst(l))),
	(r"(?:the )?(?:smallest|min(?:imum)?|lowest|least)(?: one| number| value)?", "l:n", lambda f, l: min(lst(l))),
	(r"(?:the )?first(?: number| entry| one| element| value| item)?", "l:n", lambda f, l: lst(l)[0]),
	(r"(?:the )?(?:last|final)(?: number| entry| one| element| value| item)?", "l:n", lambda f, l: lst(l)[-1]),
	(r"(?:the )?(?:weekday|day of (?:the )?week|day name|dow)|what day|which day|(?:the )?(?:name of the )?day(?= (?:[a-z]+ )?\d)", "d:w", lambda f, d: d.strftime("%A") if isinstance(d, date) else None),
	(r"(?:how many |number of |count (?:the )?)?days(?: (?:are )?(?:there )?(?:between|from|until|till|since|apart|in between|inbetween))?|day count", "dd:n", lambda f, a, b: days(a, b)),
	(r"where(?:abouts)?|which room|what room|(?:the )?room|location|located", "w:w", lambda f, w: f.where(f.np_or_text(wd(w)))),
	(r"who(?:'s| has| is)? (?:got|has|holding|carrying)|who has|holder|whose hands|who ended up with|whoever (?:has|holds|is holding|got)|(?:the )?(?:person|one) (?:who has|holding|with)", "w:w", lambda f, w: f.holder(wd(w).lower().removeprefix("the "))),
	(r"(?:how many |number of )?(?:things|items|objects)(?: is| does)?", "w:n", carry),
	(r"(?:the )?(?:things|items|objects) (?:held|carried) by", "w:w", lambda f, w: f.ask(f"What is {wd(w).capitalize()} carrying?").replace(",", ", ")),
	(r"(?:how many|the number of) (?:people|persons)(?: are)? (?:in|at)", "w:n", lambda f, w: sum(f.ask(f"Where is {p}?") == wd(w).lower().removeprefix("the ") for p in f.people())),
	(CNT + TW + r"(?: people| ones| individuals| ppl| are there)?|" + TW, ":n", lambda f: puz(f, "how many t")),
	(CNT + FW + r"(?: people| ones| individuals| ppl| are there)?|" + FW, ":n", lambda f: puz(f, "how many f")),
	(r"(?:the )?(?:name of the )?(?:one |only one |person |only person |individual )?(?:who |that )?(?:always )?" + TW + r"(?: one| person| individual)?(?:'s name| name)?", ":w", lambda f: puz(f, "the t one")),
	(r"(?:the )?(?:name of the )?(?:one |only one |person |only person |individual )?(?:who |that )?(?:always )?" + FW + r"(?: one| person| individual)?(?:'s name| name)?", ":w", lambda f: puz(f, "the f one")),
	(r"(?:how many )?(?:of )?" + TW, "o:n", lambda f, o: puz(f, "how many of %s are t", ", ".join(o))),
	(r"(?:how many )?(?:of )?" + FW, "o:n", lambda f, o: puz(f, "how many of %s are f", ", ".join(o))),
	(r"(?:an? |the )?" + TW, "w:y", lambda f, w: Y(puz(f, "is %s t", wd(w).lower()))),
	(r"(?:an? |the )?" + FW, "w:y", lambda f, w: Y(puz(f, "is %s f", wd(w).lower()))),
	(r"plus|\+|added to|add|more than|sum of", "nn:n", lambda f, a, b: num(a) + num(b)),
	(r"minus|less|subtract(?:ed)?|take away|taken away|take off|−|-(?= ?\d)", "nn:n", lambda f, a, b: num(a) - num(b)),
	(r"(?:the )?(?:difference|gap) (?:between|of)", "nn:n", lambda f, a, b: abs(num(a) - num(b))),
	(r"times|multiplied by|multiply|x|×|\*|product of", "nn:n", lambda f, a, b: num(a) * num(b)),
	(r"divided by|divide|over|/|÷", "nn:n", lambda f, a, b: num(a) / num(b)),
]
ANY = re.compile(r"(?<![\w'])(?:" + "|".join(c for c, sig, _ in OPS) + r")(?![\w'])", re.I)
INFIX = re.compile(r"(?<![\w'])(?:" + "|".join(c for c, sig, _ in OPS if len(sig.split(":")[0]) == 2) + r")(?![\w'])", re.I)
OPS = [(re.compile(r"(?<![\w'])(?:" + c + r")(?!(?<=\w)[\w'])", re.I), s, fn) for c, s, fn in OPS]
POST = re.compile(r"(?:in words|as a word|written out|spelled out|spelt out|out in words|squared|cubed|doubled|halved|tripled|reversed|backwards?|in reverse|in (?:all )?(?:caps|capitals|capital letters|upper ?case)|prime|even|odd)\W*$")
TOOLQ = set("it there its is are was does do did the a an of i me my you so and also ok okay please what which where who now one more".split())
ENDBAN = set("a an the of in on at for with to by and or but so if then is are was were be do does did can could would will please you we me".split())
CONN = {"by", "to", "from", "and", "with", "into", "than", "of", "in", "for", "on"}
NOISE = set("a an the so um uh er like okay ok then if you we i is are was were be been to by from of in on at for with what how which who whose where when do does did can could would will please me us tell give find "
			"count compute calculate work out figure get let know want need just it's its it that this also now next finally well oh lol tbh rn pls plus and or but there here about "
			"say write show state provide confirm advise establish determine kindly much many number answer result value question one more "
			"pick choose select among between great cool nice hmm ngl haha thanks thank cheers quick check sorry yeah yes hey hi hello right "
			"take takes have has contain contains appear appears get got make makes come comes fall falls land lands leave leaves ended together whichever name "
			"day room place word list sum total count letters".split())
AFTER = r"(?=\s*(?:$|[,.?!;:)]|(?:take|takes|contain|appear|by|plus|minus|times|in|to|and|is|was|from|squared|cubed|reversed|backwards|into|divided|multiplied|has|have|contains?|does|do|spelled|written|out|as|then|now|again|together|up|over)\b))"
RN = r"(?:result|answer|number|word|day|room|place|name|total|sum|figure|value|count|list|synonym|weekday|location|amount|product|difference|outcome|results)"
REFS = (r"(?:what (?:is|was) (?:the )?(?:left|result|answer|total)|what (?:do|did|would) (?:you|we) (?:conclude|think|say)|what number (?:(?:do|did|would) )?(?:you|we) get"
		r"|(?:that|this) " + RN + r"(?:'s(?: name)?)?|(?<!of )the(?= " + RN + AFTER + r") " + RN + r"|the resulting \w+"
		r"|it|(?:that|this)" + AFTER + r"|(?<!of )them|(?<!of )those|its|their|his|her|whatever (?:that|it) (?:gives|makes|is)|what (?:(?:do|did|would) )?(?:you|we) (?:get|have)(?! (?:for|from|with|if|when)\b))")
QTYPE = [(r"how (?:many|much|long)|count|number of", "n"), (r"who|whose|where|which", "w"), (r"is|are|does|do|whether|if", "y")]
QW = set("what whats how which who whose where when is are was do does did can could would will please tell give find so okay ok um q".split())
OSTOP = ENDBAN | QW | {"these", "those", "them", "it", "from", "of", "among", "between", "means", "mean"}
MARK = r"(?:what|whats|how|which|who|whose|where|when|is|are|does|do|did|can|could|would|will|whether|please|kindly|tell|give|find|pick|choose|name|state|provide|confirm|let me|i want|i need|so:|spell|write|count|add|subtract|multiply|divide|take|start|begin|work out|square|double|halve|reverse|use|apply|convert|put|compute|calculate)\b"


def kind(v):
	if isinstance(v, Y):
		return "y"
	if isinstance(v, bool) or v is None:
		return None
	if F.is_num(v) and not (isinstance(v, str) and not re.fullmatch(r"-?\d+(?:\.\d+)?", v.strip())):
		return "n"
	if isinstance(v, list):
		return "l" if all(F.is_num(x) for x in v) else "o" if all(isinstance(x, str) for x in v) and len(v) > 1 else None
	return "d" if isinstance(v, date) else "m" if isinstance(v, tuple) else "w" if isinstance(v, str) else None


def asks_for(cl):
	"""Does a clause ask for something: a request marker, or any operation word (then it may not be skipped)."""
	return marked(cl) or any(p.search(cl) for p, _, _ in OPS)


def marked(cl):
	s = re.sub(asks.FRAME, "", cl.strip(), flags=re.I)
	s = re.sub(r"^(?:(?:so|and|then|okay|ok|um|uh|like|also|now|next|finally|lol|right|well|oh|cool)\b[\s,]*)+", "", s, flags=re.I)
	return "?" in cl or bool(re.match(MARK, s, re.I) or re.search(r"\b(?:what|which|who|whose|where|how many|how much)\b", s, re.I) or any(p.match(s) for p, _, _ in OPS) or re.search(r"\b(?:want(?:s)? to know|need to know|tell me|let me know|i'?d like|could you|can you|would you|please|kindly)\b|^so:", cl, re.I))


# ------------------------------------------------------------------ tokens
def clean_clause(s):
	s = re.sub(r"\s*\((?:no|not counting|ignore|ignoring|without)[^)]*\)|,?\s*\b(?:y/n|yes or no|or not|or nah|lol|tbh|rn|pls|plz)\b", "", s, flags=re.I)
	s = re.sub(r"\b(what|where|who|that|it|there|here|how)'s\b", r"\1 is", s, flags=re.I)
	s = re.sub(r"\bwhat (?:do|does|would) (.+?) add up to\b", r"what is the sum of \1", s, flags=re.I)
	s = re.sub(r"\btake (.+?) (?:away|off) from\b|\btake (\d+|[a-z]+(?:-[a-z]+)?) from\b(?=.*\d|.*\bmy\b)", lambda m: f"subtract {m.group(1) or m.group(2)} from", s, flags=re.I)
	s = re.sub(r"\bwhat (?:do|would|will|did) (?:you|we|i) get (?:if|when) (?:you |we |i )?", "", s, flags=re.I)
	s = re.sub(r"\b(?:the )?sum of (its|their|the) digits(?: of)?", lambda m: "its digit sum" if m.group(1) != "the" else "the digit sum of", s, flags=re.I)
	s = re.sub(r"^\W*words?\W*$", "in words", s, flags=re.I)
	s = re.sub(r"\bhow old will i be in (\d+) years|\bmy age in (\d+) years", r"my age plus \1\2", s, flags=re.I)
	s = re.sub(r"\b(?:in )?how many (?:more )?years (?:until|till|before|will (?:it take for )?i|do i have (?:left )?(?:until|before)) (?:i )?(?:turn|be|reach|hit) (\d+)", r"\1 minus my age", s, flags=re.I)
	s = re.sub(r"\bwhere am i\b", "where is my name", s, flags=re.I)
	s = re.sub(r"\bthe name i (?:gave|told) you\b", "my name", s, flags=re.I)
	s = re.sub(r"\bwhat (?:is|was|does) (\w+) (?:carrying|holding|carry|hold|have)\b", r"the items carried by \1", s, flags=re.I)
	s = re.sub(r"\b(?:write|spell) (?:it |this |that )?out (.+?) in words", r"\1 in words", s, flags=re.I)
	s = re.sub(r"\b(?:write|spell|say) (it|that|this|the result|the answer) out\b", r"\1 written out", s, flags=re.I)
	s = re.sub(r"\badd (?:up )?(the results?|them|those|the numbers)(?: all)?(?: up| together)", r"the sum of \1", s, flags=re.I)
	s = re.sub(r"\s*\(a, e, i, o,? (?:and )?u\)", "", s)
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


def flat(t, pre=()):
	for k, v in t.items():
		ks = pre + tuple(re.findall(r"[a-z]+", k.lower()))
		yield from flat(v, ks) if isinstance(v, dict) else [(ks, v)]


def tokens(f, s, text):
	"""(start, end, kind, payload): kind 'op' (list of entries), 'v' (value, strong), 'w' (weak word), 'r' (reference), 'c' (connector)."""
	low = s.lower()
	spans = []
	for m in re.finditer(r"\[[-\d,\s]*\]", s):
		spans.append((m.start(), m.end(), "v", [as_num(x) for x in re.findall(r"-?\d+", m.group(0))], "comp" if any(a <= m.start() + 1 and m.end() - 1 <= b for a, b in f.spot_lits) else "lit"))
	for m in re.finditer(r"(?:(?<=\s)|^)(?:\(?[a-e]\)\s*)?['\"]?[a-z-]+['\"]?(?:(?:\s*[,/]\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+|\s+(?=\([a-e]\)))(?:\(?[a-e]\)\s*)?['\"]?[a-z-]+['\"]?){2,6}"
						 r"|(?<=is it )[a-z-]+(?: [a-z-]+)* or [a-z-]+|(?:(?<=of )|(?<=among ))[a-z]+ (?:and|or) [a-z]+(?= (?:are|is|tell|lie))", low):
		o = [x.strip("'\"") for x in re.split(r"\s*[,/]\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+|\s+|\(?[a-e]\)", m.group(0)) if x.strip("'\"")]
		a = m.start()
		while o and o[0] in OSTOP:
			a = low.index(o.pop(0), a) + 1
		while o and o[-1] in OSTOP:
			o.pop()
		if len(o) >= 2 and not any(x in OSTOP or any(p.fullmatch(x) for p, _, _ in OPS) for x in o):
			e = low.rindex(o[-1], a, m.end()) + len(o[-1])
			spans.append((low.index(o[0], a - 1) - (low[low.index(o[0], a - 1) - 1] in "'\""), e + (low[e:e + 1] in "'\""), "v", o, "lit"))
	for m in re.finditer(r"[(\d][\d\s+*/x×().-]*[\d)]", s):
		v = f.c.arithmetic(m.group(0)) if re.search(r"\d\s*[-+*/x×]\s*[\d(]", m.group(0)) and m.group(0).count("(") == m.group(0).count(")") else None
		if v is not None:
			spans.append((m.start(), m.end(), "v", v, "np"))
	for m in re.finditer(r"(?<![\w'])" + REFS + r"(?![\w'])", low):
		spans.append((m.start(), m.end(), "r", m.group(0).split()[-1], ""))
	f.logicref("x", "x")
	people = {w.lower() for w in f.people()} | {w.lower() for w in f._puzzle or {}}
	things = {w.lower() for l in f.c.story for w in re.findall(r"\bthe ([a-z]+)", l)}
	wl = [(m.start(), m.end()) for m in re.finditer(r"[\w'-]+|'[^']+'|\"[^\"]+\"|\[[^\]]*\]", s)]
	tw = {w for k in f.tool for w in re.split(r"[_\s]+", k.lower())} - CONN - ENDBAN
	ops = []
	for p, sig, fn in OPS:
		for m in filter(None, (p.match(low, q.start()) for q in re.finditer(r"(?<![\w'])\S", low))):
			ops.append((m.start(), m.end(), (sig, (lambda g, fn: lambda f, *a: fn(f, *g, *a))(m.groups(), fn) if p.groups else fn)))
	cues = [(x, y) for x, y, _ in ops if not re.fullmatch(r"(?:the |a )?(?:\w+)", low[x:y]) or y - x > 6]
	cut = lambda a, b: any(a < y and x < b and (k == "r" or not (a <= x and y <= b)) for x, y, k, *_ in spans) or not f.strict and any(a < y and x < b and not (a <= x and y <= b) for x, y in cues)
	i = 0
	while i < len(wl):           # values: the longest piece flow.np can evaluate (the old grammar as a proposer)
		a, got = wl[i][0], None
		for j in range(min(len(wl), i + 14), i, -1):
			b = wl[j - 1][1]
			w0 = low[a:b].split()[0]
			if cut(a, b) or not (w0 in ("a", "the", "my", "his", "her", "their", "today's", "where", "how", "what") or re.match(r"-?[\d'\"\[]", w0) or w0 in tw or re.search(r"\w", w0) and asks.wnum(w0) is not None or re.match(MON, w0)) or low[a:b].split()[-1] in ENDBAN or any(not low[:a + m.start()].endswith("of ") for p in (REFS,) for m in re.finditer(r"(?<![\w'])" + p + r"(?![\w'])", low[a:b])) or re.fullmatch(r"'\w'", low[a:b]):
				continue
			if j > i + 1 and (POST.search(low[a:b]) or INFIX.search(low[a:b], 1) or not f.strict and set(low[a:b].split()) & CONN - {"of", "in"}):
				continue
			if re.fullmatch(r"(?:the |only |which )*one", low[a:b]):
				continue
			key = (s[a:b], len(f.hist), getattr(f, "strict", 0))
			if key not in f.npc:
				try:
					f.npc[key] = f.memory(s[a:b], low[a:b]) or f.logicref(s[a:b], low[a:b]) if set(low[a:b].split()) & QW or ANY.search(low[a:b]) else f.np(s[a:b])
				except F.ERRS:
					f.npc[key] = None
			v = f.npc[key]
			v = None if isinstance(v, str) and v.lower() in (NOISE | OSTOP) & set(low[a:b].split()) else v
			if not kind(v) and f.strict:
				ws = set(re.findall(r"[a-z]+", low[a:b])) - {"the", "of", "in", "my", "its", "from"}
				v = next((x for k, x in flat(f.tool) if ws and ws == set(k)), None)
			if kind(v) and not (j == i + 1 and s[a:b][0] == "["):
				got = (a, b, "v", v, "lit" if (re.fullmatch(r"[-\d.,\s]+|['\"].*['\"]", s[a:b]) or asks.wnum(s[a:b]) is not None) and not any(x <= a + 1 and b - 1 <= y for x, y in f.spot_lits) else "np")
				break
		if got:
			spans[:] = [x for x in spans if not (a <= x[0] and x[1] <= got[1])] + [got]
			i = next((k for k in range(i, len(wl)) if wl[k][0] >= got[1]), len(wl))
		else:
			i += 1
	taken = lambda a, b: any(a < y and x < b for x, y, *_ in spans)
	for a, b, e in sorted(ops, key=lambda x: (x[0] - x[1], x[0])):
		same = [x for x in spans if x[0] <= a and re.fullmatch(r"(?:(?:is|are|a|an|the) )*", low[x[0]:a]) and b == x[1] and x[2] == "op" and e[0] not in [g[0] for g in x[3]]]
		if same:              # a cue inside a longer one: another reading of the same words
			same[0][3].append(e)
		elif not taken(a, b):
			spans.append((a, b, "op", [e], ""))
	ops = sorted((x for x in spans if x[2] == "op"), key=lambda x: x[0])
	for x, y in zip(ops, ops[1:]):        # the same operation named twice in a row ("apply the rule") is one
		if [e[0] for e in x[3]] == [e[0] for e in y[3]] and not re.search(r"\w", low[x[1]:y[0]].replace("the", "")):
			spans.remove(y)
	for a, b in wl:
		w = low[a:b].strip("'\"").removesuffix("'s")
		if taken(a, b):
			continue
		if w in CONN:
			spans.append((a, b, "c", w, ""))
		elif w in people or w in things:
			spans.append((a, b, "v", w.capitalize() if w in people else w, "ent"))
		elif w not in NOISE and re.fullmatch(r"[a-z][a-z-]+", w):
			spans.append((a, b, "w", s[a:b].strip("'\"").removesuffix("'s"), ""))
	return sorted(spans, key=lambda x: x[0])


# ------------------------------------------------------------------ typed search
def apply(f, e, args):
	try:
		v = e[1](f, *args)
	except F.ERRS:
		return None
	return None if v is None else clean(v) if isinstance(v, float) else v


def fits(v, t):
	return kind(v) == t or isinstance(v, Y) and kind(getattr(v, "v", None)) == t


def unv(v):
	return getattr(v, "v", v) if isinstance(v, Y) else v


def parse_tokens(f, toks, hist, ctx):
	"""Chart over the tokens: C[i][j] maps (kind, value) to (cost, value), the cheapest plan covering tokens i..j-1."""
	n = len(toks)
	C = [[{} for _ in range(n + 1)] for _ in range(n + 1)]
	cell = lambda i, j: list(C[i][j].values())

	def add(i, j, v, c):
		key = (kind(v), repr(v))
		if key[0] and (key not in C[i][j] or C[i][j][key][0] > c):
			C[i][j][key] = (c, v)

	def imp(t):         # implicit argument: the running value, then values spotted elsewhere, nearest first
		h, x = [v for v in reversed(hist) if fits(v, t)][:2], [v for v in ctx if kind(v) == t][:2]
		return [(COST["imp"] + COST["ref"] * r, v) for r, v in enumerate(h)] + [(COST["ctx"] + COST["ref"] * r, v) for r, v in enumerate(x)]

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
			want = {"number": "n", "total": "n", "sum": "n", "figure": "n", "count": "n", "word": "w", "room": "w", "place": "w", "name": "w", "list": "l"}.get(p)
			for r, v in enumerate([sum(v) if kind(v) == "l" and p in ("sum", "total") else v for v in reversed(hist)][:4]):
				if want is None or fits(v, want):
					add(i, i + 1, unv(v), COST["ref"] * r)
		elif k == "op":
			for e in p:
				sig = e[0].split(":")[0]
				use(i, i + 1, e, [imp(t) for t in sig], .5 * (len(sig) > 1))
	skip = lambda q: toks[q][2] in "wcr"
	comma = lambda q: "," in f.cur[toks[q - 1][1]:toks[q][0]]
	for L in range(2, n + 1):
		for i in range(0, n - L + 1):
			j = i + L
			for c, v in cell(i + 1, j) if skip(i) else ():
				add(i, j, v, c + COST["skipref"] * (toks[i][2] == "r"))
			for c, v in cell(i, j - 1) if skip(j - 1) else ():
				add(i, j, v, c + COST["skipref"] * (toks[j - 1][2] == "r"))
			for k in range(i + 1, j):          # a month and day, or a date, with a year
				for c1, v1 in cell(i, k):
					for c2, v2 in cell(k, j):
						if kind(v1) in "md" and kind(v2) == "n" and 1900 < v2 < 2200:
							try:
								add(i, j, date(v2, *v1) if kind(v1) == "m" else date(v2, v1.month, v1.day), c1 + c2 + .1)
							except ValueError:
								pass
			fr = any(toks[q][2] == "c" and toks[q][3] == "from" for q in range(i, j))
			for o, (x, y) in ((i, (i + 1, j)), (j - 1, (i, j - 1))):      # operations at the edges: prefix and postfix
				for e in toks[o][3] if toks[o][2] == "op" else ():
					sig, side = e[0].split(":")[0], COST["side"] * (o == j - 1)
					if len(sig) == 1:
						late = COST["scope"] * (o == j - 1 and i > 0 and (comma(o) or j == n))     # a modifier at the end takes the whole phrase
						wide = o == i and (toks[y - 1][2] == "op" and y - x > 1) or o == i and any(toks[q][2] == "op" and any(len(g[0].split(":")[0]) == 2 for g in toks[q][3]) for q in range(x + 1, y - 1))
						use(i, j, e, [cell(x, y)], (side * (sig != "w") if o == i else late) + COST["scope"] * wide)
					elif len(sig) == 2:
						for m in range(x + 1, y):
							use(i, j, e, [cell(x, m), cell(m, y)], side, fr and o == i and sig == "nn")
						if o == i or sig[0] != sig[1]:
							use(i, j, e, [imp(sig[0]), cell(x, y)], .2 * (o != i))
						if o != i or sig[0] != sig[1]:
							use(i, j, e, [cell(x, y), imp(sig[1])], .2 * (o != i))
			for k in range(i + 1, j - 1):        # binary operations inside: infix
				for e in toks[k][3] if toks[k][2] == "op" else ():
					if len(e[0].split(":")[0]) == 2:
						use(i, j, e, [cell(i, k), cell(k + 1, j)], COST["scope"] * (i > 0 and comma(k)))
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
			bare = not any(t[2] == "op" or t[2] == "v" and t[4] in ("np", "comp") for t in seg) and any(t[2] == "v" for t in seg)
			for (k, _), (c, v) in sorted(C[0][j].items(), key=lambda x: x[1][0])[:3]:
				c += COST["piece"] * (n > 0 and not (j == 1 and seg[0][2] == "r")) + COST["lit"] * bare * (qt is not None or n > 0 or j < len(toks) or f.asked or not f.start) + COST["qtype"] * (n == 0 and qt is not None and k != qt)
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
	s = clean_clause(cl).strip().rstrip("?.!")
	if ":" in s and not asks_for(s.rsplit(":", 1)[0]):
		s = s.rsplit(":", 1)[1].strip()     # a preamble that asks for nothing
	lits = []
	f.spot_lits, f.npc, f.asked, f.cur = lits, getattr(f, "npc", {}), "?" in cl, s
	f.start = re.match(r"\W*(?:(?:ok|okay|so|now|then|and|first)\W+)*(?:take|start with|begin with|use|the word|the number|think of)\b", s, re.I)
	s = s.strip().rstrip("?.!")
	low = re.sub(asks.FRAME, "", s.lower())
	qt = next((t for p, t in QTYPE if re.match(r"\W*(?:so |and |okay |um |like )*(?:" + p + r")\b", low)), None)
	for f.strict in (1, 0):                 # tool fields by name first, by word neighbours only if that fails
		toks = tokens(f, s, text)
		toks = [t for t in toks if t[2] != "c" or t[3] == "from"]
		wop = [k for k, t in enumerate(toks) if t[2] == "op" and any("w" in e[0].split(":")[0] for e in t[3])]
		toks = [t for k, t in enumerate(toks) if t[2] != "w" or any(abs(k - q) == 1 for q in wop)]
		if len(toks) > 16:
			raise F.Fail("too long")
		if [kind(t[3]) if t[2] == "v" else t[2] for t in toks if t[2] in ("v", "r", "op")] == ["o"]:
			return []                  # options given on their own ("choose from a, b and c"): read later as context
		plans = [] if not any(t[2] in ("op", "v", "r") for t in toks) else [p for p in pieces(f, toks, f.hist, list(ctx), qt) if p[1] and p[0] < COST["max"]]
		if plans:
			break
	f.strict = 0
	head = re.search(r"\b(?:which|what) ([a-z]+)", s.lower())
	if plans and head and head.group(1) not in NOISE | {"day", "room"} and all(t[2] == "r" for t in toks):
		plans = []                   # "which warehouse is it?": not a reference to the last answer
	if not plans and f.tool and qt != "y" and (f.asked or head):     # a question about a tool result, by field name or word neighbours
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
	v0 = max(near, key=len)            # plans that agree on the answer: report the one that says most
	out = []
	for v in v0:
		if isinstance(v, Y):
			out.append((getattr(v, "v", None), False, str(v)))
		else:
			out.append((v, True, None))
	return out


def context_values(text):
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
	for m in re.finditer(r"(?:are|is|were|:|list|options?|choices?|between|from|these)\s*:?\s+((?:'?[a-z-]+'?,\s*){1,5}'?[a-z-]+'?(?:,?\s+(?:and|or)\s+'?[a-z-]+'?|(?=\s*[.?!]|$)))", text):
		out.append([x.strip("'") for x in re.split(r",\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+", m.group(1))])
	return out[::-1]
