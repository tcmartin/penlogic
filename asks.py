"""Message-level mechanisms for multi-skill requests.

- story(s): is a sentence a story event (any case, with or without "Later,")?
- puzzle(text): solve a truth-teller puzzle. Claims are read verb-agnostically: "<name> <verb>s
  [us] [that] <proposition>", where the proposition is written in a small normal form (T/F).
- pq(phrase): answer a puzzle question or noun phrase from the solved puzzle.
- filler(clause): a clause that failed to parse and asks for nothing is skipped.
"""
import re

STOPN = {"everyone", "everybody", "each", "some", "who", "which", "how", "the", "one", "it", "they", "he", "she",
		 "nobody", "all", "both", "and", "of", "them", "people", "person", "that", "this", "is", "are", "exactly",
		 "either", "neither", "here", "below", "rest", "or", "always", "knights", "knaves", "island", "only", "so", "then", "t", "f", "ts", "fs", "at", "in", "on", "when",
		 "after", "before", "during", "now", "today", "read", "setup", "cheers", "context", "note", "i", "we", "you", "my"}


def tf(s):
	"""Rewrite truth/lie wording into T and F tokens; sets of people become TS and FS."""
	s = re.sub(r"(?<=[a-z]) ?(?:&|\+|/) ?(?=[a-z])", " and ", s.lower())
	s = re.sub(r",? \(?(?:for the record|by the way|btw|we know that much|incidentally|mind you|given)\)?,?(?=[ .,]|$)|,? both (?:honest|truthful|truth[- ]?tellers) or both (?:liars|lying|dishonest)", "", s)
	s = re.sub(r"\b(?:i (?:happen to |also )?know(?: that)?|we know(?: that)?|note that|remember that|you know) ", "", s)
	s = " " + re.sub(r"\bis it (?:true|the case) that |'s (?=(?:an? |always )?(?:liar|honest|truth|lying|knight|knave|dishonest|telling))", " is ", s.lower()).replace(" r ", " are ") + " "
	R = [(r"\b(?:is|are|am|be|was|were) (?:(both|all) )?(?:an? )?(?:honest|truthful|truth[- ]?tellers?|knights?)\b", r" \1 t "),
		 (r"\b(?:is|are|am|be|was|were) (?:(both|all) )?(?:an? )?(?:liars?|lying|knaves?|dishonest)\b", r" \1 f "),
		 (r"\b(?:(?:honest|truthful) (?:people|ones|persons)|truth[- ]?tellers|knights|people who (?:always )?tell the truth|ones who tell the truth)\b", " ts "),
		 (r"\b(?:liars|knaves|people who (?:always )?lie|dishonest (?:people|ones)|ones who lie)\b", " fs "),
		 (r"\b(?:(?:is|are|am) )?(?:always )?(?:tells?|telling) (?:the )?truth\b", " t "),
		 (r"\b(?:always )?(?:lies|lie|lying)\b", " f "),
		 (r"\b(?:the |only )+(?:honest (?:one|person)|truth[- ]?teller|knight|truthful one)\b", " the t one "),
		 (r"\b(?:the |only )+(?:liar|knave|dishonest one)\b", " the f one "),
		 (r"\b(?:honest|truthful|an? truth[- ]?teller|an? knight)\b", " t "), (r"\b(?:an? liar|an? knave|dishonest)\b", " f ")]
	for p, r in R:
		s = re.sub(p, r, s)
	return re.sub(r"\b(?:always|consistently) (?=[tf]\b)", "", re.sub(r"\s+", " ", s)).replace(" 's", "'s").strip()


N = r"([a-z]+)"
PROPS = [
	(r"exactly one of N and N (T|F)", lambda v, a, b, t: (v[a] == t) + (v[b] == t) == 1),
	(r"(?:both )?N and N (?:are )?(?:both )?(T|F)", lambda v, a, b, t: v[a] == t and v[b] == t),
	(r"neither N nor N (?:is )?(T|F)", lambda v, a, b, t: v[a] != t and v[b] != t),
	(r"at least one of N and N (T|F)", lambda v, a, b, t: v[a] == t or v[b] == t),
	(r"N(?:,| and) N (?:are )?(?:the same|of the same|same) (?:kind|type)", lambda v, a, b: v[a] == v[b]),
	(r"N and N are (?:different|not the same|of different) (?:kinds?|types?)", lambda v, a, b: v[a] != v[b]),
	(r"N (T|F)", lambda v, a, t: v[a] == t),
]
PROPS = [(re.compile(p.replace("N", N).replace("(T|F)", "(t|f)")), f) for p, f in PROPS]


def prop(s):
	"""A proposition as (function, names, truth) or None."""
	for p, f in PROPS:
		m = p.fullmatch(s)
		if m:
			g = list(m.groups())
			if any(x in STOPN for x in g if x not in ("t", "f")):
				return None
			args = [x == "t" if x in ("t", "f") else x for x in g]
			return f, [x for x in g if x not in ("t", "f")], args
	return None


def claim(sent):
	"""A claim ("x says p", "x has stated that p", "according to x, p") or a fact ("x t") in T/F form,
    as (constraint, names, is_fact), or None. The speech verb can be any of the first few words."""
	sent = re.sub(r"^(?:(?:and|but|also|then|so|finally|meanwhile|however|plus|while|whereas)\b,?\s*)+", "", sent.strip(" ,.!?;"))
	if ":" in sent:
		return claim(sent.rsplit(":", 1)[1])
	sent = re.sub(r"^according to ([a-z]+),? ", r"\1 says ", sent)
	sp = sent.split(" ", 1)[0]
	for m in re.finditer(r"(?<= )(?:(?:tells?|told) (?:us|me|you)|\w+s|\w+ed|said|say|claim|insist|swore|goes)(?: that)? ", sent):
		if sent[:m.start()].count(" ") > 5 or sp in STOPN or re.search(r"[,;]", sent[:m.start()]):
			break
		w = re.sub(r"\b(?:her|him|he|she|herself|himself)\b", sp, sent[m.end():]).split()
		p = None
		for k in range(len(w), 1, -1):      # the longest proposition; the rest must be chatter or the next claim
			p = prop(" ".join(w[:k]))
			if p and (k == len(w) or claim(" ".join(w[k:])) or not re.search(r"\b(?:t|f|ts|fs)\b", " ".join(w[k:]))):
				break
			p = None
		if p:
			f, ns, args = p
			neg = m.group(0).split()[0] in ("denies", "doubts")
			return (lambda v, sp=sp: v[sp] == (f(v, *args) != neg)), [sp, *ns], False
	m = re.fullmatch(r"([a-z]+) (t|f)((?: [a-z']+){0,4})", sent)
	if m and m.group(1) not in STOPN and not re.search(r"\b(?:t|f|ts|fs)\b", m.group(3)):
		return (lambda v, a=m.group(1), t=m.group(2) == "t": v[a] == t), [m.group(1)], True


def puzzle(text, me="Me", tool=None):
	"""Return the unique assignment {name: honest} or None."""
	text = re.sub(r"\bI\b", me, re.sub(r"\bI(?:'m| am)\b", me + " is", text))
	cons, names, said = [], set(), set()

	def take(sent):
		c = claim(sent)
		if c:
			cons.append(c[0])
			names.update(c[1])
			said.update(c[1] if c[2] else ())
		return c

	for sent in re.split(r"(?<=[.?!;\n])\s*|:\s+|\s+(?=(?:(?:okay|ok|so|and|um|like)\s+)*(?:who'?s|what'?s|which|how many|where)\b)", text):
		if sent.rstrip().endswith("?"):
			continue
		sent = tf(sent)
		whole = take(sent)
		for piece in ([] if whole else re.split(r",\s*|\s+(?:and|but|while|whereas)\s+", sent)) + [sent[m.start():] for m in re.finditer(r"(?<= )(?!(?:tells?|says?|claims?|insists?|states?|told|reckons?|thinks?|swore|goes)\b)[a-z]{3,} (?=(?!(?:us|is|was|has|this|his|its|as|yes)\b)\w+s |said |swore |goes )", sent)]:
			take(piece)
	for k, v in (tool or {}).items():
		if k.lower() in ("honest", "truthful", "truth_teller", "truthteller", "liar", "dishonest") and isinstance(v, str):
			cons.append(lambda d, a=v.lower(), t=k.lower() not in ("liar", "dishonest"): d[a] == t)
			names.add(v.lower())
	if me.lower() in names - said:
		cons.append(lambda v: v[me.lower()])      # the person typing is taken at their word
	if not cons or len(names) > 12:
		return None
	names = sorted(names)
	sols = []
	for bits in range(1 << len(names)):
		val = {n: bool(bits >> i & 1) for i, n in enumerate(names)}
		if all(c(val) for c in cons):
			sols.append(val)
			if len(sols) > 1:
				return None
	return {k.capitalize(): v for k, v in sols[0].items()} if sols else None


def pq(phrase, sol, me="Me"):
	"""Answer a puzzle question or noun phrase, or None."""
	if not sol:
		return None
	s = tf(phrase).replace(" in the puzzle", "").replace(" here", "").replace(" there", "")
	m = re.fullmatch(r"(?:how many|how much|count|the number of|number of)(?: the)?(?: of (them|.+?))?(?: people| persons)?(?: are| is)?(?: (?:all|both))? (t|f|ts|fs)(?: are| is)?", s)
	if m:
		want = m.group(2).startswith("t")
		grp = sol if m.group(1) in (None, "them", "us") or m.group(1).startswith("the ") else [n.strip().capitalize() for n in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1))]
		if any(g not in sol for g in grp):
			return None
		return sum(sol[g] == want for g in grp)
	m = re.fullmatch(r"(?:the )?(?:name of )?(?:(?:who|whoever|which|the (?:only )?(?:one|person) who)(?: one| person)?(?: of them| of the \w+)?(?: is)?(?: the only one)?(?: the)?|the(?: only)?) (t|f)(?: one)?(?:'s name)?", s)
	if m:
		want = m.group(1) == "t"
		who = [n for n, t in sol.items() if t == want]
		return who[0] if len(who) == 1 else None
	m = re.fullmatch(r"(?:is|does|do|am) ([a-z]+) (?:really )?(t|f)", s)
	who = me if m and m.group(1) == "i" else m and m.group(1).capitalize()
	if who in sol:
		return "yes" if sol[who] == (m.group(2) == "t") else "no"
	return None


STORY = re.compile(r"(?:(?:after that|afterwards|later|then|next|meanwhile|finally)[,:\s]+)?(?!(?:i|we|you|it|this|that|my|he|she|they|there|here|was|were|is|are|had|has|have|been|be|just|also|and|but|so|who)\b)"
				   r"[A-Za-z][a-z]+(?: and [A-Za-z][a-z]+)? (?:went|ran|moved|travelled|traveled|journeyed|walked|headed|got|took|grabbed|picked|dropped|"
				   r"discarded|put|left|gave|handed|passed|received|came|returned|(?!(?:end|need|want|start|ask|tri|us|lik|lov|hat|wonder|count|add|decid)ed\b)\w+ed)(?: back| up| down)? (?:(?:to|into|in) )?(?:the )?[a-z]+(?: to (?:the )?[a-z]+)?", re.I)


def event(s):
	"""Map an unfamiliar event verb onto one the story reasoner knows, through word neighbours; if
    none fits, mark the line so story questions are refused rather than answered from a gap."""
	import json, pathlib
	known = json.loads((pathlib.Path(__file__).parent / "verbs.json").read_text())
	w = s.split()
	i = 0
	while i < len(w) and re.fullmatch(r"(?:after|that|later|then|next|afterwards|meanwhile|finally|so)[,:]?", w[i].lower()):
		i += 1
	i += 3 if i + 2 < len(w) and w[i + 1] == "and" else 1      # the subject: one name, or "X and Y"
	if i >= len(w) or w[i].lower() in known or i + 1 < len(w) and w[i + 1].lower() in ("to", "into", "back", "up", "down"):
		return s
	from pipeline import neighbors
	v = w[i].lower()
	ns = neighbors().get(v) or neighbors().get(re.sub(r"(\w)\1?e?d$", r"\1", v), [])      # snatched -> snatch, snagged -> snag
	cls = dict.fromkeys("grab take get seize steal catch collect pick".split(), "took") | dict.fromkeys("drop discard abandon throw".split(), "dropped") | dict.fromkeys("walk move go run travel wander hike roam".split(), "went") | dict.fromkeys("give hand pass".split(), "gave")
	w[i] = next((n for n in ns if n in known), None) or next((cls[n] for n in ns if n in cls), "UNKNOWN")
	return " ".join(w)


def events(s):
	"""Story events in a run-on sentence (cut at commas and connectives; a piece with no subject takes
    the last one), and the rest of the sentence."""
	if story(s):
		return [s], ""
	ev, keep, subj, verb = [], [], None, None
	b = [0] + [x for m in re.finditer(r"[,;:]|\b(?:and then|and|then|so|okay|um|like|after that|afterwards|later|next|meanwhile)\b", s, re.I) for x in m.span()] + [len(s)]
	for i, j in zip(b[::2], b[1::2]):
		p = re.sub(r"^(?:(?:after that|later|next|finally|also)\s+)+|\s+(?:there|too|as well|now)?[.!]*$", "", s[i:j].strip(), flags=re.I)
		if subj and re.fullmatch(r"(?:the )?\w+", p) and verb:
			p = f"{verb} {p}"
		k = re.search(r"\b\w+ (?:\w+ed|went|came|ran|got|took|put|left|gave)\b", p)
		p = p[k.start():] if k and not story(p) and story(p[k.start():]) and filler(p[:k.start()]) and not re.search(r"(?i)\b(?:where|what|which|who|how|whether)\b", p[:k.start()]) else subj + " " + p if subj and not story(p) and story(subj + " " + p) else p
		p = re.sub(r"\b(?:made it|got|arrived|ended up)(?: back)? (?:to|at|in|into)\b", "went to", p)
		p = re.sub(r"\b(\w+ed|went|came|ran)(?: (?:out|down|up|over|off|back|in|on|across))+ (to|into|onto|on)\b", lambda m: m.group(1) + " " + m.group(2).replace("onto", "to").replace("on", "to"), p)
		p = re.sub(r"\b(picked|put) (the \w+) (up|down)\b", r"\1 \3 \2", p)
		p = re.sub(r"\b(gave|handed|passed) (?!the\b)(\w+) (the \w+)", r"\1 \3 to \2", p)
		p = re.sub(r"\bleft (the \w+) (?:on|in|at) the \w+", r"dropped \1", re.sub(r"\bleft for\b", "went to", p))
		if p and story(p):
			ev.append(p)
			subj, verb = p.split()[0], (re.match(r"\w+ (\w+(?: up)?)", p) or [0, 0])[1]
		else:
			keep.append((i, b[b.index(j) + 1] if j < len(s) else j))
	rest = " ".join(s[i:j] for i, j in keep) if ev else s
	return ev, rest if re.search(r"\w", re.sub(r"\b(?:and|then|so|okay|ok|um|like|after that)\b|\W", "", rest, flags=re.I)) else ""


def story(s):
	s = s.strip()
	return not s.endswith("?") and bool(STORY.fullmatch(s.rstrip(".!")))


OPV = (r"(?:what|whats|how|which|who|whose|where|when|is|are|does|do|did|take|start|begin|count|add|subtract|multiply|divide|times|write|spell|give|"
	   r"find|pick|choose|select|work|compute|calculate|use|apply|double|triple|halve|square|cube|reverse|flip|say|tell|think|name|"
	   r"sum|total|convert|put|turn|check|determine|figure|get|report|state|show me|list|then|now|next|and|also|plus|minus)\b")
ANCHOR = OPV.replace("is|are|does|do|did|", "").replace("|then|now|next|and|also|plus|minus", "")
TOPIC = re.compile(r"[\d\[]|(?<!\w)['\"‘“][\w -]+['\"’”](?!\w)|\b(?:synonyms?|opposite|antonym|plural|past tense|means?|meaning|letters?|vowels?|consonants|digits?|sum|total|product|"
				   r"difference|output|rule|days|weekday|date|birthday|age|liars?|truth|honest|carrying|holding|room|backwards|"
				   r"reverse|capitals?|even|odd|prime|multiple|divisible|squared|cubed|halved|doubled|plus|minus|times)\b", re.I)


FRAME = (r"^[^\w'\"‘“]*(?:(?:\(?\d\)|ok(?:ay)?|so|well|hi|hey|hello|yo|alright|right|um|oh|sorry|please|thanks?|cool|great|nice|perfect|good(?: day| morning)?|long day|got it|q|quick (?:q|one)|and|also|next|now|then|"
		 r"(?:and )?one more(?: thing)?|two questions|(?:please )?answer both|(?:use |using )?(?:the )?same rule|take your time|"
		 r"(?:compute|answer|solve|do|consider|try) (?:the following|this|these))\b[\s,!.:]*)+")


OPWORDS = r"\b(?:backwards?|reversed?|reverse|capitals?|caps|uppercase|words?|letters?|vowels?|digits?|squared|cubed|doubled|halved|even|odd|plus|minus|times)\b"


def filler(cl):
	"""A clause we could not parse that asks for nothing: greetings, framing, format requests,
    or a statement about the user (already remembered)."""
	if any(re.search(p, cl, re.I) for p, k in MEM if k in ("age", "fav", "work", "home", "origin")):
		return True
	s = re.sub(r"\b(?:just|only) (?:the |a )?(?:number|answer|word|digits?|name)\b.*|\bshow (?:your|the) (?:work|reasoning|steps)\b.*|\(?\b\d\)|\bq\d\b|\bsame rule\b", "", cl.strip(), flags=re.I)
	s = re.sub(FRAME, "", s, flags=re.I)
	if not s.strip(" .!?"):
		return True
	if TOPIC.search(s):
		return False
	if s.rstrip().endswith("?"):
		return bool(re.match(r"\W*(?:can|could|would|will|do|are|ready|got|right|make sense|ok)\b", s, re.I)) and not re.match(r"\W*(?:can|could|would) you (?:tell|give|say|count|work|find|spell|write)", s, re.I)
	return not re.match(r"\W*" + OPV, s, re.I)


PAIR = re.compile(r"\[([-\d,\s]*)\]\s*(?:->|→|=>|⇒|:|\b(?:becomes|turns into|gives|maps to|goes to|yields|is turned into|is mapped to|produces|outputs|returns|became|turned into|gave)\b)\s*\[([-\d,\s]*)\]")
ASK = r"\W*(?:what|how|which|who|where|when|is|are|does|do|can|could|would|tell|count|take|start|begin|add|subtract|multiply|divide|write|spell|give|find|pick|choose|work|compute|calculate|use|apply|double|halve|square|reverse|say|let|please|i'?d like|i want|i need)\b"


def sentences(text):
	return [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n+", text) if s.strip()]


def context(s):
	"""What kind of setup sentence this is, or None if it may be a request."""
	if story(s):
		return "story"
	if PAIR.search(s) and not re.search(r"\?|\b(?:what|how|which)\b", PAIR.sub("", s), re.I):
		return "demo"
	if s.rstrip().endswith("?") or re.match(ASK, s, re.I) or re.search(r":\s*" + ASK + r"|\b(?:take|add|subtract|multiply|divide|write|spell|count|what|how|which|start with|begin with|work out|pick|give|find|name)\b", s, re.I):
		return None
	t = tf(s)
	if any(claim(x) for x in [t] + re.split(r",\s*|\s+(?:and|but|while|whereas)\s+|:\s*", t)) or re.search(r"\bts?\b.*\b(?:or|and)\b.*\bfs?\b|\bfs?\b.*\b(?:or|and)\b.*\bts?\b", t):
		return "puzzle"      # a claim, a fact, or a preamble naming both kinds; "the truth-teller" is a request
	if re.match(r"\W*(?:(?:actually|oh|also|and|so|well|okay|ok|anyway|these days|for work|for context|btw),?\s+)*(?:i|my|i'm|i've|i'd|i was|fave|fav|favou?rite)\b", s, re.I) and not __import__("spot").asks_for(s):
		return "memory"
	return None


def cross(messages, state, text, flow, EVENT, FACTS, depth=0):
	"""Answer a multi-skill request with the value grammar; None if any part is not understood."""
	import json
	users = [m.get("content") for m in messages if m.get("role") == "user" and isinstance(m.get("content"), str)]
	users = [spell(u, "\n".join(users)) for u in users]
	text = users[-1] if users else text
	if re.search(r"(?i)\b(?:wait,? no|no,? wait|no,? sorry|sorry,? no|i mean)\b", "\n".join(users)):
		return None             # a spoken self-repair we cannot apply: refuse rather than guess
	story_, demos = [], []
	for u in users:
		for s in sentences(u):
			story_ += [re.sub(r"^\w", lambda c: c.group(0).upper(), event(e)).rstrip(".") + "." for e in events(s)[0]]
		demos += [(tuple(int(x) for x in re.findall(r"-?\d+", a)), tuple(int(x) for x in re.findall(r"-?\d+", b))) for a, b in PAIR.findall(u)]
	tool = None
	for m in reversed(messages):
		if m.get("role") == "tool":
			try:
				d = json.loads(m.get("content") or "{}")
				tool = d if isinstance(d, dict) else None
			except (ValueError, TypeError):
				pass
			break
	for m in reversed(messages):
		tc = m.get("tool_calls") or []
		if tc:
			state["last_tool"] = tc[0].get("function", {}).get("name", "")
			break
	# values from the previous user turn, so "it" can refer back across turns
	prev, flow.LAST_VALUES[:] = [], []
	idx = [i for i, m in enumerate(messages) if m.get("role") == "user"]
	if len(idx) > 1 and depth < 6:
		cross(messages[:idx[-2] + 1], {"facts": dict(state.get("facts", {}))}, users[-2], flow, EVENT, FACTS, depth + 1)
		prev = list(flow.LAST_VALUES)
		said = [m.get("content") or "" for m in messages[idx[-2] + 1:] if m.get("role") == "assistant" and m.get("content")]
		if not prev and said and not re.search(r"can't|cannot|haven't|^Got it", said[-1]):
			n = re.findall(r"-?\d+(?:\.\d+)?", said[-1])
			w = re.findall(r"[A-Za-z]+", said[-1])
			prev = [float(n[-1]) if "." in n[-1] else int(n[-1])] if n else w[-1:]
	keep = [r for r in (events(s)[1] for s in sentences(text)) if r and not context(r)]
	if not keep:
		return None
	names = {w for s in story_ for w in re.findall(r"\b[A-Z][a-z]+\b", s)}
	try:
		flow.LAST_VALUES[:] = []
		out = flow.run(canon_memory(spell(" ".join(keep), "\n".join(users))), state, story_, tool, demos or None, "\n".join(users), EVENT, FACTS, prev, names)
	except Exception:
		return None
	req = " ".join(keep)
	want = max(len(re.findall(r"\(?\b\d\)", req)), 2 * bool(re.search(r"\b(?:two questions|answer both|one more)\b", req, re.I)))
	if out and flow.LAST_PARTS[0] < want:
		return None             # fewer answers than questions asked: refuse rather than answer in part
	return out


# ------------------------------------------------------------------ memory: statements about the user
NUM = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def wnum(s):
	"""'42', 'forty-two', 'eighty two' -> int, else None."""
	s = s.strip().lower().replace("-", " ")
	if s.isdigit():
		return int(s)
	n = 0
	for w in s.split():
		if w in NUM:
			n += NUM.index(w)
		elif w in TENS:
			n += 20 + 10 * TENS.index(w)
		else:
			return None
	return n if s else None


def kind(k):
	return {"colour": "color", "favroite": "favorite"}.get(k, k)


W = r"([A-Za-z][\w'-]*(?-i: [A-Z][\w'-]*)*)"
D = r"((?:the )?\d{1,2}(?:st|nd|rd|th)?(?: of)? \w+|\w+ \d{1,2}(?:st|nd|rd|th)?)"
A = r"(\d{1,3}|[a-z]+(?:[ -][a-z]+)?)"
MEM = [(r"\b(?:i (?:currently |now )?live in|i'?m based in|home for me is|i'?m living in) " + W, "home"),
	   (r"\b(?:i grew up in|i was raised in|i'?m (?:originally )?from|i come from|i was born in) " + W, "origin"),
	   (r"\b(?:my birthday(?:'s| is)(?: on)?|i was born on) " + D, "birthday"),
	   (r"\b(?:my age is|i just turned|i'?m|i am|i turned) (?:actually |in fact |now )?" + A + r"(?: years old| years of age)?(?=\s*(?:[,.!]|$|for context|now|today|and\b))", "age"),
	   (r"\b(?:my name is|call me|the name'?s|i'?m called) ([A-Za-z][\w'-]+)|^\W*([A-Z][a-z]+) here\W*$|^\W*name\s*:\s*([A-Za-z]+)", "name"),
	   (r"^\W*(?:home|city)\s*:\s*([A-Za-z]+)", "home"), (r"^\W*(?:me|age)\s*:\s*(\d{1,3})\b", "age"), (r"^\W*(?:bday|birthday)\s*:?\s*" + D, "birthday"),
	   (r"\b(?:i work as|i'?m) (?:an? )?([a-z]+)(?: by trade| by profession)|\bfor work,? i'?m (?:an? )?([a-z]+)|\bi'?m an? ([a-z]+(?:er|or|ist|ian|ant|ent|ic)|chef|pilot|nurse|cook)\b(?! of)|\bi work as (?:an? )?([a-z]+)", "work"),
	   (r"(?:\bmy |^\W*)(?:favou?rite|fave|favroite|fav) (\w+)(?: of mine)?(?: is|:) (?:the |a |an )?['\"]?([\w-]+)", "fav"),
	   (r"\bi (?:could eat|love|adore|like|enjoy) (?:the )?(?:\w+ )?['\"]?([\w-]+)['\"]?(?: every day)?, it'?s my (?:favou?rite|favroite|fave) (\w+)", "fav2"),
	   (r"\bi (?:love|like) the (colou?r|word|animal|food|number) ['\"]?([\w-]+)['\"]? more than any other|\bi'?ve always (?:liked|loved) the (word|colou?r|animal|food) ['\"]?([\w-]+)", "fav"),
	   (r"\bi (?:really |just |absolutely )?(like|love|enjoy|hate|dislike|adore|detest|loathe|can'?t stand|cannot stand|don'?t like)(?: the (?:word|colou?r))? ['\"]?([\w'-]+(?: [\w'-]+)?)['\"]?(?=\s*[.,!]|$)|\bi'?m (?:really )?(into) ([\w-]+)", "taste")]


def remember(state, text):
	f = state.setdefault("facts", {})
	for s in sentences(text):
		if s.endswith("?"):
			continue
		for pat, key in MEM:
			for m in re.finditer(pat, s, re.I):
				g = [x for x in m.groups() if x]
				if key in ("name", "home", "origin") and not (g[0][0].isupper() or text.islower()):
					continue
				if key == "age":
					n = wnum(g[0])
					if n is not None and 0 < n < 130:
						f["age"] = f"{n} years old"
				elif key == "fav":
					f.setdefault("favorite", {})[kind(g[0].lower())] = g[1]
				elif key == "fav2":
					f.setdefault("favorite", {})[kind(g[1].lower())] = g[0]
				elif key == "taste":
					v = {"into": "like", "can't stand": "hate", "cant stand": "hate"}.get(g[0].lower(), g[0].lower())
					f.setdefault("taste", []).append((v, g[1]))
				elif key == "name" and g[0].lower() in ("not", "sorry", "back"):
					continue
				else:
					f[key] = re.sub(r"\s+(?:originally|now|these days|currently|btw)$", "", g[0].strip(), flags=re.I)
		m = re.fullmatch(r"\W*(?:hi|hello|hey)?[,\s]*i'?m ([a-z]+)\W*", s, re.I)
		if m and m.group(1).lower() not in words_known():
			f["name"] = m.group(1).capitalize()
	return []


def words_known():
	from pipeline import neighbors
	return neighbors()


MEMQ = [(r"\b(?:what did i say )?(?:the |my |which )?(\w+) (?:do |that )?i (?:said i )?(?:like|love|prefer|enjoy)(?: (?:the )?(?:best|most))\b|\b(?:the )?(\w+) i said i like best\b", r"my favorite \1\2"),
		(r"\bwhich (\w+) do i like (?:the )?(?:best|most)\b", r"what is my favorite \1"),
		(r"\b(?:my )?(?:favou?rite|fave|favroite) (colou?r|word|animal|food|number)\b", r"favorite \1"),
		(r"\bfavorite colour\b", "favorite color"),
		(r"\bwhat (?:did|do) i (?:say|tell you) (?:that )?i (like|love|enjoy|hate|dislike|can'?t stand|cannot stand)\b", r"what is the thing i \1"),
		(r"\b(?:the )?(\w+) i (?:said|told you) i (like|love|enjoy|hate|dislike|can'?t stand)\b", r"the \1 i \2"),
		(r"\bwhat do i do for (?:a )?(?:living|work)\b|\bmy (?:line of work|profession|occupation|job)\b", "my job"),
		(r"\bwhat did i say my name (?:was|is)\b|\bdo you (?:remember|know|recall) my name\b", "what is my name"),
		(r"\bwhat i (like|love|enjoy|hate|dislike|can'?t stand)\b", r"the thing i \1"),
		(r"\bhow old am i\b", "my age"), (r"\bwhat number of\b", "how many"), (r"\bcharacters\b", "letters"), (r"\bsum of (?:the |its )?digits\b", "digit sum"),
		(r"\bhow many (?:things|objects|items) (?:does )?(\w+) (?:has|have|holds?|is holding|carries|is carrying)\b", r"the number of things \1 is carrying"), (r"\b(?:where do i live|which (?:city|town|place) do i live in)\b", "where i live"),
		(r"\bwhere am i (?:originally )?from\b|\bwhere did i grow up\b", "where i'm from"),
		(r"\bmy age in years\b", "my age")]


def canon_memory(s):
	for p, r in MEMQ:
		s = re.sub(p, r, s, flags=re.I)
	return re.sub(r"\b(?:my )?favorite\b", "my favorite", s).replace("my my ", "my ")


SKILLS = [r"synonym|\bmeans?\b|same as|closest in meaning|opposite|antonym|plural|past tense", r"\[", r"carrying|holding|\broom\b", r"\bmy (?:favou?rite|name|age|birthday|job)|\bi (?:said|like|love|hate)",
		  r"\bdays\b|weekday|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b \d|\d{4}-\d\d", r"truth|liars?\b|honest|knights?|knaves?",
		  r"\b(?:add|subtract|multiply|divide|plus|minus|times|sum|product|difference|even|odd|divisible|multiple|digit)", r"letters?\b|vowels?|backwards|capitals|in words|spell|caps\b"]


def many(text, skills=1):
	"""Does the message ask more than one thing, or one thing that needs several skills? Then a
    one-skill module must not answer it alone."""
	req = " ".join(x for x in sentences(text) if not context(x))
	n = req.count("?") + len(re.findall(r"\(\d\)|\b(?:two|three|both|one more)\b(?: questions?|:)?|\balso\b", req, re.I))
	return n > 1 or skills and sum(bool(re.search(p, req, re.I)) for p in SKILLS) > 1


# ------------------------------------------------------------------ spelling: map typos onto the grammar's own words
def vocab():
	if not hasattr(vocab, "v"):
		import pathlib
		src = "".join((pathlib.Path(__file__).parent / f).read_text() for f in ("flow.py", "asks.py", "spot.py"))
		vocab.v = {w for lit in re.findall(r'r"((?:[^"\\]|\\.)*)"', src) for w in re.findall(r"\b[a-z]{3,}\b", lit)} - {"teh", "favroite"}
	return vocab.v


def edits(w, ok):
	"""The unique known word one transposition away, else one deletion or insertion away."""
	for c in ({w[:i] + w[i + 1] + w[i] + w[i + 2:] for i in range(len(w) - 1)} & ok,
			  ({w[:i] + w[i + 1:] for i in range(len(w))} | {w[:i] + c + w[i:] for i in range(len(w) + 1) for c in "abcdefghijklmnopqrstuvwxyz"}) & ok if len(w) > 3 else ()):
		if c:
			return c.pop() if len(c) == 1 else None


import json, pathlib
WORDS = json.loads((pathlib.Path(__file__).parent / "learned_words.json").read_text())     # learned rewrites (learn_words.py)


def spell(text, full=""):
	if WORDS:
		text = re.sub(r"(?i)(?<![\w'])(?<!letter )(?:" + "|".join(sorted(map(re.escape, WORDS), key=len)[::-1]) + r")(?![\w'])", lambda m: WORDS[m.group(0).lower()], text)
	text = re.sub(r"\bhow much (?=[a-z]{3,}s\b|[a-z]'s\b)", "how many ", re.sub(r"(?<!letter )\br\b(?![')])", "are", re.sub(r"(?<!letter )\bu\b(?=\s+[a-z])", "you", re.sub(r"\bwhats\b", "what is", re.sub(r"\bim\b", "i'm", text, flags=re.I), flags=re.I))), flags=re.I)
	v, known = vocab(), words_known()

	def fix(m):
		w = m.group(0)
		lw = w.lower()
		if lw in v or lw in known or len(w) < 3 or len(re.findall(r"\b" + lw + r"\b", (full or text).lower())) > 1:
			return w
		c = edits(lw, set(re.findall(r"[a-z]+", OPV)) | {"please"} if w[0].isupper() else v)
		if not c and w.islower():           # otherwise a swapped pair of letters in any known word or a word used elsewhere
			c = [x for x in {lw[:i] + lw[i + 1] + lw[i] + lw[i + 2:] for i in range(len(lw) - 1)} if x in known or re.search(r"\b" + x + r"\b", full.lower())]
			c = c[0] if len(c) == 1 else None
		return w if not c else c.capitalize() if w[0].isupper() else c
	return re.sub(r"[A-Za-z]{3,}", fix, text)
