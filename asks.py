import re

from pipeline import TAB
S = dict(TAB["S"])
STOPN = set(TAB["STOPN"][0][0].split())


def tf(s):
	s = re.sub(S["Q169"], " and ", s.lower())
	s = re.sub(S["Q168"], "", s).replace("never lie", "always tells the truth and never lie")
	s = re.sub(S["Q41"], "", s)
	s = re.sub(S["Q167"], "", s)
	s = " " + re.sub(S["Q40"], " is ", s.lower()).replace(" r ", " are ") + " "
	R = [(S["Q39"], r" \1 t "),
		 (S["Q38"], r" \1 f "),
		 (S["Q37"], " ts "),
		 (S["Q166"], " fs "),
		 (S["Q165"], " t "),
		 (S["Q164"], " f "),
		 (S["Q163"], " the t one "),
		 (S["Q162"], " the f one "),
		 (S["Q161"], " t "), (S["Q160"], " f ")]
	for p, r in R:
		s = re.sub(p, r, s)
	return re.sub(S["Q159"], "", re.sub(r"\s+", " ", s)).replace(" 's", "'s").strip()


N = r"([a-z]+)"
PROPS = [
	(S["Q158"], lambda v, a, b, t: (v[a] == t) + (v[b] == t) == 1),
	(S["Q157"], lambda v, a, b, t: v[a] == t and v[b] == t),
	(S["Q156"], lambda v, a, b, t: v[a] != t and v[b] != t),
	(S["Q155"], lambda v, a, b, t: v[a] == t or v[b] == t),
	(S["Q154"], lambda v, a, b: v[a] == v[b]),
	(S["Q153"], lambda v, a, b: v[a] != v[b]),
	(r"N (T|F)", lambda v, a, t: v[a] == t),
]
PROPS = [(re.compile(p.replace("N", N).replace("(T|F)", "(t|f)")), f) for p, f in PROPS]


def prop(s):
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
	sent = re.sub(S["Q152"], "", sent.strip(" ,.!?;"))
	if ":" in sent:
		return claim(sent.rsplit(":", 1)[1])
	sent = re.sub(r"^according to ([a-z]+),? ", r"\1 says ", sent)
	sp = sent.split(" ", 1)[0]
	for m in re.finditer(S["Q151"], sent):
		if sp in ("at", "in", "on", "during", "after", "yesterday", "today", "later", "earlier", "once"):
			sp = sent[:m.start()].split()[-1]
		if sent[:m.start()].count(" ") > 5 or sp in STOPN or re.search(r"[,;]", sent[:m.start()]):
			break
		w = re.sub(S["Q150"], sp, sent[m.end():]).split()
		p = None
		for k in range(len(w), 1, -1):
			p = prop(" ".join(w[:k]))
			if p and (k == len(w) or claim(" ".join(w[k:])) or not re.search(r"\b(?:t|f|ts|fs)\b", " ".join(w[k:]))):
				break
			p = None
		if p:
			f, ns, args = p
			neg = m.group(0).split()[0] in ("denies", "doubts")
			return (lambda v, sp=sp: v[sp] == (f(v, *args) != neg)), [sp, *ns], False
	m = re.fullmatch(S["Q149"], sent)
	if m and m.group(1) not in STOPN and not re.search(r"\b(?:t|f|ts|fs)\b", m.group(3)):
		return (lambda v, a=m.group(1), t=m.group(2) == "t": v[a] == t), [m.group(1)], True


def puzzle(text, me="Me", tool=None):
	text = re.sub(r"\bI\b", me, re.sub(r"\bI(?:'m| am)\b", me + " is", text))
	cons, names, said = [], set(), set()

	def take(sent):
		c = claim(sent)
		if c:
			cons.append(c[0])
			names.update(c[1])
			said.update(c[1] if c[2] else ())
		return c

	for sent in re.split(S["Q36"], text):
		if sent.rstrip().endswith("?"):
			continue
		sent = tf(sent)
		whole = take(sent)
		for piece in ([] if whole else re.split(S["Q148"], sent)) + [sent[m.start():] for m in re.finditer(S["Q35"], sent)]:
			take(piece)
	for k, v in (tool or {}).items():
		if k.lower() in ("honest", "truthful", "truth_teller", "truthteller", "liar", "dishonest") and isinstance(v, str):
			cons.append(lambda d, a=v.lower(), t=k.lower() not in ("liar", "dishonest"): d[a] == t)
			names.add(v.lower())
	if me.lower() in names - said:
		cons.append(lambda v: v[me.lower()])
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
	if not sol:
		return None
	s = tf(phrase).replace(" in the puzzle", "").replace(" here", "").replace(" there", "")
	m = re.fullmatch(S["Q34"], s)
	if m:
		want = m.group(2).startswith("t")
		grp = sol if m.group(1) in (None, "them", "us") or m.group(1).startswith("the ") else [n.strip().capitalize() for n in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1))]
		if any(g not in sol for g in grp):
			return None
		return sum(sol[g] == want for g in grp)
	m = re.fullmatch(S["Q33"], s)
	if m:
		want = m.group(1) == "t"
		who = [n for n, t in sol.items() if t == want]
		return who[0] if len(who) == 1 else None
	m = re.fullmatch(S["Q147"], s)
	who = me if m and m.group(1) == "i" else m and m.group(1).capitalize()
	if who in sol:
		return "yes" if sol[who] == (m.group(2) == "t") else "no"
	return None


STORY = re.compile(r"(?:(?:after that|afterwards|later|then|next|meanwhile|finally)[,:\s]+)?(?!(?:i|we|you|it|this|that|my|he|she|they|there|here|was|were|is|are|had|has|have|been|be|just|also|and|but|so|who)\b)"
				   r"[A-Za-z][a-z]+(?: and [A-Za-z][a-z]+)? (?:went|ran|moved|travelled|traveled|journeyed|walked|headed|got|took|grabbed|picked|dropped|"
				   r"discarded|put|left|gave|handed|passed|received|came|returned|(?!(?:end|need|want|start|ask|tri|us|lik|lov|hat|wonder|count|add|decid)ed\b)\w+ed)(?: back| up| down)? (?:(?:to|into|in) )?(?:the )?[a-z]+(?: to (?:the )?[a-z]+)?", re.I)


def event(s):
	import json, pathlib
	known = json.loads((pathlib.Path(__file__).parent / "verbs.json").read_text())
	w = s.split()
	i = 0
	while i < len(w) and re.fullmatch(S["Q146"], w[i].lower()):
		i += 1
	i += 3 if i + 2 < len(w) and w[i + 1] == "and" else 1
	if i >= len(w) or w[i].lower() in known or i + 1 < len(w) and w[i + 1].lower() in ("to", "into", "back", "up", "down"):
		return s
	v = not __import__("os").environ.get("NOE1") and fr(s)
	if v and len(v) == 1 and "UNKNOWN" not in v[0]:
		return v[0]
	from pipeline import neighbors
	v = w[i].lower()
	ns = neighbors().get(v) or neighbors().get(re.sub(r"(\w)\1?e?d$", r"\1", v), [])
	cls = dict.fromkeys("grab take get seize steal catch collect pick".split(), "took") | dict.fromkeys("drop discard abandon throw".split(), "dropped") | dict.fromkeys("walk move go run travel wander hike roam".split(), "went") | dict.fromkeys("give hand pass".split(), "gave")
	w[i] = next((n for n in ns if n in known), None) or next((cls[n] for n in ns if n in cls), "UNKNOWN")
	return " ".join(w)


FR = dict(TAB.get("FR", []))
DO = {"move": "{a} went to the {goal}", "take": "{a} took the {theme}", "drop": "{a} dropped the {theme}", "give": "{a} gave the {theme} to {recipient}"}


def fr(s):
	out = []
	for f in [__import__("pipeline").st(s)] if s.count(" ") < 20 else []:
		if not f or f.get("confidence", 1) < float(FR.get("conf", 0)):
			continue
		R = {r: re.sub(r"(?i)^(?:the|a|an|his|her|their|some) ", "", v["text"]) for r, v in f["roles"].items()}
		a = R.get("agent", "")
		if re.fullmatch(r"[A-Z][a-z]+", a) and a.lower() not in STOPN and not any(v.get("wh") for v in f["roles"].values()):
			r = ":" + ",".join(sorted(r for r in R if r in ("theme", "goal", "recipient")))
			k = FR.get("-".join((f["vn"] or "").split("-")[:2]) + r) or FR.get("e:" + f["event"] + r)
			try:
				out.append(DO[k].format(a=a, **R))
			except (KeyError, IndexError):
				out += [a + " UNKNOWN the " + R.get("theme", "thing")] if f["event"] in FR.get("events", "").split() else []
	return out or None


FQ, RQ = dict(TAB.get("FQ", [])), {k: float(v) for k, v in TAB.get("RQ", [])}


def rqf(s, i, n):
	w = re.findall(r"[a-z']+", s.lower().split(":")[-1]) or [""]
	w = [x for x in w if x not in ("so", "and", "then", "okay", "ok", "please", "also", "oh", "but", "now")] or w
	return ["b", "f:" + w[0], "p:" + str(min(i, 2)) + str(i == n - 1), "l:" + str(min(len(w) // 8, 4))] + [k for k, p in (("q", r"\?"), ("wh", r"(?i)\b(?:what|which|who|where|how|when|whether)\b"), ("you", r"(?i)\byou"), ("i", r"(?i)\b(?:i|my|me)\b"), ("n", r"\d|(?i)\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b"), ("x", r":"), ("qt", "['\"]")) if re.search(p, s)] + ["op"] * bool(__import__("spot").ANY.search(s))


def pick(keep):
	k = [r for i, r in enumerate(keep) if sum(RQ.get(f, 0) for f in rqf(r, i, len(keep))) > -RQ.get("t", 0)]
	return k or keep


def qk(f):  # a question frame's key: predicate, the asked role with its answer word, the other roles
	a = f.get("asks") or {}
	w = [r for r, v in f["roles"].items() if v.get("wh")] or ["yn"] * (a.get("type") == "YESNO")
	return ("-".join((f["vn"] or "").split("-")[:2]) or "e:" + f["event"] + ":" + f["pred"]) + "|" + w[0] + ":" + str(a.get("lat")) + "|" + ",".join(sorted(r for r in f["roles"] if r != w[0])) if w else ""


def sg(f):  # what a frame says, whatever the wording: asked role and answer word, the other roles' heads
	return f and (str((f.get("asks") or {}).get("role")), str((f.get("asks") or {}).get("lat")), sorted((r, v["head"].lower()) for r, v in f["roles"].items() if not v.get("wh")))


def fq(s):  # a question through the template its frame key learned, kept only if it reads back to the same frame
	st = __import__("pipeline").st
	f = s.endswith("?") and "," not in s and st(s)
	T = f and f.get("confidence", 1) >= float(FQ.get("conf", 0)) and FQ.get(qk(f))
	try:
		c = T.format(**{r: v["text"] for r, v in f["roles"].items()}) if T else s
	except KeyError:
		return s
	return c if c == s or sg(st(c)) == sg(f) else s


def events(s):
	if story(s):
		return [s], ""
	ev, keep, subj, verb = [], [], None, None
	b = [0] + [x for m in re.finditer(S["Q145"], s, re.I) for x in m.span()] + [len(s)]
	for i, j in zip(b[::2], b[1::2]):
		p = re.sub(S["Q144"], "", s[i:j].strip(), flags=re.I)
		if subj and re.fullmatch(r"(?:the )?\w+", p) and verb:
			p = f"{verb} {p}"
		k = re.search(S["Q143"], p)
		p = p[k.start():] if k and not story(p) and story(p[k.start():]) and filler(p[:k.start()]) and not re.search(S["Q142"], p[:k.start()]) else subj + " " + p if subj and not story(p) and story(subj + " " + p) else p
		p = re.sub(S["Q141"], "went to", p)
		p = re.sub(S["Q140"], lambda m: m.group(1) + " " + m.group(2).replace("onto", "to").replace("on", "to"), p)
		p = re.sub(S["Q139"], r"\1 \3 \2", p)
		p = re.sub(S["Q138"], r"\1 \3 to \2", p)
		p = re.sub(S["Q137"], r"dropped \1", re.sub(r"\bleft for\b", "went to", p))
		if p and story(p):
			ev.append(p)
			subj, verb = p.split()[0], (re.match(r"\w+ (\w+(?: up)?)", p) or [0, 0])[1]
		else:
			keep.append((i, b[b.index(j) + 1] if j < len(s) else j))
	v = not ev and not re.search(r"\?|\b(?:I|you|my|me|we)\b", s) and context(s) is None and fr(s)
	if v:
		return v, ""
	rest = " ".join(s[i:j] for i, j in keep) if ev else s
	return ev, rest if re.search(r"\w", re.sub(S["Q136"], "", rest, flags=re.I)) else ""


def story(s):
	s = s.strip()
	return not s.endswith("?") and bool(STORY.fullmatch(s.rstrip(".!")))


OPV = (r"(?:what|whats|how|which|who|whose|where|when|is|are|does|do|did|take|start|begin|count|add|subtract|multiply|divide|times|write|spell|give|"
	   r"find|pick|choose|select|work|compute|calculate|use|apply|double|triple|halve|square|cube|reverse|flip|say|tell|think|name|"
	   r"sum|total|convert|put|turn|check|determine|figure|get|report|state|show me|list|then|now|next|and|also|plus|minus)\b")
TOPIC = re.compile(r"[\d\[]|(?<!\w)['\"‘“][\w -]+['\"’”](?!\w)|\b(?:synonyms?|opposite|antonym|plural|past tense|means?|meaning|letters?|vowels?|consonants|digits?|sum|total|product|"
				   r"difference|output|rule|days|weekday|date|birthday|age|liars?|truth|honest|carrying|holding|room|backwards|"
				   r"reverse|capitals?|even|odd|prime|multiple|divisible|squared|cubed|halved|doubled|plus|minus|times)\b", re.I)


FRAME = (r"^[^\w'\"‘“]*(?:(?:\(?\d\)|ok(?:ay)?|so|well|hi|hey|hello|yo|alright|right|um|oh|sorry|please|thanks?|cool|great|nice|perfect|good(?: day| morning)?|long day|got it|q|quick (?:q|one)|and|also|next|now|then|"
		 r"(?:and )?one more(?: thing)?|two questions|(?:please )?answer both|(?:use |using )?(?:the )?same rule|take your time|"
		 r"(?:compute|answer|solve|do|consider|try) (?:the following|this|these))\b[\s,!.:]*)+")


OPWORDS = S["Q32"]


def filler(cl):
	if any(re.search(p, cl, re.I) for p, k in MEM if k in ("age", "fav", "work", "home", "origin")):
		return True
	s = re.sub(S["Q31"], "", cl.strip(), flags=re.I)
	s = re.sub(FRAME, "", s, flags=re.I)
	if not s.strip(" .!?"):
		return True
	if TOPIC.search(s):
		return False
	if s.rstrip().endswith("?"):
		return bool(re.match(S["Q135"], s, re.I)) and not re.match(S["Q134"], s, re.I)
	return not re.match(r"\W*" + OPV, s, re.I)


PAIR = re.compile(S["Q30"])
ASK = S["Q29"]


def sentences(text):
	return [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n+", text) if s.strip()]


def context(s):
	if story(s):
		return "story"
	if PAIR.search(s) and not re.search(r"\?|\b(?:what|how|which)\b", PAIR.sub("", s), re.I):
		return "demo"
	if s.rstrip().endswith("?") or re.match(ASK, s, re.I) or re.search(r":\s*" + ASK + S["Q28"], s, re.I):
		return None
	t = tf(s)
	if any(claim(x) for x in [t] + re.split(S["Q133"], t)) or re.search(S["Q132"], t):
		return "puzzle"
	if re.match(S["Q27"], s, re.I) and ("?" not in s and any(re.search(p, s, re.I) for p, _ in MEM) or not __import__("spot").asks_for(s)):
		return "memory"
	return None


def setleaf(t, word, v):
	for k, x in (t or {}).items():
		if isinstance(x, dict) and setleaf(x, word, v):
			return True
		if word in k.lower().replace("_", " ").split() and isinstance(x, (int, float)):
			t[k] = v
			return True


def cross(messages, state, text, flow, EVENT, FACTS, depth=0):
	import json
	users = [m.get("content") for m in messages if m.get("role") == "user" and isinstance(m.get("content"), str)]
	users = [spell(u, "\n".join(users)) for u in users]
	text = users[-1] if users else text
	if re.search(S["Q131"], "\n".join(users)):
		return None
	story_, demos = [], []
	for u in users:
		for s in sentences(u):
			story_ += [re.sub(r"^\w", lambda c: c.group(0).upper(), event(e)).rstrip(".") + "." for e in events(s)[0]]
		demos += [(tuple(int(x) for x in re.findall(r"-?\d+", a)), tuple(int(x) for x in re.findall(r"-?\d+", b))) for a, b in PAIR.findall(u)]
	tools = []
	for m in messages:
		if m.get("role") == "tool":
			try:
				tools.append(json.loads(m.get("content") or "{}"))
			except (ValueError, TypeError):
				pass
	tools = [d for d in tools if isinstance(d, dict)]
	tool = tools[-1] if len(tools) == 1 or tools and set(tools[-1]) != set(tools[0]) else {"records": tools} if tools else None
	last_q = next((u for u in reversed(users[:-1]) if "?" in u), "")
	fix = any(any(setleaf(tool, w.lower(), float(m.group(2)) if "." in m.group(2) else int(m.group(2))) for w in m.group(1).split()[::-1]) for m in re.finditer(S["Q130"], text, re.I))
	if last_q and (re.search(r"\bsame question\b", text, re.I) or fix and re.search(S["Q129"], text, re.I)):
		text = last_q
	m = re.fullmatch(S["Q128"], text)
	names = [w for w in re.findall(r"\b[A-Z][a-z]+\b", last_q) if w.lower() not in STOPN and w != last_q.split()[0]]
	if m and names:
		text = last_q.replace(names[0], m.group(1))
	for m in reversed(messages):
		tc = m.get("tool_calls") or []
		if tc:
			state["last_tool"] = tc[0].get("function", {}).get("name", "")
			break

	prev, flow.LAST_VALUES[:] = [], []
	idx = [i for i, m in enumerate(messages) if m.get("role") == "user"]
	if len(idx) > 1 and depth < 6:
		cross(messages[:idx[-2] + 1], {"facts": dict(state.get("facts", {}))}, users[-2], flow, EVENT, FACTS, depth + 1)
		prev = list(flow.LAST_VALUES)
		said = [m.get("content") or "" for m in messages[idx[-2] + 1:] if m.get("role") == "assistant" and m.get("content")]
		if not prev and said and not re.search(S["Q127"], said[-1]):
			n = re.findall(r"-?\d+(?:\.\d+)?", said[-1])
			w = re.findall(r"[A-Za-z]+", said[-1])
			prev = [float(n[-1]) if "." in n[-1] else int(n[-1])] if n else w[-1:]
	keep = [r for r in (events(s)[1] for s in sentences(text)) if r and not context(r)]
	if not keep:
		return None
	V = [keep, [fq(r) for r in keep], [*pick(keep)] if len(keep) > 3 else []]  # then questions reworded through their frames; then the requests alone
	out = None
	for j, ks in enumerate(V):
		if out or not ks or ks in V[:j]:
			continue
		try:
			flow.LAST_VALUES[:] = []
			flow.MODE["multi"] = len(users) > 1 or tool is not None
			out = flow.run(canon_memory(spell(" ".join(ks), "\n".join(users))), state, story_, tool, demos or None, "\n".join(users), EVENT, FACTS, prev)
		except Exception:
			pass
		q = sum("?" in r for r in keep) * (ks is V[-1])  # the requests alone must still answer every question asked
	if not out:
		return None
	req = " ".join(keep)
	want = max(q, len(re.findall(r"\(?\b\d\)", req)), 2 * bool(re.search(S["Q126"], req, re.I)))
	if out and flow.LAST_PARTS[0] < want:
		return None
	return out


from pipeline import NUMW as NUM, TENS


def wnum(s):
	s = s.strip().lower().replace("-", " ")
	if s.isdigit():
		return int(s)
	n = 0
	for w in s.split():
		if w in NUM:
			n += NUM.index(w)
		elif w in TENS:
			n += 10 * TENS.index(w)
		else:
			return None
	return n if s else None


def kind(k):
	return {"colour": "color", "favroite": "favorite"}.get(k, k)


MEM = [(p, k) for k, p in TAB["MEM"]]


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
					f[key] = re.sub(S["Q125"], "", g[0].strip(), flags=re.I)
		m = re.fullmatch(S["Q124"], s, re.I)
		if m and m.group(1).lower() not in words_known():
			f["name"] = m.group(1).capitalize()
	return []


def words_known():
	from pipeline import neighbors
	return neighbors()


MEMQ = [tuple(x) for x in TAB["MEMQ"]]


def canon_memory(s):
	for p, r in MEMQ:
		s = re.sub(p, r, s, flags=re.I)
	return re.sub(r"\b(?:my )?favorite\b", "my favorite", s).replace("my my ", "my ")


def vocab():
	if not hasattr(vocab, "v"):
		import pathlib
		src = "".join((pathlib.Path(__file__).parent / f).read_text() for f in ("flow.py", "asks.py", "spot.py"))
		vocab.v = {w for lit in re.findall(r'r"((?:[^"\\]|\\.)*)"', src) + [v for _, v in TAB["S"]] for w in re.findall(r"\b[a-z]{3,}\b(?!\?)", lit)} - {"teh", "favroite"}
	return vocab.v


def edits(w, ok):
	for c in ({w[:i] + w[i + 1] + w[i] + w[i + 2:] for i in range(len(w) - 1)} & ok,
			  ({w[:i] + w[i + 1:] for i in range(len(w))} | {w[:i] + c + w[i:] for i in range(len(w) + 1) for c in "abcdefghijklmnopqrstuvwxyz"}) & ok if len(w) > 3 else ()):
		if c:
			return c.pop() if len(c) == 1 else None


import json, pathlib
WORDS = json.loads(__import__("pipeline").J["learned_words.json"])


def spell(text, full=""):
	if WORDS:
		text = re.sub(S["Q123"] + "|".join(sorted(map(re.escape, WORDS), key=len)[::-1]) + r")(?![\w'])", lambda m: WORDS[m.group(0).lower()], text)
	text = re.sub(S["Q122"], "how many ", re.sub(r"(?<!letter )\br\b(?![')])", "are", re.sub(S["Q121"], "you", re.sub(r"\bwhats\b", "what is", re.sub(r"\bim\b", "i'm", text, flags=re.I), flags=re.I))), flags=re.I)
	v, known = vocab(), words_known()

	def fix(m):
		w = m.group(0)
		lw = w.lower()
		if lw in v or lw in known or len(w) < 3 or lw in ("oct", "sept", "nov", "dec", "feb", "jan", "aug") or len(re.findall(r"\b" + lw + r"\b", (full or text).lower())) > 1:
			return w
		c = edits(lw, set(re.findall(r"[a-z]+", OPV)) | {"please"} if w[0].isupper() else v)
		if not c and w.islower():
			c = [x for x in {lw[:i] + lw[i + 1] + lw[i] + lw[i + 2:] for i in range(len(lw) - 1)} if x in known or re.search(r"\b" + x + r"\b", full.lower())]
			c = c[0] if len(c) == 1 else None
		return w if not c else c.capitalize() if w[0].isupper() else c
	return re.sub(r"[A-Za-z]{3,}", fix, text)
