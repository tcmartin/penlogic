"""Read-only title and full-text retrieval. Paths come from the operator, never a prompt."""

from pathlib import Path
from urllib.parse import quote
import re, sqlite3, os, struct
from library_index import DEFAULT, ROOT
from reader import words, content, sentences, rank, STOP


def location(key, default):
    return Path(os.environ.get("PENLOGIC_" + key, default)).resolve()


def extra(title, primary=False):
    path = (
        location("PRIMARY", DEFAULT.parent / "primary.idx")
        if primary
        else location("TITLES", DEFAULT.parent / "extra.idx")
    )
    if not path.is_file():
        return
    # title_index.c uses a collision-checked table. Verify the title from the source.
    raw = title.encode().lower()
    key = 14695981039346656037
    for v in raw:
        key = ((key ^ v) * 1099511628211) & ((1 << 64) - 1)
    key = key or 1
    cap = path.stat().st_size // 16
    if cap != 1 << 23:
        return
    with path.open("rb", buffering=0) as f:
        for i in range(512):
            f.seek(((key + i) & (cap - 1)) * 16)
            k, start, packed = struct.unpack("<QII", f.read(16))
            if not k:
                return
            if k != key:
                continue
            shard = (
                location("WIKI", ROOT) / ("shard%d.txt" % (packed >> 28))
                if primary
                else location("MORE", "/srv/ai/projects/nonneural-lm-data/enwiki")
                / ("more%d.txt" % (packed >> 28))
            )
            if not shard.is_file():
                continue
            with shard.open("rb") as src:
                src.seek(start)
                header, _, body = src.read(min(80000, packed & 0xFFFFFFF)).partition(
                    b" = \n\n"
                )
                if header[3:].lower() == raw:
                    return header[3:].decode(), body.decode("utf8", "ignore")


def read_page(row):
    title, filename, pos, size = row
    if not re.fullmatch(r"shard\d+\.txt", filename):
        return
    with (location("WIKI", ROOT) / filename).open("rb") as f:
        f.seek(pos)
        return title, f.read(min(size, 80000)).decode("utf8", "ignore")


SQL = "select title,filename,pos,size from pages join sources using(source) "


def exact(title, db=None):
    if location("PRIMARY", DEFAULT.parent / "primary.idx").is_file():
        return extra(title, True) or extra(title)
    if db is not None:
        row = db.execute(
            SQL + "where title=? collate nocase limit 1", (title,)
        ).fetchone()
        if row:
            try:
                return read_page(row)
            except OSError:
                pass
    return extra(title, True) or extra(title)


def candidates(q):
    s = re.sub(
        r"^(?:please |can you |could you |would you )+", "", q.strip(), flags=re.I
    )
    s = re.sub(
        r"^(?:(?:tell me|teach me)(?: more)? about|explain(?: to me)?|give me (?:an? )?(?:overview|summary) of|describe|define|summari[sz]e|what(?:'s| is| are| was| were)|who(?:'s| is| are| was| were)|where (?:is|was|are)|when (?:was|did)|how (?:do|does|did|is)|why (?:is|does|do|did))\s+",
        "",
        s,
        flags=re.I,
    )
    s = re.sub(
        r"\s+(?:in (?:simple terms|plain English|detail)|briefly|please|for (?:me|beginners)|work|works|located|born|die|founded|invented|built|made of|used for|mean|happen|formed)$",
        "",
        s.strip(" .?!"),
        flags=re.I,
    )
    s = re.sub(r"^(?:a|an|the)\s+", "", s, flags=re.I)
    yield s
    if re.search(r"\b(?:of|by|in|on|for|to|about)\b", s, re.I):
        yield re.split(r"\b(?:of|by|in|on|for|to|about)\b", s, flags=re.I)[-1].strip()
    w = re.findall(r"[\w'’\-]+", s)
    if len(w) > 14:
        return
    for n in range(min(len(w), 5), 0, -1):
        for i in range(len(w) - n, -1, -1):
            if w[i].lower() in STOP or w[i + n - 1].lower() in STOP:
                continue
            yield " ".join(w[i : i + n])


def lookup(q, topic=None):
    try:
        yield from _lookup(q, topic)
    except (OSError, sqlite3.Error, struct.error):
        return


def _lookup(q, topic=None):
    path = location("INDEX", DEFAULT)
    conn = (
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        if path.is_file()
        else None
    )
    try:
        seen = set()
        keys = set(content(q))
        if topic:
            doc = exact(topic, conn)
            if doc:
                yield doc
            return
        for t in candidates(q):
            if len(t) < 2 or len(t) > 100 or t.lower() in seen or not content(t):
                continue
            seen.add(t.lower())
            if len(seen) > 32:
                break
            doc = exact(t, conn)
            if doc:
                if "may refer to" in doc[1][:160].lower():
                    continue
                yield doc
                if set(content(t)) >= keys and not re.match("why |how ", q, re.I):
                    return
            elif len(seen) == 1 and len(t.split()) <= 3:
                d = exact(t + " (disambiguation)", conn)
                if (
                    d
                    and "may refer" not in d[1].split("\n")[0]
                    and t.lower() in d[1][:80].lower()
                ):
                    yield d[0], d[1].split("\n")[0]
            if t.lower().endswith("s") and len(t) > 4 and t[-2].lower() != "s":
                doc = exact(t[:-1], conn)
                if doc:
                    yield doc
        if conn is None:
            return
        tokens = list(
            dict.fromkeys(t for t in words(q) if t not in STOP and len(t) > 2)
        )[:7]
        if len(tokens) < 2:
            return
        query = " AND ".join('"' + t + '"' for t in tokens)
        ids = conn.execute(
            "select rowid from terms where terms match ? order by bm25(terms,5,1) limit 5",
            (query,),
        )
        for (rowid,) in ids:
            row = conn.execute(SQL + "where id=?", (rowid,)).fetchone()
            if row and row[0].lower() not in seen:
                try:
                    doc = read_page(row)
                except OSError:
                    continue
                if doc:
                    yield doc
    finally:
        if conn:
            conn.close()


def cite(title):
    return (
        "[Wikipedia · "
        + title
        + "](https://en.wikipedia.org/wiki/"
        + quote(title.replace(" ", "_"), safe="")
        + ")"
    )


def last_source(messages):
    for m in reversed(messages[:-1]):
        if m.get("role") != "assistant":
            continue
        match = re.search(
            r"\[Wikipedia · ([^\]\n]{1,180})\]\(https://en.wikipedia.org/wiki/",
            str(m.get("content", "")),
        )
        return match[1] if match else None


CAUSAL = r"\b(?:because|due to|result(?:s|ed)? (?:of|from)|caus(?:e|ed|es)|therefore|lead(?:s)? to|hence|allow(?:s|ing)|so that|as a consequence|responsible for|reason|by means of|means that|thereby|explains why)\b"


def evidence(q, body, title="", follow=False):
    ss = [
        s
        for s in sentences(body)
        if len(words(s)) >= 3
        and not s.endswith("?")
        and not re.match(
            r"^(?:See also|References|External links|Category:|https?:)", s
        )
    ]
    if not ss:
        return
    question = q.lower().strip(" .?!")
    keys = set(content(q))
    if question.startswith("how ") and question.endswith(" work"):
        keys.discard("work")
    topic = set(content(title))
    cause = question.startswith("why ")
    quantity = re.match(r"how many ([\w-]+)", question)
    if quantity:
        keys.discard("many")
    if "languag" in keys:
        keys -= set(content("spoken speak speaks"))
    date = question.startswith(("when ", "what year", "in what year"))
    where = question.startswith("where ")
    how = question.startswith("how ")
    if follow:
        keys -= set(content("she her his him they their them its there this that"))
    if not keys and not follow:
        return
    focus = keys - topic
    if (
        title
        and (follow or keys - set(content("born die died year")) == topic)
        and re.search(r"\b(?:born|die|died)\b", question)
        and date
    ):
        birth = re.search(
            r"\((?:[^()]{0,45}?[;,] |born )?((?:\d{1,2} [A-Za-z]+ |[A-Za-z]+ \d{1,2},? )?\d{4})(?:\s*[–—-]\s*((?:\d{1,2} [A-Za-z]+ |[A-Za-z]+ \d{1,2},? )?\d{4}))?\)",
            ss[0],
        )
        if birth:
            born = "born" in question
            when = birth[1 if born else 2]
            if when:
                return (
                    2.0,
                    title
                    + (
                        " was born on "
                        if born and len(when) > 4
                        else (
                            " was born in "
                            if born
                            else " died on " if len(when) > 4 else " died in "
                        )
                    )
                    + when
                    + ".",
                )
    if title and not focus and not follow and not date and not cause:
        if where and not re.search(
            r"\b(?:located|in|near|situated|between|along|at)\b", ss[0]
        ):
            return
        if how and not re.search(r"\bwork(?:s)?\??$", question):
            return
        if how and len(ss) > 1 and len(ss[0]) + len(ss[1]) < 400:
            return 1.8, " ".join(ss[:2])
        return 1.8, ss[0]
    if not keys:
        return
    if title and not keys & topic and not follow:
        return
    if quantity:
        unit = content(quantity[1])
        if not unit:
            return
        units = re.compile(
            r"\b(?:[0-9][0-9,.]*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|hundred|thousand|million|billion)\s+(?:[a-z-]+\s+){0,2}"
            + re.escape(quantity[1].rstrip("s"))
            + r"s?\b",
            re.I,
        )
        for line in ss:
            if units.search(line) and keys <= set(content(line)) | topic:
                return 2, line
        return
    if focus == {"languag"} and title:
        for line in ss[:12]:
            if re.search(r"\bofficial languages?\b", line, re.I):
                return 1.85, line
    if "wrote" in question:
        for line in ss[:2]:
            wanted = keys - {"wrot"}
            if (
                wanted
                and wanted <= set(content(line))
                and (
                    re.search(
                        r"\b(?:written |novel |poem |play |book |work )by\b", line, re.I
                    )
                    or re.search(
                        r"\b[A-Z][\w-]+ [A-Z][\w-]+['’]s (?:\w+ ){0,2}(?:novel|poem|play|tragedy|comedy|book|story)\b",
                        line,
                    )
                )
            ):
                return 1.9, line
        return
    if title and "capital" in focus and keys - {"capital"} <= topic:
        for line in ss[:5]:
            if re.search(r"\bcapital (?:city |of |is |in |and )", line, re.I):
                return 1.9, line
    if not title and re.match(r"^(?:what (?:is|are)|define|explain) ", question):
        term = re.sub(
            r"^(?:what (?:is|are)|define|explain) (?:the |a |an )?", "", question
        )
        for line in ss:
            m = re.match(
                r"^(?:the |a |an )?"
                + re.escape(term)
                + r" (?:is|are|means|refers to) (.+)",
                line,
                re.I,
            )
            if m and len(line) < 350:
                return (
                    2.4
                    if re.match(
                        r"(?:an? |the (?:process|act|ability|study|transfer|change|force|amount|rate|movement|name) )",
                        m[1],
                        re.I,
                    )
                    else 1.75
                ), line
    order = rank(q, ss)
    ranked = []
    for j, i in enumerate(order):
        line = ss[i]
        tokens = set(content(line))
        nearby = tokens | topic
        found = len(keys & nearby)
        cover = found / max(1, len(keys))
        if cover < (0.7 if title else 0.44) or not found:
            continue
        if focus and not focus & tokens:
            continue
        if len(keys) <= 3 and not keys <= nearby:
            continue
        if re.search(
            r"\b(?:whether|controversy|speculation|disputed|unconfirmed)\b", line, re.I
        ):
            continue
        if (
            title
            and question.startswith("who ")
            and not re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+", line)
        ):
            continue
        if date and not re.search(
            r"\b(?:\d{3,4}|noon|midnight|dawn|dusk|monday|tuesday|wednesday|thursday|friday|saturday|sunday|[0-9]{1,2}:[0-9]{2}|[0-9]{1,2} ?[ap]m|\d+(?:st|nd|rd|th) century)\b",
            line,
            re.I,
        ):
            continue
        if cause:
            if not re.search(CAUSAL, line, re.I) or not keys <= tokens:
                continue
            if re.match(r"^(?:because|since|due to)\b", line, re.I) and "," in line:
                effect = set(content(line.split(",", 1)[1]))
                if not (keys & effect):
                    continue
            if topic == keys and not re.search(r"\bbecause\b", line, re.I):
                continue
        if title and i > 2 and not topic & tokens and len(focus) < 2:
            continue
        gain = (
            cover
            + 0.34 / (j + 1)
            + 0.18 / (i + 1)
            + 0.14 * len(topic & keys) / len(keys)
        )
        if cause and re.match(r"^(?:This|That|It|They)\b", line):
            gain -= 0.35
        gain += 0.16 * len(focus & tokens) / max(1, len(focus))
        if title and topic and not topic & tokens:
            gain -= 0.13
        if len(line) > 400:
            gain -= 0.2
        ranked.append((gain, -i, line))
    if ranked:
        score, neg, line = max(ranked)
        if (
            neg < 0
            and re.match(r"^(?:It|They|This|He|She|These|That)\b", line)
            and len(line) + len(ss[-neg - 1]) < 420
        ):
            line = ss[-neg - 1] + " " + line
        return score, line


def answer(q, topic=None):
    if not 2 <= len(q) <= 240 or len(words(q)) > 28:
        return
    best = None
    seen = set()
    try:
        for title, body in lookup(q, topic):
            if title in seen:
                continue
            seen.add(title)
            if len(seen) > 7:
                break
            match = evidence(q, body, title, bool(topic))
            if match:
                score, line = match
                if not best or score > best[0]:
                    best = (score, line, title)
                if score >= 1.6:
                    break
    except (OSError, sqlite3.Error, struct.error):
        return
    if best and best[0] >= 1.14:
        line = re.sub(r"\s*\([^()]*;[^()]*;\s*\)|\s*\(\s*\)", "", best[1])
        return line + "\n\n" + cite(best[2])
