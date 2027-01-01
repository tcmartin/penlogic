"""A private, append-only passage collection. Only the local CLI can teach it."""

from pathlib import Path
from contextlib import closing
import hashlib, json, os, sqlite3, sys, re
from reader import words, STOP, content

DEFAULT = Path(__file__).resolve().parent.parent / "science.sqlite"


def teach(path, notes):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "create table if not exists notes(label text primary key,body text not null)"
        )
        db.execute(
            "create virtual table if not exists search using fts5(body,tokenize='porter unicode61')"
        )
        inserted = 0
        for label, body in notes:
            if (
                not isinstance(label, str)
                or not re.fullmatch(r"[\w .-]{1,90}", label)
                or not isinstance(body, str)
                or not 1 <= len(body.strip()) <= 30000
            ):
                raise ValueError("Use a short source label and up to 30,000 characters")
            old = db.execute(
                "select body from notes where label=?", (label,)
            ).fetchone()
            if old:
                if old[0] != body:
                    raise ValueError(
                        "Source already has different text. Use a new name."
                    )
                continue
            row = db.execute("insert into notes values(?,?)", (label, body)).lastrowid
            db.execute("insert into search(rowid,body) values(?,?)", (row, body))
            inserted += 1
        return inserted


def science(parquet):
    import pyarrow.parquet as pq

    seen = set()
    for row in pq.read_table(parquet, columns=["support"]).to_pylist():
        text = row["support"].strip()
        d = hashlib.sha256(" ".join(words(text)).encode()).hexdigest()
        if d in seen:
            continue
        seen.add(d)
        if len(text) > 45 and int(d[:8], 16) % 5 != 0:
            yield "SciQ " + d[:16], text


def search(q, path):
    if not path.is_file():
        return
    tokens = list(
        dict.fromkeys(
            w
            for w in words(q)
            if w not in STOP
            and len(w) > 1
            and w not in {"happen", "work", "causes", "cause", "made"}
        )
    )
    if not 1 <= len(tokens) <= 10:
        return
    expr = " AND ".join('"' + w + '"' for w in tokens)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        sql = "select label,notes.body from search join notes on notes.rowid=search.rowid where search match ? order by bm25(search),notes.rowid limit 60"
        yield from db.execute(sql, (expr,))


def retrieve(q, private=False):
    from reference import evidence

    if private and not os.environ.get("PENLOGIC_NOTES"):
        return
    path = (
        Path(os.environ["PENLOGIC_NOTES"])
        if private
        else Path(os.environ.get("PENLOGIC_SCIENCE", DEFAULT))
    )
    best = None
    try:
        for label, text in search(q, path):
            hit = evidence(q, text)
            if not hit:
                continue
            score, line = hit
            if score < 1.08:
                continue
            if (
                len(content(q)) == 1
                and score < 1.7
                and not re.search(
                    r"\b(is|are|refers|means|called|describes|defined|process|occurs)\b",
                    line,
                    re.I,
                )
            ):
                continue
            if len(content(q)) == 1 and line.lower().startswith(
                " ".join(words(q)[-1:])
            ):
                score += 0.3
            if not best or score > best[0]:
                best = (score, line, label)
            if score > 2.3:
                break
    except (OSError, sqlite3.Error):
        return
    if best:
        _, line, label = best
        src = (
            "Local note · " + label
            if private
            else "[" + label + "](https://huggingface.co/datasets/allenai/sciq)"
        )
        return line + "\n\n" + src


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--science":
        print("Indexed science passages", teach(DEFAULT, science(sys.argv[2])))
    else:
        records = json.load(sys.stdin)
        print(
            "New notes", teach(sys.argv[1], ((r["label"], r["text"]) for r in records))
        )
