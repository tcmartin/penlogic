"""One memory (CORE.md 2.6): every chat turn is an episode in one append-only, hash-chained log.

State lives under PENLOGIC_STATE (default /srv/ai/data/penlogic-unified): episodes.jsonl here, and the learner's
own store, library and versions under learner/. Evaluation runs point PENLOGIC_STATE at a fresh folder so scored
sets never enter the persistent memory.
"""
import hashlib, json, os, sys, time

STATE = os.environ.get("PENLOGIC_STATE", "/srv/ai/data/penlogic-unified")


def state_dir(*sub):
    d = os.path.join(STATE, *sub)
    os.makedirs(d, exist_ok=True)
    return d


class EpisodeLog:
    """Append-only JSON lines; each row carries the hash of the previous row (tampering shows in verify())."""

    def __init__(self, path=None):
        self.path = path or os.path.join(state_dir(), "episodes.jsonl")
        self.last = "0" * 16
        self.n = 0
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    if line.strip():
                        self.last = json.loads(line).get("hash", self.last)
                        self.n += 1

    def add(self, row):
        row = dict(row, t=round(time.time(), 3), prev=self.last)
        h = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()[:16]
        row["hash"] = h
        with open(self.path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        self.last, self.n = h, self.n + 1
        return row

    def rows(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path) as f:
            return [json.loads(l) for l in f if l.strip()]

    def verify(self):
        prev = "0" * 16
        for r in self.rows():
            h = r.pop("hash")
            if r.get("prev") != prev or hashlib.sha256(json.dumps(r, sort_keys=True, default=str).encode()).hexdigest()[:16] != h:
                return False
            prev = h
        return True


_LOG = None


def log():
    global _LOG
    if _LOG is None:
        _LOG = EpisodeLog()
    return _LOG


def record(**row):
    try:
        return log().add(row)
    except OSError as e:            # memory must never break a reply
        print("episode log:", e, file=sys.stderr)
        return None
