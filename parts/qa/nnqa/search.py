"""Client for the Rust passage index server (idx/ → `qaidx serve DIR`)."""
import json, os, subprocess, threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIKI_DIR = os.environ.get("NNQA_WIKI", "/srv/ai/projects/nonneural-qa-index")
# Supplement: articles the Hugging Face 20231101 dump lacks, from Wikimedia's CirrusSearch content dump
WIKI2_DIR = os.environ.get("NNQA_WIKI2", "/srv/ai/projects/nonneural-qa-index2/idx_v2")
OFF_P, OFF_A = 1_000_000_000, 100_000_000
DOCS_DIR = os.environ.get("NNQA_DOCS", "/srv/ai/projects/nonneural-qa-index/docs")
MAXPID = 4294967295
PROTO = 3  # server protocol this client speaks (see PROTO in idx/src/main.rs)


def binaries():
    """Server binaries to try, most specific first. A frozen copy per protocol lives with the index, so a
    tagged checkout keeps working while the live build changes."""
    out = []
    if os.environ.get("NNQA_BIN"):
        out.append(os.environ["NNQA_BIN"])
    out.append(os.path.join(WIKI_DIR, "bin", f"qaidx-p{PROTO}"))
    out.append(os.path.join(ROOT, "idx", "target2", "release", "qaidx"))
    out.append(os.path.join(ROOT, "idx", "target", "release", "qaidx"))
    return [b for b in out if os.path.isfile(b) and os.access(b, os.X_OK)]


class Server:
    def __init__(self, path, source):
        self.source = source
        tried = []
        for b in binaries():
            p = subprocess.Popen([b, "serve", path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True, bufsize=1)
            line = p.stdout.readline()
            try:
                hello = json.loads(line)
            except ValueError:
                hello = {}
            if hello.get("proto") == PROTO:
                self.p = p
                self.bin = b
                break
            tried.append(f"{b} (protocol {hello.get('proto')})")
            p.kill()
            p.wait()
        else:
            raise RuntimeError(f"no qaidx server speaking protocol {PROTO}; tried: {tried or 'none found'}. "
                               f"Build idx/ with cargo or set NNQA_BIN.")
        self.np, self.na = hello["np"], hello["na"]
        self.lock = threading.Lock()
        self.cache = {}

    def _ask(self, line):
        line = line.replace("\n", " ")
        if line in self.cache:
            return self.cache[line]
        with self.lock:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"qaidx server ({self.bin}) exited")
            r = json.loads(line)
            if "error" in r:
                raise RuntimeError(f"qaidx server rejected a request: {r['error']} (protocol {PROTO})")
        if len(self.cache) > 20000:
            self.cache.clear()
        self.cache[line] = r
        return r

    def _tag(self, hits):
        for h in hits:
            h["src"] = self.source
        return hits

    def search(self, q, k=20, must="", lo=0, hi=MAXPID, leads=False):
        q = q.replace("\t", " ")
        if not q.strip() and not must.strip():
            return []
        return self._tag(self._ask(f"{'SL' if leads else 'S'}\t{k}\t{must}\t{lo}\t{hi}\t{q}")["hits"])

    def title(self, t):
        return self._ask(f"T\t{t}")["arts"]

    def article(self, aid, n=5):
        return self._tag(self._ask(f"A\t{aid}\t{n}")["hits"])

    def passages(self, pids):
        if not pids:
            return []
        return self._tag(self._ask("P\t" + ",".join(str(p) for p in pids))["hits"])

    def df(self, text):
        r = self._ask(f"D\t{text}")
        return r["N"], r["df"]


class Multi:
    """The main index plus the supplement, seen as one: supplement passage and article ids are offset."""

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.np, self.na = a.np + b.np, a.na + b.na
        self.source = "wiki"
        self.bin = a.bin

    def _shift(self, hits):
        out = []
        for h in hits:
            h = dict(h)
            h["pid"] += OFF_P
            h["aid"] += OFF_A
            out.append(h)
        return out

    def _arts(self, arts):
        return [dict(x, aid=x["aid"] + OFF_A, first=x["first"] + OFF_P, end=x["end"] + OFF_P) for x in arts]

    def search(self, q, k=20, must="", lo=0, hi=MAXPID, leads=False):
        if lo >= OFF_P:
            return self._shift(self.b.search(q, k, must, lo - OFF_P, min(hi - OFF_P, MAXPID), leads))
        if hi <= OFF_P and (lo, hi) != (0, MAXPID):
            return self.a.search(q, k, must, lo, hi, leads)
        ra = self.a.search(q, k, must, 0, MAXPID, leads)
        rb = self._shift(self.b.search(q, k, must, 0, MAXPID, leads))
        # the two indexes score on different scales (the supplement's passages are longer chunks, so BM25 length
        # normalisation pushes them down): keep each index's own best hits instead of one merged top k
        keep_b = k if leads else max(5, k // 2)
        r = sorted(ra[:k] + rb[:keep_b], key=lambda h: -h["s"])
        return r

    def title(self, t):
        return self.a.title(t) + self._arts(self.b.title(t))

    def article(self, aid, n=5):
        if aid >= OFF_A:
            return self._shift(self.b.article(aid - OFF_A, n))
        return self.a.article(aid, n)

    def passages(self, pids):
        a = [p for p in pids if p < OFF_P]
        b = [p - OFF_P for p in pids if p >= OFF_P]
        return self.a.passages(a) + self._shift(self.b.passages(b))

    def df(self, text):
        N1, d1 = self.a.df(text)
        N2, d2 = self.b.df(text)
        return N1 + N2, {t: d1.get(t, 0) + d2.get(t, 0) for t in set(d1) | set(d2)}

    def _ask(self, line):
        cmd = line.split("\t", 1)[0]
        ra = self.a._ask(line)
        if cmd in ("L", "Y", "C"):
            rb = self.b._ask(line)
            if cmd == "L":
                out = []
                for x, y in zip(ra["leads"], rb["leads"]):
                    if y and (not x or y.get("n", 0) > x.get("n", 0)):
                        y = dict(y, aid=y["aid"] + OFF_A)
                        out.append(y)
                    else:
                        out.append(x)
                return {"leads": out}
            if cmd == "Y":
                return {"types": "".join(x if x != "0" else y for x, y in zip(ra["types"], rb["types"]))}
            if cmd == "C":
                return {"c": [x + y for x, y in zip(ra["c"], rb["c"])]}
        return ra


_servers = {}


def wiki():
    if "wiki" not in _servers:
        main = Server(WIKI_DIR, "wiki")
        if os.path.exists(os.path.join(WIKI2_DIR, "meta.txt")):
            _servers["wiki"] = Multi(main, Server(WIKI2_DIR, "wiki"))
        else:
            _servers["wiki"] = main
    return _servers["wiki"]


def docs():
    if "docs" not in _servers:
        _servers["docs"] = Server(DOCS_DIR, "docs") if os.path.exists(os.path.join(DOCS_DIR, "meta.txt")) else None
    return _servers["docs"]
