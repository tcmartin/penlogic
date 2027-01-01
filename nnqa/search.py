"""Client for the Rust passage index server (idx/ → `qaidx serve DIR`)."""
import json, os, subprocess, threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "idx", "target2", "release", "qaidx")
if not os.path.exists(BIN):
    BIN = os.path.join(ROOT, "idx", "target", "release", "qaidx")
WIKI_DIR = os.environ.get("NNQA_WIKI", "/srv/ai/projects/nonneural-qa-index")
DOCS_DIR = os.environ.get("NNQA_DOCS", "/srv/ai/projects/nonneural-qa-index/docs")
MAXPID = 4294967295


class Server:
    def __init__(self, path, source):
        self.source = source
        self.p = subprocess.Popen([BIN, "serve", path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        hello = json.loads(self.p.stdout.readline())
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
            r = json.loads(self.p.stdout.readline())
        if len(self.cache) > 20000:
            self.cache.clear()
        self.cache[line] = r
        return r

    def _tag(self, hits):
        for h in hits:
            h["src"] = self.source
        return hits

    def search(self, q, k=20, must="", lo=0, hi=MAXPID):
        q = q.replace("\t", " ")
        if not q.strip() and not must.strip():
            return []
        return self._tag(self._ask(f"S\t{k}\t{must}\t{lo}\t{hi}\t{q}")["hits"])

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


_servers = {}


def wiki():
    if "wiki" not in _servers:
        _servers["wiki"] = Server(WIKI_DIR, "wiki")
    return _servers["wiki"]


def docs():
    if "docs" not in _servers:
        _servers["docs"] = Server(DOCS_DIR, "docs") if os.path.exists(os.path.join(DOCS_DIR, "meta.txt")) else None
    return _servers["docs"]
