"""Client for the Rust passage index server (idx/ → `qaidx serve DIR`)."""
import json, os, subprocess, threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIKI_DIR = os.environ.get("NNQA_WIKI", "/srv/ai/projects/nonneural-qa-index")
DOCS_DIR = os.environ.get("NNQA_DOCS", "/srv/ai/projects/nonneural-qa-index/docs")
MAXPID = 4294967295
PROTO = 2  # server protocol this client speaks (see PROTO in idx/src/main.rs)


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
