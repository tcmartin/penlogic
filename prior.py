"""Word -> operation prior mined from training code.

Corpus: MBPP train/validation/prompt splits (task ids 1-10, 511-974; none
overlap the sanitized test split) plus the *dev* references of both
benchmarks. When solving a dev task, that task's own reference is left out.
Held-out references are never read.

For each DSL operation we fit a tempered naive-Bayes estimate of
P(operation is used | words of the description and function name) and map it
to an integer search cost. String constants that co-occur with words
(e.g. 'aeiou' with "vowels") become cheap constants.
"""
import ast
import warnings
warnings.filterwarnings("ignore")
import collections
import json
import math
import os
import re

import tasks

HERE = os.path.dirname(os.path.abspath(__file__))

STOP = set("""a an the of to in for and or is are be by with from that this as on it its at
given write function python find which into all each your their there these those than then
if else when will should return returns list string number numbers using use whether two
one new can not do does""".split())


def doc_words(text, name="", allow_parse=False):
    """Plain words, plus frame tokens from the structure layer when $PLC_FRAMES is set
    (frames_feat.py: predicate, roles and their heads, kept apart from modifiers)."""
    ws = words(text, name)
    if os.environ.get("PLC_FRAMES"):
        import frames_feat
        kinds = tuple(os.environ.get("PLC_FRAME_KINDS", "PR:,RH:,EV:,WH:,REL:,NEG").split(","))
        ws = ws | {t for t in frames_feat.tokens(text, allow_parse=allow_parse) if t.startswith(kinds)}
    return ws


def words(text, name=""):
    t = text + " " + re.sub(r"([a-z])([A-Z])", r"\1 \2", name).replace("_", " ")
    out = set()
    for w in re.findall(r"[A-Za-z]+", t.lower()):
        if len(w) < 2 or w in STOP:
            continue
        if w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            w = w[:-1]
        out.add(w)
    return out


CALLS = {
    "sum": ["sum", "hof:sum", "hof:sumfilter", "hof:count"], "len": ["len", "nuniq"],
    "max": ["max", "max2", "hof:maxof", "hof:maxkey", "argmax"],
    "min": ["min", "min2", "hof:minof", "hof:minkey"],
    "sorted": ["sorted", "sortedrev", "sortedset", "hof:sortkey", "hof:sortkeyrev"],
    "sort": ["sorted", "sortedrev", "hof:sortkey", "hof:sortkeyrev"],
    "set": ["set", "sortedset", "nuniq", "setand", "setor", "setsub", "setxor", "sublist", "dedup"],
    "abs": ["abs"], "int": ["int", "frombin"], "float": ["float"], "str": ["str"], "round": ["round", "round2"],
    "list": ["list", "listwrap"], "tuple": ["tuple", "hof:maptuple", "hof:filtertuple", "pair"],
    "any": ["any", "hof:any"], "all": ["all", "hof:all"], "chr": ["chr"], "ord": ["ord"],
    "bin": ["bin", "frombin"], "hex": ["hex"], "oct": ["oct"], "zip": ["zip"], "range": ["rangelist", "rangelist2"],
    "reversed": ["rev"], "pow": ["pow"], "dict": ["counter"], "enumerate": [],
    "sqrt": ["sqrt"], "floor": ["floor"], "ceil": ["ceil"], "factorial": ["factorial"], "gcd": ["gcd"],
    "lcm": ["lcm"], "comb": ["comb"], "log": ["log"], "log2": ["log2"], "log10": ["log10"],
    "prod": ["prod", "hof:prodof"], "mean": ["mean"], "median": ["median"], "Counter": ["mostcommon", "counter", "modecount"],
    "upper": ["upper"], "lower": ["lower"], "swapcase": ["swapcase"], "title": ["title"],
    "capitalize": ["capitalize"], "strip": ["strip"], "split": ["split", "splitby"],
    "join": ["join", "hof:joinmap", "hof:joinfilter"], "isdigit": ["isdigit"], "isalpha": ["isalpha"],
    "isupper": ["isupper"], "islower": ["islower"], "isspace": ["isspace"], "startswith": ["startswith"],
    "endswith": ["endswith"], "find": ["find"], "replace": ["replace", "remove"], "count": ["count"],
    "index": ["indexof"], "keys": ["keys"], "values": ["values"], "items": ["items"],
}
BINOPS = {"Add": ["add", "concat"], "Sub": ["sub"], "Mult": ["mul", "repeat"], "Div": ["div"],
          "FloorDiv": ["floordiv"], "Mod": ["mod"], "Pow": ["pow"], "BitAnd": ["band"],
          "BitOr": ["bor"], "BitXor": ["bxor"], "LShift": ["lshift"], "RShift": ["rshift"]}
CMPS = {"Eq": ["eq"], "NotEq": ["ne"], "Lt": ["lt"], "Gt": ["lt"], "LtE": ["le"], "GtE": ["le"],
        "In": ["in"], "NotIn": ["notin"]}


def code_features(code):
    feats = set()
    consts = set()
    try:
        tree = ast.parse(code)
    except Exception:
        return feats, consts
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            nm = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
            if nm in CALLS:
                feats.update(CALLS[nm])
            if nm == "sort" or (nm == "sorted" and any(k.arg == "key" for k in n.keywords)):
                feats.update(["hof:sortkey"])
            if nm in ("max", "min") and any(k.arg == "key" for k in n.keywords):
                feats.add("hof:maxkey" if nm == "max" else "hof:minkey")
            if any(k.arg == "reverse" for k in n.keywords):
                feats.update(["sortedrev", "hof:sortkeyrev"])
        elif isinstance(n, ast.BinOp):
            feats.update(BINOPS.get(type(n.op).__name__, []))
        elif isinstance(n, ast.Compare):
            for o in n.ops:
                feats.update(CMPS.get(type(o).__name__, []))
        elif isinstance(n, ast.BoolOp):
            feats.add("and" if isinstance(n.op, ast.And) else "or")
        elif isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.Not):
                feats.add("not")
            elif isinstance(n.op, ast.USub):
                feats.add("neg")
        elif isinstance(n, ast.IfExp):
            feats.add("ifelse")
        elif isinstance(n, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
            feats.add("hof:map")
            if any(g.ifs for g in n.generators):
                feats.update(["hof:filter", "hof:mapfilter", "hof:count", "hof:sumfilter", "hof:joinfilter"])
        elif isinstance(n, (ast.For, ast.While)):
            feats.add("loop")
        elif isinstance(n, ast.Subscript):
            sl = n.slice
            if isinstance(sl, ast.Slice):
                if sl.step is not None and sl.lower is None and sl.upper is None:
                    s = ast.unparse(sl.step)
                    feats.add("rev" if s == "-1" else "evens")
                    if s == "2":
                        feats.add("odds")
                else:
                    feats.update(["take", "drop", "slice", "tail", "init"])
            else:
                s = ast.unparse(sl)
                if s == "0":
                    feats.add("first")
                elif s == "-1":
                    feats.add("last")
                else:
                    feats.update(["index", "getkey"])
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and 1 <= len(n.value) <= 12:
            consts.add(n.value)
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "math" and n.attr == "pi":
            consts.add("<pi>")
    return feats, consts


def corpus(include_dev=True):
    """Yield (key, text, name, code)."""
    for line in open(os.path.join(HERE, "data", "mbpp_train_corpus.jsonl")):
        r = json.loads(line)
        m = re.search(r"def\s+(\w+)", r["code"])
        yield (f"mbpp-train/{r['task_id']}", r["text"], m.group(1) if m else "", r["code"])
    if include_dev:
        for t in tasks.load("humaneval"):
            if t.split == "dev":
                yield ("humaneval/" + t.task_id, t.description, t.name, t.prompt + t._reference)
        for t in tasks.load("mbpp"):
            if t.split == "dev":
                yield ("mbpp/" + t.task_id, t.description, t.name, t._reference)


def cost_of(p):
    if p >= 0.4:
        return 1
    if p >= 0.12:
        return 2
    if p >= 0.03:
        return 3
    return 4


_OPC = None


def _op_costs():
    """Learned base costs per operation (learn.py opcosts), from $PLC_OPCOSTS if set."""
    global _OPC
    if _OPC is None:
        path = os.environ.get("PLC_OPCOSTS", "")
        _OPC = json.load(open(path)) if path and os.path.exists(path) else {}
    return _OPC


class _Multi:
    def __init__(self, docs):
        self.docs = docs


class Prior:
    def __init__(self, docs):
        # docs: list of (key, wordset, featset, constset)
        self.docs = docs
        self.n = len(docs)
        self.op_n = collections.Counter()
        self.w_n = collections.Counter()
        self.wo = collections.Counter()
        self.c_n = collections.Counter()
        self.wc = collections.Counter()
        for k, ws, fs, cs in docs:
            self.op_n.update(fs)
            self.w_n.update(ws)
            for w in ws:
                for f in fs:
                    self.wo[(w, f)] += 1
                for c in cs:
                    self.wc[(w, c)] += 1
            self.c_n.update(cs)
        self.ops = sorted(self.op_n)

    @classmethod
    def load(cls, include_dev=True, extra=None):
        """extra: path of learned documents (jsonl with key, text, name, code), e.g. programs
        found and verified during self-training (learn.py). Default: $PLC_LEARNED_DOCS."""
        docs = []
        for key, text, name, code in corpus(include_dev):
            fs, cs = code_features(code)
            docs.append((key, doc_words(text, name), fs, cs))
        extra = extra if extra is not None else os.environ.get("PLC_LEARNED_DOCS", "")
        mined = os.environ.get("PLC_MINED_PRIOR", "")
        if extra and os.path.exists(extra):
            for line in open(extra):
                r = json.loads(line)
                fs, cs = code_features(r["code"])
                docs.append((r["key"], doc_words(r["text"], r.get("name", "")), fs, cs))
        p = cls(docs)
        for part in mined.split("+") if mined else []:  # several count files: path1:w1+path2:w2
            path, _, w = part.partition(":")
            if os.path.exists(path):
                p.add_counts(path, float(w or 0.1))
        return p

    def add_counts(self, path, weight):
        """Add word/operation counts mined from local code (mined_prior.py), scaled by weight."""
        import pickle
        c = pickle.load(open(path, "rb"))
        self.n += weight * c["n"]
        for o, k in c["op_n"].items():
            self.op_n[o] += weight * k
        for w, k in c["w_n"].items():
            self.w_n[w] += weight * k
        for wo, k in c["wo"].items():
            self.wo[wo] += weight * k
        self.ops = sorted(self.op_n)
        if hasattr(self, "_bp"):
            del self._bp

    def _minus(self, key):
        """The documents of one task (leave-one-out): its reference and any learned program,
        merged into one pseudo-document (word and feature sets are unions; counts of docs)."""
        ds = [d for d in self.docs if d[0] == key]
        if not ds:
            return None
        if len(ds) == 1:
            return ds[0]
        return _Multi(ds)

    def probs(self, ws, exclude=None):
        ex = self._minus(exclude) if exclude else None
        exs = (ex.docs if isinstance(ex, _Multi) else [ex]) if ex else []
        n = self.n - len(exs)
        out = {}
        lam = 0.35
        for o in self.ops:
            no = self.op_n[o] - sum(1 for d in exs if o in d[2])
            if no <= 0:
                out[o] = 0.01
                continue
            logit = math.log((no + 0.5) / (n - no + 0.5))
            for w in ws:
                nw = self.w_n[w] - sum(1 for d in exs if w in d[1])
                if nw <= 0:
                    continue
                nwo = self.wo[(w, o)] - sum(1 for d in exs if w in d[1] and o in d[2])
                a = 2.0
                pw = nw / n
                lr = math.log((nwo + a * pw) / (no + a)) - math.log((nw - nwo + a * pw) / (n - no + a))
                logit += lam * max(-3.0, min(3.0, lr))
            out[o] = 1 / (1 + math.exp(-logit))
        return out

    def consts(self, ws, exclude=None):
        ex = self._minus(exclude) if exclude else None
        exs = (ex.docs if isinstance(ex, _Multi) else [ex]) if ex else []
        best = {}
        for (w, c), k in self.wc.items():
            if w not in ws:
                continue
            k -= sum(1 for d in exs if w in d[1] and c in d[3])
            nw = self.w_n[w] - sum(1 for d in exs if w in d[1])
            if k >= 2 and nw > 0 and k / nw >= 0.25 and not re.search(r"[\\()\[\]*?+^$]", c):
                best[c] = 2
        return best

    def base_probs(self):
        if not hasattr(self, "_bp"):
            self._bp = {o: (self.op_n[o] + 0.5) / (self.n + 1) for o in self.ops}
        return self._bp

    def costs_for(self, task):
        key = f"{task.bench}/{task.task_id}" if task.split in ("dev", "train") else None
        ws = doc_words(task.description, task.name, allow_parse=True)
        ps = self.probs(ws, exclude=key)
        base_p = self.base_probs()
        import synth
        costs, hof = {}, {}
        strong = set()
        for o in synth.OPS:
            costs[o[0]] = min(4, o[4] + 1)  # unseen in corpus: slightly dearer
        for h, c in synth.HOFS.items():
            hof[h] = c + 1
        learned = _op_costs()
        for o, p in ps.items():
            name = o[4:] if o.startswith("hof:") else o
            base = synth.HOFS.get(name, 1) if o.startswith("hof:") else (
                synth.OPS_BY_NAME[o][4] if o in synth.OPS_BY_NAME else None)
            if base is None:
                continue
            if o in learned:
                base = learned[o]
            lift = p / max(1e-6, base_p[o])
            adj = 0
            if lift >= 5 and p >= 0.2:
                adj = -2
            elif lift >= 2 and p >= 0.1:
                adj = -1
            elif lift <= 0.33:
                adj = 1
            if p >= 0.45 and lift >= 2.5:
                strong.add(o)
            c = max(1, min(4, base + adj))
            if o.startswith("hof:"):
                hof[name] = c
            else:
                costs[name] = c
        consts = {}
        for c, v in self.consts(ws, exclude=key).items():
            if c == "<pi>":
                consts[math.pi] = 2
            else:
                consts[c] = v
        self.last_probs = ps
        return costs, consts, hof, strong


if __name__ == "__main__":
    import sys
    p = Prior.load()
    print("docs", p.n, "ops", len(p.ops))
    for t in tasks.load("mbpp")[:0] + [t for t in tasks.load("mbpp") if t.split == "dev"][:6]:
        c, k, h = p.costs_for(t)
        print(t.description)
        print("  cheap:", sorted(o for o, v in c.items() if v == 1), sorted(o for o, v in h.items() if v == 1))
        print("  consts:", k)
