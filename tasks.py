"""Load HumanEval and MBPP (sanitized test), split dev/held-out, and build
what the solver may see (the prompt) and what only the grader may see (tests).

The solver gets a Task with: bench, task_id, prompt text, function name,
parameter names, optional annotations, docstring, and examples parsed from
the prompt. Hidden tests stay in Task.hidden and are only used by grade().
"""
import ast
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def split_of(bench, task_id):
    h = hashlib.sha256(f"{bench}/{task_id}".encode()).hexdigest()
    return "dev" if int(h[:8], 16) % 2 == 0 else "heldout"


class Example:
    __slots__ = ("args", "kwargs", "out", "cmp")

    def __init__(self, args, out, kwargs=None, cmp="eq"):
        self.args = tuple(args)
        self.kwargs = kwargs or {}
        self.out = out
        self.cmp = cmp  # eq | set | close | truthy | falsy

    def __repr__(self):
        return f"Example({self.args!r} -> {self.out!r}, {self.cmp})"


class Task:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    @property
    def text(self):
        """Natural-language description visible to the solver."""
        return self.description


def _literal(node):
    try:
        return True, ast.literal_eval(node)
    except Exception:
        pass
    # allow simple expressions of literals (e.g. -1.5, 2**3, float('inf'))
    try:
        src = ast.unparse(node)
        if re.fullmatch(r"[\d\s\.\+\-\*/\(\)eE,\[\]]+", src):
            return True, eval(src, {"__builtins__": {}})
    except Exception:
        pass
    return False, None


# ---------------------------------------------------------------- HumanEval

def _balanced(s, i):
    """s[i] == '(' ; return index after the matching ')'."""
    depth = 0
    q = None
    j = i
    while j < len(s):
        c = s[j]
        if q:
            if c == "\\":
                j += 2
                continue
            if c == q:
                q = None
        elif c in "'\"":
            q = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return -1


SEPS = ["==>", "=>", "->", "➞", "→", "==", "=", "should return", "returns", "return",
        "should be", "is", ":"]


def _parse_value_prefix(s):
    """Longest prefix of s that is a Python literal."""
    s = s.strip()
    if not s:
        return False, None
    # try lines progressively, then shrink
    for end in range(len(s), 0, -1):
        frag = s[:end].strip().rstrip(".,;")
        if not frag:
            continue
        if frag[0] not in "-+0123456789.[({'\"TFN" and not frag.startswith(("True", "False", "None")):
            return False, None
        try:
            node = ast.parse(frag, mode="eval").body
        except Exception:
            continue
        ok, v = _literal(node)
        if ok:
            return True, v
    return False, None


def extract_doc_examples(doc, name):
    exs = []
    seen = set()
    lines = doc.split("\n")
    # 1) doctest style
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith(">>>") and name + "(" in ln:
            call = ln[3:].strip()
            k = call.find(name + "(")
            en = _balanced(call, k + len(name))
            if en > 0 and call[en:].strip():
                ex = _mk_example(call[k:en], call[en:].strip().lstrip("=").strip(), name)
                if ex is not None and repr(ex) not in seen:
                    seen.add(repr(ex))
                    exs.append(ex)
                i += 1
                continue
            outl = []
            j = i + 1
            while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith(">>>"):
                outl.append(lines[j].strip())
                j += 1
            ex = _mk_example(call, " ".join(outl), name)
            if ex is not None:
                key = repr(ex)
                if key not in seen:
                    seen.add(key)
                    exs.append(ex)
            i = j
            continue
        i += 1
    # 2) inline styles: name(args) SEP value
    for m in re.finditer(re.escape(name) + r"\s*\(", doc):
        st = m.end() - 1
        en = _balanced(doc, st)
        if en < 0:
            continue
        call = doc[m.start():en]
        rest = doc[en:]
        # skip doctest lines (handled above)
        line_start = doc.rfind("\n", 0, m.start()) + 1
        if doc[line_start:m.start()].strip().startswith(">>>"):
            continue
        r = rest.lstrip().lstrip("#").lstrip()
        sep_found = False
        for sep in SEPS:
            if r.startswith(sep):
                r = r[len(sep):]
                sep_found = True
                break
        if not sep_found:
            continue
        # value may continue to end of line (or next line if empty)
        r = r.lstrip(" \t")
        if r.startswith("\n"):
            r = r.lstrip()
        val_text = r.split("\n")[0]
        ex = _mk_example(call, val_text, name)
        if ex is not None:
            key = repr(ex)
            if key not in seen:
                seen.add(key)
                exs.append(ex)
    # 3) "For x = 1, y = 2 the output should be 3" / "Input: x = 1 Output: 3"
    pat = re.compile(r"(?:\bFor\b|Input:)\s*(.{1,300}?)\s*(?:,?\s*the (?:output|result) should be|Output:)\s*([^\n]{1,300})",
                     re.S)
    for m in pat.finditer(doc):
        a, o = m.group(1).strip().rstrip(","), m.group(2)
        o = o.split("\n")[0]
        call = f"{name}(" + a + ")"
        ex = _mk_example(call, o, name)
        if ex is not None and repr(ex) not in seen:
            seen.add(repr(ex))
            exs.append(ex)
    return exs


def _mk_example(call, out_text, name):
    try:
        node = ast.parse(call.strip(), mode="eval").body
    except Exception:
        return None
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name):
        return None
    args = []
    for a in node.args:
        ok, v = _literal(a)
        if not ok:
            return None
        args.append(v)
    kwargs = {}
    for k in node.keywords:
        ok, v = _literal(k.value)
        if not ok or k.arg is None:
            return None
        kwargs[k.arg] = v
    ok, out = _parse_value_prefix(out_text)
    if not ok:
        # bare string output from doctest without quotes is rare; skip
        return None
    return Example(args, out, kwargs)


def load_humaneval():
    tasks = []
    for line in open(os.path.join(DATA, "humaneval.jsonl")):
        r = json.loads(line)
        prompt = r["prompt"]
        name = r["entry_point"]
        mod = ast.parse(prompt)
        fn = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == name][-1]
        doc = ast.get_docstring(fn) or ""
        params = [a.arg for a in fn.args.args]
        ann = {a.arg: (ast.unparse(a.annotation) if a.annotation else None) for a in fn.args.args}
        ret = ast.unparse(fn.returns) if fn.returns else None
        exs = []
        for e in extract_doc_examples(doc, name):
            if e.kwargs and set(e.kwargs) <= set(params[len(e.args):]):
                e = Example(list(e.args) + [e.kwargs[p] for p in params[len(e.args):] if p in e.kwargs], e.out)
            if not e.kwargs and len(e.args) == len(params):
                exs.append(e)
        tasks.append(Task(
            bench="humaneval", task_id=r["task_id"], split=split_of("humaneval", r["task_id"]),
            prompt=prompt, name=name, params=params, annotations=ann, returns=ret,
            description=doc, examples=exs,
            hidden={"test": r["test"], "entry_point": name},
            _reference=r["canonical_solution"],
        ))
    return tasks


# ---------------------------------------------------------------- MBPP

def parse_assert(src):
    """Return (fname, Example) from an MBPP assert line, or (None, None)."""
    try:
        node = ast.parse(src.strip()).body[0]
    except Exception:
        return None, None
    if not isinstance(node, ast.Assert):
        return None, None
    t = node.test
    cmp = "eq"
    if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not) and isinstance(t.operand, ast.Call):
        call, outv, cmp = t.operand, False, "falsy"
    elif isinstance(t, ast.Call) and isinstance(t.func, ast.Name) and not (
            isinstance(t.func, ast.Attribute)):
        call, outv, cmp = t, True, "truthy"
    elif isinstance(t, ast.Call) and isinstance(t.func, ast.Attribute) and t.func.attr == "isclose":
        call = t.args[0]
        ok, outv = _literal(t.args[1])
        if not ok:
            return None, None
        cmp = "close"
    elif isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq):
        left, right = t.left, t.comparators[0]
        if isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == "set" \
                and len(left.args) == 1 and isinstance(left.args[0], ast.Call):
            call = left.args[0]
            if isinstance(right, ast.Call) and getattr(right.func, "id", None) == "set":
                right = right.args[0] if right.args else ast.Constant(value=[])
            cmp = "set"
        elif isinstance(left, ast.Call):
            call = left
        else:
            return None, None
        ok, outv = _literal(right)
        if not ok:
            return None, None
    else:
        return None, None
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
        return None, None
    args = []
    for a in call.args:
        ok, v = _literal(a)
        if not ok:
            return call.func.id, None
        args.append(v)
    if call.keywords:
        return call.func.id, None
    return call.func.id, Example(args, outv, cmp=cmp)


def mbpp_prompt(r):
    return f'{r["prompt"]}\n{r["test_list"][0]}'


def load_mbpp():
    tasks = []
    for line in open(os.path.join(DATA, "mbpp.jsonl")):
        r = json.loads(line)
        fname, ex = parse_assert(r["test_list"][0])
        if fname is None:
            m = re.search(r"assert\s+(?:not\s+)?(?:set\()?(?:math\.isclose\()?([A-Za-z_]\w*)\(", r["test_list"][0])
            fname = m.group(1) if m else "f"
        # arity from the first assert call
        arity = None
        try:
            for n in ast.walk(ast.parse(r["test_list"][0])):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fname:
                    arity = len(n.args)
                    break
        except Exception:
            pass
        arity = arity if arity is not None else (len(ex.args) if ex else 1)
        params = [f"arg{i}" for i in range(arity)] if arity != 1 else ["arg0"]
        tid = str(r["task_id"])
        tasks.append(Task(
            bench="mbpp", task_id=tid, split=split_of("mbpp", tid),
            prompt=mbpp_prompt(r), name=fname, params=params, annotations={p: None for p in params},
            returns=None, description=r["prompt"], examples=[ex] if ex else [],
            hidden={"tests": r["test_list"], "imports": r["test_imports"]},
            _reference=r["code"],
        ))
    return tasks


def load_blind(path):
    """A blind MBPP-format task file (task_id, text, code, test_list, test_imports); split "blind".
    The solver sees the text and the first assert; the reference code is never used."""
    out = []
    for line in open(path):
        r = json.loads(line)
        fname, ex = parse_assert(r["test_list"][0])
        if fname is None:
            m = re.search(r"assert\s+(?:not\s+)?(?:set\()?(?:math\.isclose\()?([A-Za-z_]\w*)\(", r["test_list"][0])
            fname = m.group(1) if m else "f"
        arity = None
        try:
            for n in ast.walk(ast.parse(r["test_list"][0])):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fname:
                    arity = len(n.args)
                    break
        except Exception:
            pass
        arity = arity if arity is not None else (len(ex.args) if ex else 1)
        params = [f"arg{i}" for i in range(arity)] if arity != 1 else ["arg0"]
        out.append(Task(bench="blind", task_id=str(r["task_id"]), split="blind",
                        prompt=f'{r["text"]}\n{r["test_list"][0]}', name=fname, params=params,
                        annotations={p: None for p in params}, returns=None, description=r["text"],
                        examples=[ex] if ex else [],
                        hidden={"tests": r["test_list"], "imports": r.get("test_imports") or []},
                        _reference=None))
    return out


def load(bench):
    if bench == "blind":
        return load_blind(os.environ["PLC_BLIND"])
    return load_humaneval() if bench == "humaneval" else load_mbpp()


def test_program(task, code):
    """Full program text that runs the hidden tests against `code`."""
    if task.bench == "humaneval":
        return code + "\n\n" + task.hidden["test"] + f"\n\ncheck({task.hidden['entry_point']})\n"
    imports = "\n".join(task.hidden["imports"])
    return imports + "\n" + code + "\n\n" + "\n".join(task.hidden["tests"]) + "\n"


def example_program(task, code):
    """Program that checks `code` against the prompt's own examples only."""
    lines = [code, ""]
    for e in task.examples:
        call = f"{task.name}(" + ", ".join([repr(a) for a in e.args] +
                                           [f"{k}={v!r}" for k, v in e.kwargs.items()]) + ")"
        if e.cmp == "eq":
            lines.append(f"assert {call} == {e.out!r}")
        elif e.cmp == "set":
            lines.append(f"assert set({call}) == set({e.out!r})")
        elif e.cmp == "close":
            lines.append(f"import math\nassert math.isclose({call}, {e.out!r}, rel_tol=0.001)")
        elif e.cmp == "truthy":
            lines.append(f"assert {call}")
        elif e.cmp == "falsy":
            lines.append(f"assert not {call}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- MBPP train splits (training data)

def load_train():
    """MBPP train/validation/prompt tasks as Tasks (bench "mbpp-train"). Training data only:
    the first assert is the visible example, all asserts are the hidden tests."""
    out = []
    for line in open(os.path.join(DATA, "mbpp_train_corpus.jsonl")):
        r = json.loads(line)
        if not r["test_list"]:
            continue
        fname, ex = parse_assert(r["test_list"][0])
        if fname is None:
            continue
        arity = None
        try:
            for n in ast.walk(ast.parse(r["test_list"][0])):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fname:
                    arity = len(n.args)
                    break
        except Exception:
            pass
        arity = arity if arity is not None else (len(ex.args) if ex else 1)
        params = [f"arg{i}" for i in range(arity)] if arity != 1 else ["arg0"]
        tid = str(r["task_id"])
        setup = r.get("test_setup_code") or ""
        out.append(Task(
            bench="mbpp-train", task_id=tid, split="train",
            prompt=f'{r["text"]}\n{r["test_list"][0]}', name=fname, params=params,
            annotations={p: None for p in params}, returns=None, description=r["text"],
            examples=[ex] if ex else [],
            hidden={"tests": r["test_list"], "imports": [setup] if setup else []},
            _reference=r["code"].replace("\r\n", "\n").replace("\t", "    "),
        ))
    return out


def all_examples_of(task):
    """Every parseable assert as an Example (training tasks only; uses hidden tests)."""
    exs = []
    for t in task.hidden.get("tests", []):
        f, e = parse_assert(t)
        if e is not None and f == task.name:
            exs.append(e)
    return exs


if __name__ == "__main__":
    import collections
    for b in ("humaneval", "mbpp"):
        ts = load(b)
        c = collections.Counter(t.split for t in ts)
        ne = collections.Counter((t.split, bool(t.examples)) for t in ts)
        print(b, len(ts), dict(c), "with examples:", dict(ne))
