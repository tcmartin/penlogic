"""The fast system: an append-only, hash-chained episode store (and a labelled dev store).

Every in-context episode is written once, as one JSON line, whether it was solved or not: examples, query,
the answer given, the program, confidence, leave-one-out counts, whether it is verified, and provenance
(stream, stage, domain, library version). Nothing is ever rewritten; each line carries the sha256 of the
previous line, so a silent edit breaks the chain (`verify()`).

Other modules (parser, ARC solver, router) can use the same store with their own `kind` field: an episode is
any dict with `examples` and `query`; `domain` and `source` say where it came from (INTEGRATION.md).
"""
import hashlib
import json
import os
import time


def plain(v):
    """JSON-safe plain values: tuples -> lists, numpy scalars -> python."""
    if hasattr(v, "tolist") and not isinstance(v, (str, bytes)):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, float) and v.is_integer() and abs(v) < 2 ** 53:
        return v
    return v


class AppendOnlyLog:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.rows = []
        self.last = "0" * 64
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    line = line.rstrip("\n")
                    if line:
                        self.rows.append(json.loads(line))
                        self.last = hashlib.sha256(line.encode()).hexdigest()

    def append(self, row):
        row = dict(plain(row))
        row["n"] = len(self.rows)
        row["prev"] = self.last
        line = json.dumps(row, sort_keys=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")
            f.flush()
        self.last = hashlib.sha256(line.encode()).hexdigest()
        self.rows.append(row)
        return row

    def verify(self):
        prev = "0" * 64
        with open(self.path) as f:
            for i, line in enumerate(f):
                line = line.rstrip("\n")
                r = json.loads(line)
                if r["prev"] != prev or r["n"] != i:
                    return False, i
                prev = hashlib.sha256(line.encode()).hexdigest()
        return True, None

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)


class EpisodeStore(AppendOnlyLog):
    """Episodes: {examples, query, domain, source, stage, answer, refused, confidence, program, kind, loo,
    verified, lib_version, seconds, t}."""

    def add(self, examples, query, answer, domain=None, source="stream", stage=None, lib_version=None, seconds=None, kind="icl",
            text=None):
        a = answer
        loo = list(getattr(a, "loo", (0, 0)) or (0, 0))
        verified = bool(a is not None and not a.refused and a.answer is not None and loo[1] > 0 and loo[0] == loo[1])
        return self.append({
            "kind": kind, "examples": [[x, y] for x, y in examples], "query": query, "domain": domain, "source": source,
            "stage": stage, "answer": getattr(a, "answer", None), "refused": bool(getattr(a, "refused", True)),
            "confidence": float(getattr(a, "confidence", 0.0) or 0.0), "program": getattr(a, "program", "") or "",
            "akind": getattr(a, "kind", "") or "", "loo": loo, "verified": verified, "lib_version": lib_version,
            "seconds": seconds, "t": time.time(), **({"text": text[:600]} if text else {})})

    def verified(self):
        return [r for r in self.rows if r.get("verified")]

    def domains(self):
        return sorted({r.get("domain") for r in self.rows if r.get("domain")})


class DevStore(AppendOnlyLog):
    def add(self, examples, query, answer, domain=None, stage=None):
        return self.append({"examples": [[x, y] for x, y in examples], "query": query, "answer": answer,
                            "domain": domain, "stage": stage, "t": time.time()})
