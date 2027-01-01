"""Specifications from the description.

Mining: run each training task's reference solution on generated inputs
(verify.make_inputs, from the visible example only, as at answer time) and
record which properties it satisfies on every input (verify.profile).

Learning: a naive-Bayes table P(property holds | description words), fitted
on the mined profiles, with the same smoothing as prior.py. At answer time
`SpecModel.predict(task)` gives, for every property, the probability that a
correct program satisfies it. Properties that the visible example itself
violates are dropped.

usage: python3.12 specs.py mine OUT.jsonl     (training + dev references)
       python3.12 specs.py eval OUT.jsonl     (leave-one-out AUC per property)
"""
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import prior
import tasks
import verify

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "data", "spec_mined.jsonl")


def training_tasks(include_dev=True):
    out = list(tasks.load_train())
    if include_dev:
        for b in ("mbpp", "humaneval"):
            out += [t for t in tasks.load(b) if t.split == "dev"]
    return out


def ref_code(task):
    if task.bench == "humaneval":
        return task.prompt + task._reference
    return task._reference


def ex_type(task):
    e = task.examples[0]
    return verify.tsig(e.out)


def mine_one(task):
    if not task.examples:
        return None
    inputs = verify.make_inputs(task.examples, n=36, seed=0)
    prefix = "\n".join(task.hidden.get("imports", [])) + "\n" if task.bench != "humaneval" else ""
    res = verify.run_behaviour(task.name, [ref_code(task)], inputs, idem=True, prefix=prefix)
    outs, again = res[0]
    if outs == ["!LOAD"]:
        return None
    prof = verify.profile(inputs, outs, again, ex_out=ex_type(task))
    holds = {}
    for p in verify.PROPS:
        h = verify.holds(prof, p)
        if h is not None:
            holds[p] = h
    return {"key": f"{task.bench}/{task.task_id}", "words": sorted(prior.words(task.description, task.name)),
            "holds": holds, "err": prof["_err"]}


def mine(out_path, workers=4):
    ts = training_tasks()
    with open(out_path, "w") as fh, ThreadPoolExecutor(workers) as ex:
        for r in ex.map(mine_one, ts):
            if r:
                fh.write(json.dumps(r) + "\n")


class SpecModel:
    def __init__(self, rows):
        self.rows = rows
        self.n = {}       # prop -> applicable count
        self.h = {}       # prop -> holds count
        self.wn = {}      # (prop, w) -> applicable count with word
        self.wh = {}      # (prop, w) -> holds count with word
        for r in rows:
            self._add(r, 1)

    def _add(self, r, s):
        for p, ok in r["holds"].items():
            self.n[p] = self.n.get(p, 0) + s
            self.h[p] = self.h.get(p, 0) + s * ok
            for w in r["words"]:
                k = (p, w)
                self.wn[k] = self.wn.get(k, 0) + s
                self.wh[k] = self.wh.get(k, 0) + s * ok

    @classmethod
    def load(cls, path=DATA_FILE):
        rows = [json.loads(l) for l in open(path)]
        return cls(rows)

    def prob(self, p, ws, lam=0.5, a=2.0):
        n, h = self.n.get(p, 0), self.h.get(p, 0)
        if n == 0:
            return 0.5
        base = (h + 0.5) / (n + 1)
        logit = math.log(base / (1 - base))
        for w in ws:
            nw = self.wn.get((p, w), 0)
            if nw <= 0:
                continue
            hw = self.wh.get((p, w), 0)
            # likelihood ratio of seeing w among holders vs non-holders
            lr = math.log((hw + a * nw / n) / (h + a)) - math.log((nw - hw + a * nw / n) / (n - h + a))
            logit += lam * max(-3.0, min(3.0, lr))
        return 1 / (1 + math.exp(-logit))

    def base(self, p):
        n, h = self.n.get(p, 0), self.h.get(p, 0)
        return (h + 0.5) / (n + 1)

    def predict(self, task, exclude_key=None):
        """{prop: P(correct program satisfies prop)} for properties the examples allow."""
        ws = prior.words(task.description, task.name)
        row = None
        if exclude_key:
            row = next((r for r in self.rows if r["key"] == exclude_key), None)
            if row:
                self._add(row, -1)
        try:
            out = {}
            for p in verify.PROPS:
                if p in ("type",):
                    continue
                if not verify.example_ok(task.examples, p):
                    continue
                out[p] = self.prob(p, ws)
            out["__base"] = {p: self.base(p) for p in out}
            return out
        finally:
            if row:
                self._add(row, 1)


def auc(pairs):
    pos = [s for s, y in pairs if y]
    neg = [s for s, y in pairs if not y]
    if not pos or not neg:
        return None
    c = 0.0
    for s in pos:
        for t in neg:
            c += 1 if s > t else (0.5 if s == t else 0)
    return c / (len(pos) * len(neg))


def evaluate(path):
    m = SpecModel.load(path)
    by = {}
    for r in m.rows:
        m._add(r, -1)
        for p, ok in r["holds"].items():
            by.setdefault(p, []).append((m.prob(p, set(r["words"])), ok))
        m._add(r, 1)
    print(f"{'property':14} {'n':>5} {'holds':>6} {'AUC':>6}")
    for p in verify.PROPS:
        if p in by:
            a = auc(by[p])
            n = len(by[p])
            print(f"{p:14} {n:5d} {sum(y for _, y in by[p]) / n:6.2f} {a if a is None else round(a, 3)!s:>6}")


if __name__ == "__main__":
    if sys.argv[1] == "mine":
        mine(sys.argv[2] if len(sys.argv) > 2 else DATA_FILE)
    else:
        evaluate(sys.argv[2] if len(sys.argv) > 2 else DATA_FILE)
