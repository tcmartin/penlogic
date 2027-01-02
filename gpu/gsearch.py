"""Brute-force batched program search on the GPU over the ops in tdsl.py.

For a chunk of tasks, every program of up to D ops is applied to every grid of every task at once
(no deduplication), then checked against all demonstration outputs with a per-task colour map, as in
arcsolve/search.py. Returns, per task, the solving programs of the smallest depth (op names) and their
test predictions.

    python3 gpu/gsearch.py bench TASKS.jsonl N DEPTH [cuda|cpu]
    python3 gpu/gsearch.py solve TASKS.jsonl OUT.jsonl DEPTH [cuda|cpu]
"""
import json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpu import tdsl

S, PAD = tdsl.S, tdsl.PAD
OPS = tdsl.OPS
CHUNK_STATES = 4000


class Chunk:
    def __init__(self, tasks, dev):
        grids, tid, demo, tgt_idx = [], [], [], []
        targets = []
        for t, task in enumerate(tasks):
            for p in task["train"]:
                grids.append(p["input"]); tid.append(t); demo.append(True); tgt_idx.append(len(targets))
                targets.append(p["output"])
            for p in task["test"]:
                grids.append(p["input"]); tid.append(t); demo.append(False); tgt_idx.append(-1)
        self.T = len(tasks)
        self.X, self.H, self.W = tdsl.to_batch(grids, dev)
        self.tid = torch.tensor(tid, device=dev)
        self.demo = torch.tensor(demo, device=dev)
        TX, TH, TW = tdsl.to_batch(targets, dev)
        idx = torch.tensor([max(i, 0) for i in tgt_idx], device=dev)
        self.TX, self.TH, self.TW = TX[idx], TH[idx], TW[idx]
        self.G = len(grids)
        self.dev = dev


def check(ch, X, H, W, ok, C):
    """X: [C*G, S, S] states for C programs. Returns bool [C, T]: program fits all demos of task."""
    G, T = ch.G, ch.T
    X = X.view(C, G, S, S)
    H, W, ok = H.view(C, G), W.view(C, G), ok.view(C, G)
    shape_ok = ok & (H == ch.TH.view(1, G)) & (W == ch.TW.view(1, G))
    demo = ch.demo.view(1, G)
    bad_demo = (demo & ~shape_ok).long()
    task_bad = torch.zeros(C, T, device=ch.dev, dtype=torch.long)
    task_bad.scatter_add_(1, ch.tid.view(1, G).expand(C, G), bad_demo)
    test_bad = torch.zeros(C, T, device=ch.dev, dtype=torch.long)
    test_bad.scatter_add_(1, ch.tid.view(1, G).expand(C, G), (~demo & ~ok).long())
    # colour map: histogram of (state colour, target colour) over demo cells, per program and task
    use = (demo & shape_ok).view(C, G, 1, 1) & tdsl.valid_mask(ch.TH, ch.TW).view(1, G, S, S)
    a = X.long().clamp(max=PAD)
    b = ch.TX.long().view(1, G, S, S).clamp(max=9)
    key = ((torch.arange(C, device=ch.dev).view(C, 1, 1, 1) * T + ch.tid.view(1, G, 1, 1)) * 16 + a) * 10 + b
    hist = torch.zeros(C * T * 160, device=ch.dev, dtype=torch.int32)
    hist.scatter_add_(0, key[use], torch.ones(int(use.sum()), device=ch.dev, dtype=torch.int32))
    hist = hist.view(C, T, 16, 10)
    consistent = ((hist > 0).sum(-1) <= 1).all(-1)
    return consistent & (task_bad == 0) & (test_bad == 0)


def search(tasks, dev, depth=2, chunk_progs=None):
    ch = Chunk(tasks, dev)
    G = ch.G
    if chunk_progs is None:
        chunk_progs = max(1, CHUNK_STATES // G)
    found = [None] * ch.T
    evals = 0
    frontier = [((), ch.X, ch.H, ch.W, torch.ones(G, dtype=torch.bool, device=dev))]
    ident = check(ch, ch.X, ch.H, ch.W, frontier[0][4], 1)[0]
    for t in torch.nonzero(ident).flatten().tolist():
        found[t] = [()]
    for d in range(1, depth + 1):
        nxt = []
        last = d == depth
        # process parents in groups so one op runs on many states at once
        for i in range(0, len(frontier), chunk_progs):
            grp = frontier[i:i + chunk_progs]
            C = len(grp)
            PX = torch.cat([g[1] for g in grp]); PH_ = torch.cat([g[2] for g in grp]); PW = torch.cat([g[3] for g in grp])
            Pok = torch.cat([g[4] for g in grp])
            for name, op in OPS:
                X, H, W, ok = op(PX, PH_, PW)
                ok = ok & Pok
                evals += C * G
                fit = check(ch, X, H, W, ok, C)
                if fit.any():
                    for c, t in torch.nonzero(fit).tolist():
                        prog = grp[c][0] + (name,)
                        if found[t] is None:
                            found[t] = [prog]
                        elif len(found[t][0]) == d and len(found[t]) < 4:
                            found[t].append(prog)
                if not last:
                    for c in range(C):
                        sl = slice(c * G, (c + 1) * G)
                        nxt.append((grp[c][0] + (name,), X[sl], H[sl], W[sl], ok[sl]))
        frontier = nxt
    return found, evals


def load(path, n=None):
    out = []
    with open(path) as f:
        for line in f:
            out.append(json.loads(line))
            if n and len(out) >= n:
                break
    return out


def safe_search(tasks, dev, depth):
    """Search; on GPU out-of-memory (other jobs share the card) split the batch and retry; give up on a
    single task that does not fit."""
    try:
        return search(tasks, dev, depth)[0]
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(tasks) == 1:
            return [None]
        h = len(tasks) // 2
        return safe_search(tasks[:h], dev, depth) + safe_search(tasks[h:], dev, depth)


def solve_stream(split, n, start, depth, dev, out, per=12, hard=False):
    """Generate tasks on the fly (gen/make.py stream) and record every task's smallest fitting programs."""
    from gen.make import stream
    t0 = time.time()
    done = fitted = 0
    buf = []
    with open(out, "a") as w:
        it = stream(split, n, start=start, levels=(1, 2, 3) if hard else (0, 1, 2, 3), chain_weight=4 if hard else 1)
        for t in it:
            buf.append(t)
            if len(buf) < per:
                continue
            found = safe_search(buf, dev, depth)
            for task, f in zip(buf, found):
                w.write(json.dumps({"id": task["id"], "gen": task["gen"], "level": task["level"],
                                    "programs": [list(p) for p in f] if f else None}) + "\n")
                fitted += f is not None
            done += len(buf)
            buf = []
            if done % (per * 50) == 0:
                w.flush()
                print(f"{done} tasks, {fitted} with fitting programs, {time.time() - t0:.0f} s", flush=True)
    print(f"done: {done} tasks, {fitted} with fitting programs, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stream":
        # stream SPLIT N START DEPTH OUT [--hard]
        solve_stream(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), "cuda", sys.argv[6],
                     hard="--hard" in sys.argv)
    if cmd == "bench":
        tasks = load(sys.argv[2], int(sys.argv[3]))
        depth = int(sys.argv[4])
        dev = sys.argv[5] if len(sys.argv) > 5 else "cuda"
        per = int(sys.argv[6]) if len(sys.argv) > 6 else 16
        t0 = time.time()
        solved = ev = 0
        for i in range(0, len(tasks), per):
            f, e = search(tasks[i:i + per], dev, depth)
            solved += sum(x is not None for x in f)
            ev += e
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        mem = torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else 0
        print(f"{dev} depth {depth}: {len(tasks)} tasks in {dt:.1f} s ({len(tasks)/dt:.2f} tasks/s), "
              f"{ev/dt/1e6:.2f} M grid-evals/s, fitting programs found for {solved}, peak GPU {mem:.0f} MB")
