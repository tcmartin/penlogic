"""Make generated ARC-like tasks, with a concept-level split and the sealed-input leak filter.

    python3 -S gen/make.py stats N              generation rate and acceptance per generator
    python3 -S gen/make.py write SPLIT N OUT    write N tasks of a split (train | heldout) as JSON lines

Split: whole generators are held out (HELD). Chains in the train split never use a held-out generator;
held-out chains always use at least one. A task is dropped if any input grid's sha256 (compact JSON)
is in arc-sealed-input-hashes.txt.
"""
import hashlib, json, sys, time
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gen import concepts as C

SEALED = Path("/home/trevor/Projects/Research/penlogic/arc-sealed-input-hashes.txt")
HELD = {"g_fill_enclosed", "g_inside_frame_points",      # the whole "inside" family
        "g_count_tile", "g_holes_recolor", "g_connect_pairs", "g_period_fill", "g_gravity_objects"}
_LEAK = None


def leak_hashes():
    global _LEAK
    if _LEAK is None:
        _LEAK = set(SEALED.read_text().split())
    return _LEAK


def leaked(task):
    S = leak_hashes()
    return any(hashlib.sha256(json.dumps(p["input"], separators=(",", ":")).encode()).hexdigest() in S
               for p in task["train"] + task["test"])


def gens_for(split):
    names = sorted(C.GENS)
    if split == "train":
        C.CHAIN_EXCLUDE.clear(); C.CHAIN_EXCLUDE.update(HELD); C.CHAIN_REQUIRE.clear()
        return [n for n in names if n not in HELD]
    C.CHAIN_EXCLUDE.clear(); C.CHAIN_REQUIRE.clear(); C.CHAIN_REQUIRE.update(HELD)
    return [n for n in names if n in HELD or n.startswith("chain")]


def stream(split, n, levels=(0, 1, 2, 3), start=0, stats=None, noise=0.03, chain_weight=1):
    names = gens_for(split)
    names = names + [x for x in names if x.startswith("chain")] * (chain_weight - 1)
    i = start
    out = 0
    while out < n:
        name = names[i % len(names)]
        level = levels[(i // len(names)) % len(levels)]
        seed = f"{split}{i}"
        i += 1
        t = C.make_task(name, level, seed, noise=noise if (i % 3 == 0) else 0.0)
        if stats is not None:
            stats[name, "tried"] += 1
        if t is None:
            continue
        if leaked(t):
            if stats is not None:
                stats["leak", "dropped"] += 1
            continue
        if stats is not None:
            stats[name, "ok"] += 1
        t["id"] = f"{split}-{name}-{level}-{seed}"
        out += 1
        yield t


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stats":
        st = Counter()
        t0 = time.process_time()
        n = int(sys.argv[2])
        k = sum(1 for _ in stream("train", n, stats=st)) + sum(1 for _ in stream("heldout", n // 4, stats=st))
        dt = time.process_time() - t0
        print(f"{k} tasks in {dt:.1f} CPU-s ({k/dt:.0f}/s)")
        for name in sorted(C.GENS):
            print(f"  {name:26s} {C.GENS[name][0]:11s} ok {st[name,'ok']:5d} / {st[name,'tried']:5d}")
        print("leak drops", st["leak", "dropped"])
    elif cmd == "write":
        split, n, outp = sys.argv[2], int(sys.argv[3]), sys.argv[4]
        start = int(sys.argv[5]) if len(sys.argv) > 5 else 0
        hard = "--hard" in sys.argv
        with open(outp, "w") as w:
            for t in stream(split, n, start=start, levels=(1, 2, 3) if hard else (0, 1, 2, 3), chain_weight=4 if hard else 1,
                            noise=0.05 if hard else 0.03):
                w.write(json.dumps(t, separators=(",", ":")) + "\n")
