"""A value for partial programs and sketches, learned with TD, used to order the search.

Episodes: every search or sketch candidate in a labelled pool is a derivation tree
(its Python AST). The reward arrives at the root: 1 if the finished program was
verified (hidden asserts for MBPP training tasks, agreement with the reference on
40 generated inputs for generated tasks), else 0. A partial program is a subtree;
its state is (operation, parent operation). TD(0) backs the reward up the tree,
root to leaves:  V(root) += a (r - V(root));  V(child) += a (g V(parent) - V(child)).
So a sub-expression is worth what the programs built on it are worth, discounted
by how far it is from the finished program.

Use in the search (bottom-up, so only the operation is known when a term is
built): each operation's value, averaged over its parents, is compared with the
mean value and shifts its base cost by -1/0/+1 ($PLC_OPCOSTS file, read by
prior.py). Sketch families get a value too; sketch.py gives them budget in that
order ($PLC_TD file).

usage: python3.12 td.py POOLS OUT_VALUES.json OUT_OPCOSTS.json [--exclude-families a,b]
"""
import ast
import collections
import json
import sys

import prior
import synth


def op_of(node):
    """The search operation a node stands for (names as in synth.OPS / synth.HOFS)."""
    t = type(node)
    if t is ast.BinOp:
        return prior.BINOPS.get(type(node.op).__name__, ["?"])[0]
    if t is ast.Compare:
        return prior.CMPS.get(type(node.ops[0]).__name__, ["?"])[0]
    if t is ast.BoolOp:
        return "and" if isinstance(node.op, ast.And) else "or"
    if t is ast.UnaryOp:
        return {"USub": "neg", "Not": "not"}.get(type(node.op).__name__, "?")
    if t is ast.IfExp:
        return "ifelse"
    if t is ast.Subscript:
        return "slice" if isinstance(node.slice, ast.Slice) else "index"
    if t is ast.Call:
        f = node.func
        name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "?")
        if node.args and isinstance(node.args[0], ast.GeneratorExp) and name in ("sum", "max", "min", "any", "all"):
            return "hof:" + {"sum": "sum", "max": "maxof", "min": "minof", "any": "any", "all": "all"}[name]
        if any(k.arg == "key" for k in node.keywords):
            return "hof:" + {"sorted": "sortkey", "max": "maxkey", "min": "minkey"}.get(name, "sortkey")
        m = prior.CALLS.get(name)
        return m[0] if m else name
    if t in (ast.ListComp, ast.GeneratorExp):
        return "hof:filter" if node.generators[0].ifs else "hof:map"
    if t in (ast.Name, ast.Constant):
        return t.__name__
    return t.__name__


def episodes(pool_paths, exclude=()):
    import selftrain
    seen = set()
    for pp in pool_paths.split(","):
        for line in open(pp):
            r = json.loads(line)
            if r["key"] in seen:
                continue
            seen.add(r["key"])
            if any(selftrain.family_of(r["key"]).startswith(x) for x in exclude if x):
                continue
            for c in r["cands"]:
                src = c["source"]
                if not src.startswith(("search", "sketch")) or "passed" not in c:
                    continue
                fam = src.split("-")[1] if src.startswith("sketch") else None
                expr = str(c.get("expr") or "")
                if fam:
                    expr = expr.split(":", 1)[-1].split("|")[0]
                try:
                    tree = ast.parse(expr, mode="eval").body
                except SyntaxError:
                    continue
                yield tree, float(bool(c["passed"])), fam


def learn(pool_paths, exclude=(), alpha=0.1, gamma=0.9, epochs=8):
    V = collections.defaultdict(float)
    N = collections.Counter()
    F = collections.defaultdict(float)
    eps = list(episodes(pool_paths, exclude))
    # step size 1/n(state) (sample-average TD): no bias toward the episodes seen last
    FN = collections.Counter()
    for ep in range(epochs):
        import random
        random.Random(ep).shuffle(eps)
        for tree, r, fam in eps:
            if fam and ep == 0:
                FN[fam] += 1
                F[fam] += (r - F[fam]) / FN[fam]
            root = ("ROOT", op_of(tree))
            stack = [(tree, root)]
            N[root] += 1
            V[root] += (r - V[root]) / N[root]
            while stack:
                node, st = stack.pop()
                for ch in ast.iter_child_nodes(node):
                    if not isinstance(ch, ast.expr):
                        continue
                    o = op_of(ch)
                    if o in ("Name", "Constant", "Load"):
                        continue
                    cs = (st[1], o)
                    N[cs] += 1
                    V[cs] += (gamma * V[st] - V[cs]) / N[cs]
                    stack.append((ch, cs))
    for k in N:
        N[k] //= epochs
    return V, N, F, len(eps)


def op_costs(V, N):
    val = collections.defaultdict(list)
    for (parent, op), v in V.items():
        val[op].append((v, N[(parent, op)]))
    means = {op: sum(v * n for v, n in xs) / max(1, sum(n for _, n in xs)) for op, xs in val.items()
             if sum(n for _, n in xs) >= 20}
    if not means:
        return {}, {}
    mu = sum(means.values()) / len(means)
    base = {o[0]: o[4] for o in synth.OPS}
    base.update({"hof:" + h: c for h, c in synth.HOFS.items()})
    out = {}
    for op, m in means.items():
        if op not in base:
            continue
        adj = -1 if m >= 2 * mu else (1 if m <= 0.33 * mu else 0)
        out[op] = max(1, min(4, base[op] + adj))
    return out, means


def main():
    pools, out_v, out_c = sys.argv[1], sys.argv[2], sys.argv[3]
    exclude = ()
    if "--exclude-families" in sys.argv:
        exclude = tuple(sys.argv[sys.argv.index("--exclude-families") + 1].split(","))
    V, N, F, n = learn(pools, exclude)
    costs, means = op_costs(V, N)
    json.dump({"families": dict(F), "ops": means}, open(out_v, "w"), indent=1)
    json.dump(costs, open(out_c, "w"), indent=0)
    top = sorted(means.items(), key=lambda kv: -kv[1])
    print(f"TD over {n} episodes; {len(means)} operations with values")
    print("  highest:", [(k, round(v, 3)) for k, v in top[:10]])
    print("  lowest: ", [(k, round(v, 3)) for k, v in top[-8:]])
    print("  sketch families:", {k: round(v, 3) for k, v in sorted(F.items(), key=lambda kv: -kv[1])})
    print("  cost changes:", {k: v for k, v in costs.items() if v != dict((o[0], o[4]) for o in synth.OPS).get(k, synth.HOFS.get(k[4:]))})


if __name__ == "__main__":
    main()
