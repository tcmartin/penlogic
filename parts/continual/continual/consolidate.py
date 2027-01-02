"""Sleep: turn verified episodes into a new library version, and commit it only if the replay gate passes.

Steps (MAP-continual.md section 1): mine recurring op chains from verified programs, anti-unify chains that
differ in one slot and lift constants in op names to parameters, lift sequence programs across domains through
typed carriers, update cost priors from counts, rank candidates by description-length gain under a size cap,
then gate: replay held-back stored episodes (as leave-one-out tasks with known answers) from every domain seen so
far, plus every dev task. No domain may lose a right answer or gain a wrong one. Failed gate -> drop the entries
the regressions used and retry; after the last retry, roll back (keep the current version).
"""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict

from .engine import split_program, freeze, kind
from .library import CARRIERS, PROBES, Version

MAX_ACTIVE = 120         # library size cap (ops contributed, templates count their fillers)
MIN_SUPPORT = 2          # a chain must appear in at least this many verified training episodes
REPLAY_PER_DOMAIN = 10   # held-back stored episodes replayed per domain at the gate
MAX_FILLERS = 10
PRUNE_CHANCES = 24       # freeze-1 only (pruning of unused entries was removed in freeze-2)


def part_bits(p, version=None):
    from .engine import C
    if version is not None and p in version.bits:
        return version.bits[p]
    return C._bits_part(p)


def held_back(row):
    """A fixed quarter of stored episodes never feeds mining; it is kept for the replay gate."""
    h = hashlib.sha256(json.dumps([row["examples"], row["query"]], sort_keys=True).encode()).digest()
    return h[0] % 4 == 0


def episode_key(examples, query):
    return hashlib.sha256(json.dumps([examples, query], sort_keys=True, default=list).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- mining
def programs_of(rows, lib):
    """Verified, not held back -> list of (parts in application order, domain). Word-solver programs that are
    not chains of known ops count for priors only (parts flagged)."""
    out = []
    seen = set()
    for r in rows:
        if not r.get("verified") or held_back(r):
            continue
        k = episode_key(r["examples"], r["query"])
        if k in seen:
            continue
        seen.add(k)
        parts = split_program(r["program"])
        out.append((parts, r.get("domain"), r["program"]))
    return out


def known(p, lib):
    return p.startswith(("lib:", "synth:")) or p in lib.registry


def mine(progs, lib):
    """Contiguous sub-chains (length >= 2) of known ops, optionally ending in one fitted step."""
    support = defaultdict(set)
    doms = defaultdict(set)
    for i, (parts, dom, _) in enumerate(progs):
        n = len(parts)
        for a in range(n):
            for b in range(a + 2, n + 1):
                sub = parts[a:b]
                ops_ = sub[:-1] if sub[-1].startswith("fit:") else sub
                if not all(known(p, lib) for p in ops_) or any(p.startswith("fit:") for p in ops_):
                    continue
                if sub[-1].startswith("fit:") and (a != 0 or b != n):
                    continue  # macro-fitters only from whole programs that end in a fit
                support[tuple(sub)].add(i)
                doms[tuple(sub)].add(dom)
    return support, doms


def entry_bits(uses, total):
    return max(3.0, min(12.0, 2.0 + math.log2(max(1.0, total) / max(1.0, uses))))


def template_of(name):
    return re.sub(r"-?\d+", "#", name)


def in_kind(lib, p):
    if p.startswith("synth:"):
        return "list"
    if p.startswith("lib:"):
        e = lib.entries[p[4:].split("[")[0]]
        return lib.target_kind(e)
    r = lib.registry.get(p)
    return r[0] if r else None


def candidates(progs, lib, version):
    """-> list of candidate entries (dicts without id) with a description-length gain."""
    support, doms = mine(progs, lib)
    total = max(1, len(progs))
    cands = []
    for sub, eps in support.items():
        s = len(eps)
        if s < MIN_SUPPORT:
            continue
        fit = sub[-1][4:] if sub[-1].startswith("fit:") else None
        parts = list(sub[:-1]) if fit else list(sub)
        bits_parts = sum(part_bits(p, version) for p in sub)
        eb = entry_bits(s, total)
        gain = s * (bits_parts - eb) - bits_parts  # DreamCoder-style: rewritten programs + the definition
        if gain <= 0:
            continue
        home = in_kind(lib, parts[0]) if parts else None
        if home is None:
            continue
        cands.append({"parts": parts, "fit": fit, "home": home, "carrier": None, "template": None,
                      "origin": {"support": s, "domains": sorted(d for d in doms[sub] if d), "gain": round(gain, 2),
                                 "bits": round(eb, 2)}})
    # anti-unification: known-op chains of equal length that differ in exactly one slot
    chains = [tuple(k) for k in support if not k[-1].startswith("fit:")]
    bylen = defaultdict(list)
    for c in chains:
        bylen[len(c)].append(c)
    tmpl = {}
    for n, cs in bylen.items():
        for slot in range(n):
            groups = defaultdict(set)
            for c in cs:
                groups[c[:slot] + ("?",) + c[slot + 1:]].add(c[slot])
            for pat, fills in groups.items():
                kinds_ = {in_kind(lib, f) for f in fills}
                if len(fills) < 2 or len(kinds_) != 1:
                    continue
                eps = set()
                for f in fills:
                    eps |= support[pat[:slot] + (f,) + pat[slot + 1:]]
                if len(eps) < MIN_SUPPORT:
                    continue
                tmpl[(pat, slot)] = (set(fills), eps)
    # constant lifting: an op name with a number in it stands for its siblings (rotate1 -> rotate1..3)
    for c in chains:
        for slot, p in enumerate(c):
            if re.search(r"\d", p) and not p.startswith("lib:"):
                t = template_of(p)
                sib = sorted(q for q in lib.registry if template_of(q) == t and lib.registry[q][0] == lib.registry[p][0])
                if 2 <= len(sib) <= MAX_FILLERS and len(support[c]) >= MIN_SUPPORT:
                    pat = c[:slot] + ("?",) + c[slot + 1:]
                    fills, eps = tmpl.get((pat, slot), (set(), set()))
                    tmpl[(pat, slot)] = (fills | set(sib), eps | support[c])
    for (pat, slot), (fills, eps) in tmpl.items():
        if len(pat) == 1 and False:
            continue
        fills = sorted(fills)[:MAX_FILLERS]
        s = len(eps)
        parts = list(pat)
        parts[slot] = fills[0]
        home = in_kind(lib, parts[0])
        if home is None or len(pat) < 2:
            continue
        eb = entry_bits(s, total) + math.log2(len(fills))
        bits_parts = sum(part_bits(p, version) for p in parts)
        gain = s * (bits_parts - eb) - bits_parts
        if gain <= 0:
            continue
        cands.append({"parts": parts, "fit": None, "home": home, "carrier": None,
                      "template": {"slot": slot, "fillers": fills},
                      "origin": {"support": s, "gain": round(gain, 2), "bits": round(eb, 2), "anti_unified": True}})
    return cands


def single_op_uses(progs, lib):
    c = Counter()
    doms = defaultdict(set)
    for parts, dom, _ in progs:
        for p in set(parts):
            if known(p, lib) and not p.startswith("fit:"):
                c[p] += 1
                doms[p].add(dom)
    return c, doms


_SIGS = {}


def signature(fn, tk):
    out = []
    for p in PROBES[tk] + EXTRA_PROBES.get(tk, []):
        try:
            r = fn(freeze(p))
        except Exception:
            r = None
        out.append(repr(freeze(r)) if r is not None else None)
    return tuple(out)


EXTRA_PROBES = {
    "str": ["mississippi", "abcdefg", "zzyx", "qwerty"],
    "int": [120, 98765, 4004, 31],
    "list": [(5, 5, 1, 9, 0, 2), (1, 2, 3, 4, 5, 6, 7), (8, 1)],
    "grid": [((0, 0, 3, 3), (1, 0, 0, 2), (4, 4, 0, 0), (0, 9, 9, 0))],
}


def known_signatures(lib, tk):
    """Behaviour signatures of every base op (and active entry) of kind tk on fixed probes."""
    if tk not in _SIGS:
        sigs = set()
        for name, (k, fn, c) in lib.registry.items():
            if k == tk:
                sigs.add(signature(fn, tk))
        _SIGS[tk] = sigs
    return _SIGS[tk]


ORDER_TOKENS = ("argmax", "argmin", "sortby", "groupby", "sort", "max", "min", '"gt"', '"lt"', "gt_", "lt_", "mean",
                "is_max", '"value"', "accumulate")
PROVISIONAL_BITS = 2.0   # round 3: extra description bits for a lifted entry with no verified use in its target domain


def compares_elements(entry):
    """Does the entry order or compare its elements? Then it must not be lifted onto grid rows taken as elements
    (grid.seq): a tuple of cells has no natural order, and lexicographic order coincides with other rules by chance
    (stream 2: "move the largest to the front" answered "move the fullest row to the top" wrongly)."""
    txt = json.dumps(entry.get("parts")) + str(entry.get("fit") or "")
    return any(t in txt for t in ORDER_TOKENS)


def lift(entry, lib, transfer):
    """Lifted variants of a known-op entry through every carrier whose home is the entry's kind, admitted when
    the lifted function runs on the target kind's probes and changes at least one of them."""
    out = []
    if entry.get("fit") or entry.get("carrier") or entry.get("template"):
        return out
    base_fn = lib.entry_fn(entry)
    if base_fn is None:
        return out
    for cname, (home, tk, wrap) in CARRIERS.items():
        if home != entry["home"]:
            continue
        if cname == "grid.seq" and compares_elements(entry):
            continue  # round 3: safe lifting (typing rule)
        g = wrap(base_fn)
        ok, changed = 0, 0
        for p in PROBES[tk]:
            try:
                r = g(freeze(p))
            except Exception:
                r = None
            if r is not None:
                ok += 1
                changed += r != freeze(p)
        if ok >= 2 and changed >= 1:
            sig = signature(g, tk)
            known_s = known_signatures(lib, tk)
            if sig in known_s:
                continue  # behaves like an op the target domain already has: nothing new to add
            # (freeze-2 also added the lifted op's own signature to this set, so after a gate rollback the same lift
            # could never be proposed again; duplicates are now caught by Library.add_entry instead)
            src = ",".join(entry.get("origin", {}).get("domains", [])) or entry["home"]
            out.append({"parts": list(entry["parts"]), "fit": None, "home": entry["home"], "carrier": cname,
                        "template": None, "source": entry.get("id"),
                        "origin": {"lifted_from": entry.get("id"), "carrier": cname, "to": tk,
                                   "p_transfer": round(transfer_p(transfer, entry["home"], tk), 3)}})
    return out


def transfer_p(transfer, src, dst):
    s, n = transfer.get(f"{src}>{dst}", [0, 0])
    return (s + 1.0) / (n + 4.0)  # Beta(1, 3): a lift is useful a quarter of the time until counts say otherwise


# ---------------------------------------------------------------- priors from counts
def priors(progs, lib, lib_entries_active, transfer):
    """Search costs and description bits from use counts in verified programs (sufficient statistics: counts)."""
    use = Counter()
    for parts, _, _ in progs:
        for p in parts:
            use[p] += 1
    costs, bits = {}, {}
    if use:
        top = math.log1p(max(use.values()))
        for p, u in use.items():
            if p.startswith("lib:"):
                continue
            if p.startswith("fit:"):
                from .engine import C
                f = C.FITTERS.get(p[4:])
                if f is not None:
                    costs[p] = max(0.0, f[1] - 0.02 * math.log1p(u) / top)
                continue
            r = lib.registry.get(p)
            if r is None:
                continue
            costs[p] = max(0.0, r[2] - 0.02 * math.log1p(u) / top)
    total = max(1, len(progs))
    for eid in lib_entries_active:
        e = lib.entries[eid]
        s = e.get("origin", {}).get("support", 1)
        u = use.get("lib:" + eid, 0) + sum(v for k, v in use.items() if k.startswith("lib:%s[" % eid))
        eb = entry_bits(s + u, total + u)
        if e.get("carrier"):
            src_e = lib.entries.get(e.get("source") or "", {})
            eb = max(eb, (src_e.get("origin", {}) or {}).get("bits", eb))
            eb += -math.log2(transfer_p(transfer, e["home"], lib.target_kind(e)))
            if u == 0:
                eb += PROVISIONAL_BITS  # round 3: provisional until a verified use in the target domain
        if e.get("template"):
            eb += math.log2(len(e["template"]["fillers"]))
        for name in lib.names(e):
            bits[("fit:" if e.get("fit") else "") + name] = round(eb, 3)
    return costs, bits


def transfer_counts(rows, lib):
    """(home > target kind) -> [programs that used a lifted entry, lifted entries ever active]"""
    t = defaultdict(lambda: [0, 0])
    used = set()
    for r in rows:
        if r.get("verified"):
            for p in split_program(r["program"]):
                if p.startswith("lib:"):
                    used.add(p[4:].split("[")[0])
    for eid, e in lib.entries.items():
        if e.get("carrier"):
            k = f"{e['home']}>{lib.target_kind(e)}"
            t[k][1] += 1
            t[k][0] += eid in used
    return dict(t)


def ops_in(prog):
    return {p[4:].split("[")[0] for p in split_program(prog) if p.startswith("lib:")} | \
           {p[8:].split("[")[0] for p in split_program(prog) if p.startswith("fit:lib:")}
