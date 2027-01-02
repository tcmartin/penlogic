"""Round 2 corpora: every local source of Python, Rust and maths text, deduplicated by content, with the
held-out packages, crates and problems kept out (same hash split as prep_pool.py, applied by package /
crate name across every venv and registry copy, plus an exact-content check against the held-out files).

Writes /srv/ai/projects/nonneural-lm-data/distill/corpus/{py,rs,math}.txt with " = path = " document headers."""
import os, sys, hashlib, glob, re
OUT = "/srv/ai/projects/nonneural-lm-data/distill/corpus"
HO = "/srv/ai/projects/nonneural-lm-data/distill/heldout"
os.makedirs(OUT, exist_ok=True)
CAP = {"py": 1_500_000_000, "rs": 1_000_000_000, "math": 400_000_000}
held = lambda key, frac: int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 2**32 < frac
# exact content of every held-out document (bodies are stripped in the held-out files)
hbodies = set()
for f in ("code_py", "code_rs", "math_gsm"):
    t = open(f"{HO}/{f}.txt", encoding="utf8").read()
    for d in re.split(r"(?m)^ = .* = \n\n", t):
        if d.strip():
            hbodies.add(hashlib.sha1(d.strip().encode()).digest())
seen = set()
out = {k: open(f"{OUT}/{k}.txt", "w", encoding="utf8") for k in CAP}
size = {k: 0 for k in CAP}
stats = {}
def add(dom, name, body, src):
    b = body.strip()
    if len(b) < 200 or "\n = " in b or b.startswith("= "):
        return
    h = hashlib.sha1(b.encode()).digest()
    if h in seen or h in hbodies:
        stats[src + " dup/held"] = stats.get(src + " dup/held", 0) + 1
        return
    seen.add(h)
    if size[dom] >= CAP[dom]:
        return
    d = f" = {name} = \n\n{b}\n\n"
    out[dom].write(d); size[dom] += len(d.encode())
    stats[src] = stats.get(src, 0) + len(d.encode())
def read(p, maxb=300_000):
    try:
        if os.path.getsize(p) > maxb: return None
        return open(p, encoding="utf8").read()
    except Exception:
        return None
def walk(root, exts, skip=("/.git/", "/node_modules/", "/target/", "/.Trash", "/__pycache__/")):
    for dp, dn, fn in os.walk(root):
        if any(s in dp + "/" for s in skip):
            dn[:] = []
            continue
        for f in fn:
            if f.endswith(exts):
                yield os.path.join(dp, f)

# 1. Python site-packages everywhere (held-out rule by top-level package name)
sps = sorted(set(glob.glob("/srv/ai/venvs/*/lib/python3*/site-packages") + glob.glob(os.path.expanduser("~/anaconda3/lib/python3*/site-packages"))
          + glob.glob(os.path.expanduser("~/anaconda3/envs/*/lib/python3*/site-packages")) + glob.glob(os.path.expanduser("~/Projects/**/.venv*/lib/python3*/site-packages"), recursive=True)
          + glob.glob("/srv/ai/**/.venv*/lib/python3*/site-packages", recursive=True) + glob.glob("/usr/lib/python3*")))
print("python roots", len(sps), flush=True)
for sp in sps:
    for p in walk(sp, (".py",)):
        rel = os.path.relpath(p, sp)
        if held(rel.split("/")[0], 0.05):
            continue
        body = read(p)
        if body: add("py", rel, body, "py site-packages")
    print("py", sp, size["py"], flush=True)
# 2. Rust: cargo registry (held-out rule by crate name), toolchain library source
for p in walk(os.path.expanduser("~/.cargo/registry/src"), (".rs",)):
    rel = os.path.relpath(p, os.path.expanduser("~/.cargo/registry/src")).split("/", 1)[1]
    if held(rel.split("/")[0].rsplit("-", 1)[0], 0.05):
        continue
    body = read(p)
    if body: add("rs", rel, body, "rs cargo registry")
print("rs registry", size["rs"], flush=True)
for lib in glob.glob(os.path.expanduser("~/.rustup/toolchains/*/lib/rustlib/src/rust/library")):
    for p in walk(lib, (".rs",)):
        body = read(p)
        if body: add("rs", "rustlib/" + os.path.relpath(p, lib), body, "rs toolchain library")
# 3. ~/Projects repos and /srv/ai/projects: Python, Rust, Lean, LaTeX (skip venvs and build output)
for root in (os.path.expanduser("~/Projects"), "/srv/ai/projects"):
    for p in walk(root, (".py", ".rs", ".lean", ".tex"), skip=("/.git/", "/node_modules/", "/target/", "/.venv", "/site-packages/", "/__pycache__/", "/.Trash", "/.lake/build/")):
        body = read(p)
        if not body: continue
        rel = os.path.relpath(p, os.path.dirname(root))
        dom = {"py": "py", "rs": "rs"}.get(p.rsplit(".", 1)[1], "math")
        add(dom, rel, body, f"{dom} projects ({p.rsplit('.',1)[1]})")
    print("projects", root, size, flush=True)
# 4. Lean core sources from the elan toolchains (mathlib comes in through the .lake/packages of step 3)
for root in glob.glob(os.path.expanduser("~/.elan/toolchains/*/src/lean")):
    for p in walk(root, (".lean",)):
        body = read(p)
        if body: add("math", "lean/" + os.path.relpath(p, root), body, "math lean core")
# 5. GSM8K training problems (the held-out problems were split off by prep_pool.py)
t = open("/srv/ai/projects/nonneural-lm-data/distill/pool/math_gsm.txt", encoding="utf8").read()
parts = re.split(r"(?m)^ = (Problem \d+) = \n\n", t)
for i in range(1, len(parts), 2):
    add("math", parts[i], parts[i + 1], "math gsm8k train")
for k in out: out[k].close()
print("sizes", size)
for k, v in sorted(stats.items()): print(f"  {k}: {v}")
