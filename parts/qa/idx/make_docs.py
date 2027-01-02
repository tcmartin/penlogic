"""Render local documentation into the same ' = Title = ' text format as the Wikipedia shards.

Sources: man pages in sections 1, 5, 7, 8 (rendered with man, no hyphenation or justification, very wide
lines so each paragraph is one line) and Python standard-library docstrings (pydoc plain text).
Output: one text file, indexed separately by qaidx as the "docs" index.
"""
import os, re, subprocess, sys, pydoc, pkgutil, io, contextlib, warnings

out_path = sys.argv[1]
out = open(out_path, "w", encoding="utf8")
env = dict(os.environ, MANWIDTH="3000", MAN_KEEP_FORMATTING="0", LC_ALL="C.UTF-8")
n = 0
for sec in ("1", "8", "5", "7"):
    d = f"/usr/share/man/man{sec}"
    for fn in sorted(os.listdir(d)):
        name = re.sub(r"\.(gz|bz2|xz)$", "", fn)
        name = re.sub(r"\." + sec + r"\w*$", "", name)
        path = os.path.join(d, fn)
        try:
            r = subprocess.run(["man", "--nh", "--nj", "-l", path], env=env, capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            continue
        txt = r.stdout.decode("utf8", "replace")
        txt = re.sub(r".\x08", "", txt)
        txt = re.sub(r"\x1b\[[0-9;]*m", "", txt)
        lines = [l.rstrip() for l in txt.splitlines()]
        if len(lines) < 5:
            continue
        # drop the running header/footer lines
        body = "\n".join(lines[1:-1])
        body = re.sub(r"\n{3,}", "\n\n", body)
        out.write(f" = {name}({sec}) = \n\n{body.strip()}\n\n")
        n += 1
        if n % 500 == 0:
            print("man pages", n, flush=True)
print("man pages", n, flush=True)

warnings.simplefilter("ignore")
skip = {"antigravity", "this", "idlelib", "tkinter", "turtle", "turtledemo", "lib2to3", "test", "ensurepip", "pydoc_data"}
mods = sorted(m for m in sys.stdlib_module_names if not m.startswith("_") and m not in skip) if hasattr(sys, "stdlib_module_names") else []
if not mods:
    import sysconfig
    std = sysconfig.get_paths()["stdlib"]
    mods = sorted({m.name for m in pkgutil.iter_modules([std]) if not m.name.startswith("_") and m.name not in skip})
k = 0
for m in mods:
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            mod = __import__(m)
            txt = pydoc.render_doc(mod, renderer=pydoc.plaintext)
    except BaseException:
        continue
    txt = re.sub(r".\x08", "", txt)
    # unwrap: keep blank-line paragraphs, collapse hard-wrapped lines inside indented blocks
    paras = re.split(r"\n\s*\n", txt)
    body = "\n\n".join(" ".join(l.strip() for l in p.splitlines() if l.strip()) for p in paras if p.strip())
    out.write(f" = Python module {m} = \n\n{body}\n\n")
    k += 1
print("python modules", k, flush=True)
out.close()
