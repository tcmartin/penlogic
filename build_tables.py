"""Pack the grammar's regex and word tables (tables.txt, edited by hand) into tables.z, which the grammar reads.

    python3 -S build_tables.py            tables.txt -> tables.z
    python3 -S build_tables.py --dump     write tables.txt from the tables the grammar has loaded now

Same encoding as relations.z: text sections, zlib-packed. A section starts with "=NAME"; each line is one
entry, fields separated by a tab (pattern, then replacement or key). Word sets are one line of words.
"""
import sys, zlib
from pathlib import Path

HERE = Path(__file__).parent


def dump():
    sys.path.insert(0, str(HERE))
    import asks, spot, flow
    out = ["=MEM"] + [f"{k}\t{p}" for p, k in asks.MEM]
    out += ["=MEMQ"] + [f"{p}\t{r}" for p, r in asks.MEMQ]
    learned = {spot.re.escape(p) for p, _ in spot.TAB.get("CUES", [])}
    out += ["=REWRITE"] + [f"{p}\t{r}" for p, r in spot.REWRITE if isinstance(r, str) and p[2:-2] not in learned]
    out += ["=CONTEXT"] + flow.CONTEXT
    for name, ws in (("STOPN", asks.STOPN), ("TOOLFRAME", flow.TOOLFRAME), ("FILLER", flow.FILLER)):
        out += ["=" + name, " ".join(sorted(ws))]
    (HERE / "tables.txt").write_text("\n".join(out) + "\n")


def build():
    """tables.txt, plus the learned ignorable words (learned_ignore.json, learn_ignore.py) as section IGNORE."""
    import json
    txt = (HERE / "tables.txt").read_text().rstrip("\n")
    for name, f in (("IGNORE", "learned_ignore.json"), ("BLOCK", "learned_block.json")):  # learned word lists
        if (HERE / f).exists():
            txt += f"\n={name}\n" + " ".join(json.loads((HERE / f).read_text()))
    txt += "\n=J\n" + "\n".join(f"{f}\t{(HERE / f).read_text().strip()}" for f in ("learned_rules.json", "learned_lexicon.json", "learned_words.json"))
    if (HERE / "learned_cues.json").exists():  # learned phrase mappings (learn_cues.py, learn_reward.py)
        txt += "\n=CUES\n" + "\n".join(f"{p}\t{q}" for p, q in json.loads((HERE / "learned_cues.json").read_text()))
    (HERE / "tables.z").write_bytes(zlib.compress((txt + "\n").encode(), 9))


if __name__ == "__main__":
    dump() if "--dump" in sys.argv else build()
