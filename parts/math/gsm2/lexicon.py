"""Grow the gain / loss verb lists from word neighbours read out of four language models'
embeddings (penlogic/public/weights-neighbors.json, read only).

Label propagation: a neighbour joins a class when its own neighbours vote for that class
much more than for the other one, so antonyms that sit close in embedding space
("bought" / "sold") do not cross over.
usage: lexicon.py OUT.json"""
import json, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from state import GAIN, LOSS, GIVE

NB = "/home/trevor/Projects/Research/penlogic/public/weights-neighbors.json"


def neighbours(d, w):
    v = d.get(w)
    if not v:
        return []
    if v and isinstance(v[0], list) and v[0] and isinstance(v[0][0], list):
        v = v[0]
    return [(x, s) for x, s in v if isinstance(x, str)]


def grow(seeds_a, seeds_b, d, min_s=0.15, margin=2.0):
    """One round: a word joins when at least two seed words list it as a close neighbour,
    its own neighbours lean to this class, and it looks like a verb form."""
    A, B = set(seeds_a), set(seeds_b)
    hits = {}
    for w in A:
        for n, s in neighbours(d, w):
            if s >= min_s and n not in A and n not in B and n.isalpha():
                hits[n] = hits.get(n, 0) + 1
    add = set()
    for n, h in hits.items():
        if h < 2 or not (n.endswith(("ed", "s", "ing")) or n in ("took", "got", "sold", "ate", "drank", "spent", "lent", "sent")):
            continue
        va = sum(s for x, s in neighbours(d, n) if x in A)
        vb = sum(s for x, s in neighbours(d, n) if x in B)
        if va >= 0.3 and va >= margin * vb:
            add.add(n)
    return A | add


if __name__ == "__main__":
    d = json.load(open(NB))
    gain = grow(GAIN, LOSS, d)
    loss = grow(LOSS, GAIN, d)
    both = gain & loss
    gain -= both; loss -= both
    json.dump({"gain": sorted(gain - GAIN), "loss": sorted(loss - LOSS)}, open(sys.argv[1], "w"), indent=0)
    print("gain +%d, loss +%d" % (len(gain - GAIN), len(loss - LOSS)))
    print("gain sample", sorted(gain - GAIN)[:40])
    print("loss sample", sorted(loss - LOSS)[:40])
