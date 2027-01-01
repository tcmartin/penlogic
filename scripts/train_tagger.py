"""Train the tagger on EWT+GUM train, report dev accuracy per corpus."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct import conllu
from nnstruct.tagger import Tagger
t0 = time.time()
log = lambda m: print("%7.1fs %s" % (time.time() - t0, m), flush=True)
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
bits = int(sys.argv[2]) if len(sys.argv) > 2 else 24
jack = len(sys.argv) > 3 and sys.argv[3] == "jack"
out = sys.argv[4] if len(sys.argv) > 4 else "nnstruct/models/tagger"
train = conllu.load("both", "train"); dev = conllu.load("both", "dev")
log("loaded")
t = Tagger(bits=bits)
t.train(train, dev, epochs=epochs, log=log, jack=jack)
t.save(out)
for corp in ("ewt", "gum"):
    d = conllu.load(corp, "dev")
    res = t.tag_many([s.form for s in d])
    n = u = x = b = 0
    for s, (up, xp) in zip(d, res):
        for a, bb, c, e in zip(s.upos, s.xpos, up, xp):
            n += 1; u += a == c; x += bb == e; b += a == c and bb == e
    log("%s dev UPOS %.4f XPOS %.4f both %.4f (n=%d)" % (corp, u / n, x / n, b / n, n))
