"""Train the parser on EWT+GUM train. Train tags: gold, or jackknifed tagger output
(models/train_tags.json when present and 'jack' is given). Dev tags: the tagger's."""
import sys, time, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct import conllu
from nnstruct.tagger import Tagger
from nnstruct.parser import Parser, score
t0 = time.time()
log = lambda m: print("%7.1fs %s" % (time.time() - t0, m), flush=True)
epochs = int(sys.argv[1]); bits = int(sys.argv[2]); mode = sys.argv[3]; out = sys.argv[4]
explore = float(sys.argv[5]) if len(sys.argv) > 5 else 0.9
beam = int(sys.argv[6]) if len(sys.argv) > 6 else 0
train = conllu.load("both", "train"); dev = conllu.load("both", "dev")
tg = Tagger.load("nnstruct/models/tagger")
if mode == "jack":
    tt = json.load(open("nnstruct/models/train_tags.json"))
else:
    tt = [[u + "|" + x for u, x in zip(s.upos, s.xpos)] for s in train]
dt = [[u + "|" + x for u, x in zip(*r)] for r in tg.tag_many([s.form for s in dev])]
log("tags ready")
p = Parser(bits=bits)
p.ctype = os.environ.get("NNSTRUCT_CLUSTER", "basin")
p.fset = int(os.environ.get("NNSTRUCT_FSET", "0"))
p.train(train, tt, dev, dt, epochs=epochs, explore=explore, log=log, beam=beam)
p.save(out)
for corp in ("ewt", "gum"):
    d = conllu.load(corp, "dev")
    tags = [[u + "|" + x for u, x in zip(*r)] for r in tg.tag_many([s.form for s in d])]
    h, l = p.parse_many([s.form for s in d], tags)
    u, la, n = score(d, h, l); _, lf, _ = score(d, h, l, universal=False)
    gtags = [[u + "|" + x for u, x in zip(s.upos, s.xpos)] for s in d]
    h2, l2 = p.parse_many([s.form for s in d], gtags)
    u2, la2, _ = score(d, h2, l2)
    log("%s dev predicted tags: UAS %.4f LAS %.4f LAS(full labels) %.4f | gold tags: UAS %.4f LAS %.4f" % (corp, u/n, la/n, lf/n, u2/n, la2/n))
