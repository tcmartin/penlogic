"""Train the parser on EWT+GUM train. Train tags: gold, or jackknifed tagger output
(models/train_tags.json when present and 'jack' is given). Dev tags: the tagger's."""
import sys, time, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct import conllu
from nnstruct.config import models_dir, corpus
from nnstruct.tagger import Tagger
from nnstruct.parser import Parser, score
t0 = time.time()
log = lambda m: print("%7.1fs %s" % (time.time() - t0, m), flush=True)
epochs = int(sys.argv[1]); bits = int(sys.argv[2]); mode = sys.argv[3]; out = sys.argv[4]
explore = float(sys.argv[5]) if len(sys.argv) > 5 else 0.9
beam = int(sys.argv[6]) if len(sys.argv) > 6 else 0
train = conllu.load(corpus(), "train"); dev = conllu.load(corpus(), "dev")
tg = Tagger.load(os.path.join(models_dir(), "tagger"))
tc = dc = None
if mode in ("jack", "joint"):
    tt = json.load(open(os.path.join(models_dir(), "train_tags.json")))
if mode == "joint":
    tc = json.load(open(os.path.join(models_dir(), "train_top3.json")))
else:
    tt = [[u + "|" + x for u, x in zip(s.upos, s.xpos)] for s in train]
if mode == "joint":
    r, dc = tg.tag_many([s.form for s in dev], top3=True)
else:
    r = tg.tag_many([s.form for s in dev])
dt = [[u + "|" + x for u, x in zip(*q)] for q in r]
log("tags ready")
p = Parser(bits=bits)
p.ctype = os.environ.get("NNSTRUCT_CLUSTER", "basin")
p.fset = int(os.environ.get("NNSTRUCT_FSET", "0"))
p.train(train, tt, dev, dt, epochs=epochs, explore=explore, log=log, beam=beam, train_cands=tc, dev_cands=dc)
p.save(out)
for corp in (("ewt", "gum") if corpus() == "both" else (corpus(),)):
    d = conllu.load(corp, "dev")
    if mode == "joint":
        r, cc = tg.tag_many([s.form for s in d], top3=True)
    else:
        r, cc = tg.tag_many([s.form for s in d]), None
    tags = [[u + "|" + x for u, x in zip(*q)] for q in r]
    res = p.parse_many([s.form for s in d], tags, cands=cc)
    h, l = res[0], res[1]
    if cc is not None:
        okt = sum(a == u + "|" + x for s, tt_ in zip(d, res[2]) for a, u, x in zip(tt_, s.upos, s.xpos))
        oku = sum(a.split("|")[0] == u for s, tt_ in zip(d, res[2]) for a, u in zip(tt_, s.upos))
        nn = sum(len(s) for s in d)
        log("%s dev joint tags: both %.4f UPOS %.4f" % (corp, okt / nn, oku / nn))
    u, la, n = score(d, h, l); _, lf, _ = score(d, h, l, universal=False)
    gtags = [[u + "|" + x for u, x in zip(s.upos, s.xpos)] for s in d]
    h2, l2 = p.parse_many([s.form for s in d], gtags)[:2]
    u2, la2, _ = score(d, h2, l2)
    log("%s dev predicted tags: UAS %.4f LAS %.4f LAS(full labels) %.4f | gold tags: UAS %.4f LAS %.4f" % (corp, u/n, la/n, lf/n, u2/n, la2/n))
