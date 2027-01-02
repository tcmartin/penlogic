"""Gold-tokenisation scores: UPOS, XPOS, lemma, UAS, LAS (universal labels, as CoNLL 2018)
and LAS with full labels, punctuation included. usage: ud_gold.py ewt|gum dev|test"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct import conllu
from nnstruct.pipeline import parse_words
corp, split = sys.argv[1], sys.argv[2]
gold = conllu.load(corp, split)
t = time.process_time()
P = parse_words([s.form for s in gold])
cpu = time.process_time() - t
n = up = xp = lm = ua = la = lf = 0
for s, ws in zip(gold, P):
    for k, w in enumerate(ws):
        n += 1
        up += w.upos == s.upos[k]; xp += w.xpos == s.xpos[k]; lm += w.lemma == s.lemma[k]
        if w.head == s.head[k]:
            ua += 1
            la += w.deprel.split(":")[0] == s.deprel[k].split(":")[0]
            lf += w.deprel == s.deprel[k]
print("%s %s gold tokens (%d words, %.0f words/s CPU): UPOS %.2f XPOS %.2f Lemma %.2f UAS %.2f LAS %.2f LAS-full-labels %.2f" % (
    corp, split, n, n / cpu, 100 * up / n, 100 * xp / n, 100 * lm / n, 100 * ua / n, 100 * la / n, 100 * lf / n))
