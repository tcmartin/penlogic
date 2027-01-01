"""CoNLL-2018-style scores from raw text: tokenise, split, tag and parse the rebuilt dev
documents, align words to gold by character spans, report F1 for tokens, words, sentences,
UPOS, XPOS, lemmas, UAS and LAS (universal labels). usage: rawparse.py [ewt|gum] [dev|test]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct import conllu
from nnstruct.pipeline import parse
from rawtext import documents
corp = sys.argv[1] if len(sys.argv) > 1 else "ewt"
split = sys.argv[2] if len(sys.argv) > 2 else "dev"
gold = conllu.load(corp, split)
G = dict(tok=0, word=0, sent=0); S = dict(tok=0, word=0, sent=0); M = dict(tok=0, word=0, sent=0, upos=0, xpos=0, lemma=0, uas=0, las=0)
for text, gsents in documents(gold):
    sys_sents = parse(text)
    # gold words keyed by (token span, index within token)
    gw = {}
    gtok, gsent = set(), set()
    for s, spans in gsents:
        gsent.add((spans[0][0], spans[-1][1]))
        keyof = {}
        for a, b, idx in spans:
            gtok.add((a, b))
            for k, i in enumerate(idx):
                keyof[i] = (a, b, k)
        for i in range(len(s)):
            h = s.head[i]
            gw[keyof[i]] = (s.form[i].lower(), s.upos[i], s.xpos[i], s.lemma[i], keyof[h - 1] if h else None, s.deprel[i].split(":")[0])
    sw = {}
    stok, ssent = set(), set()
    for ws in sys_sents:
        keyof = {}
        cnt = {}
        for w in ws:
            sp = (w.start, w.end)
            stok.add(sp)
            k = cnt.get(sp, 0); cnt[sp] = k + 1
            keyof[w.i] = (w.start, w.end, k)
        ssent.add((ws[0].start, ws[-1].end))
        for w in ws:
            sw[keyof[w.i]] = (w.form.lower(), w.upos, w.xpos, w.lemma, keyof[w.head] if w.head else None, w.deprel.split(":")[0])
    G["tok"] += len(gtok); S["tok"] += len(stok); M["tok"] += len(gtok & stok)
    G["sent"] += len(gsent); S["sent"] += len(ssent); M["sent"] += len(gsent & ssent)
    G["word"] += len(gw); S["word"] += len(sw)
    for k, g in gw.items():
        s_ = sw.get(k)
        if s_ is None or s_[0] != g[0]:
            continue
        M["word"] += 1
        M["upos"] += s_[1] == g[1]; M["xpos"] += s_[2] == g[2]; M["lemma"] += s_[3] == g[3]
        if s_[4] == g[4]:
            M["uas"] += 1; M["las"] += s_[5] == g[5]
f1 = lambda m, a, b: 200.0 * m / (a + b)
print("%s %s raw text: Tokens %.2f Sentences %.2f Words %.2f UPOS %.2f XPOS %.2f Lemmas %.2f UAS %.2f LAS %.2f" % (
    corp, split, f1(M["tok"], G["tok"], S["tok"]), f1(M["sent"], G["sent"], S["sent"]), f1(M["word"], G["word"], S["word"]),
    f1(M["upos"], G["word"], S["word"]), f1(M["xpos"], G["word"], S["word"]), f1(M["lemma"], G["word"], S["word"]),
    f1(M["uas"], G["word"], S["word"]), f1(M["las"], G["word"], S["word"])))
