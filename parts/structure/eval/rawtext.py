"""Rebuild raw documents from CoNLL-U and align system output to gold by character spans.
Used for tokeniser scores and for CoNLL-2018-style parsing from raw text."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct import conllu


def surface_tokens(s):
    """[(surface, [word indices 0-based])] for a sentence."""
    mw = {a: (a, b, surf) for a, b, surf, _ in s.mwt}
    out, i = [], 1
    while i <= len(s):
        if i in mw:
            a, b, surf = mw[i]
            out.append((surf, list(range(a - 1, b)))); i = b + 1
        else:
            out.append((s.form[i - 1], [i - 1])); i += 1
    return out


def documents(sents):
    """-> list of (text, [(sent, [(start, end, word idxs)])])"""
    docs, cur, text = [], [], ""
    for s in sents:
        newdoc = any(m.startswith("# newdoc") for m in s.meta)
        newpar = any(m.startswith("# newpar") for m in s.meta)
        if newdoc and cur:
            docs.append((text, cur)); cur, text = [], ""
        if text:
            text += "\n\n" if newpar else " "
        base = len(text)
        t = s.text
        spans, pos = [], 0
        ok = True
        for surf, idx in surface_tokens(s):
            j = t.find(surf, pos)
            if j < 0:
                ok = False; break
            spans.append((base + j, base + j + len(surf), idx)); pos = j + len(surf)
        text += t
        if ok:
            cur.append((s, spans))
    if cur:
        docs.append((text, cur))
    return docs


if __name__ == "__main__":
    from nnstruct.tokenise import tokenise
    for corp in sys.argv[1:] or ["ewt", "gum"]:
        dev = conllu.load(corp, "dev")
        gt = gs = st = ss = tt = sm = wg = ws = wm = 0
        for text, gold in documents(dev):
            sys_s = tokenise(text)
            g_tok = {(a, b) for _, sp in gold for a, b, _ in sp}
            g_sent = {(sp[0][0], sp[-1][1]) for _, sp in gold}
            s_tok = {(t["start"], t["end"]) for s in sys_s for t in s}
            s_sent = {(s[0]["start"], s[-1]["end"]) for s in sys_s}
            g_w = {(a, b, k, s.form[i].lower()) for s, sp in gold for a, b, idx in sp for k, i in enumerate(idx)}
            s_w = {(t["start"], t["end"], k, w.lower()) for s in sys_s for t in s for k, w in enumerate(t["words"])}
            gt += len(g_tok); st += len(s_tok); tt += len(g_tok & s_tok)
            gs += len(g_sent); ss += len(s_sent); sm += len(g_sent & s_sent)
            wg += len(g_w); ws += len(s_w); wm += len(g_w & s_w)
        f = lambda m, a, b: 2 * m / (a + b)
        print("%s dev: tokens F1 %.4f  words F1 %.4f  sentences F1 %.4f (gold sents %d, system %d)" % (
            corp, f(tt, gt, st), f(wm, wg, ws), f(sm, gs, ss), gs, ss))
