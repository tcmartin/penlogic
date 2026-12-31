"""Speech test, stage C: the frozen code-only recogniser from nonneural-speech (tri3, its frozen decode settings)
transcribes the original audio and the three Griffin-Lim versions. Word error rate per condition."""
import sys, os, glob, json, numpy as np
S = "/home/trevor/Projects/Research/nonneural-speech"; sys.path.insert(0, S); os.chdir(S)
from nns.frontend import logmel
from nns.lex import load_lexicon
from nns.lm import load_arpa
from nns.decode import Decoder
from nns import model as amodel
import jiwer
sys.path.insert(0, S + "/scripts")
from wer import norm
D = "/srv/ai/projects/nonneural-visual/ltx25"
ACW = 0.067; m = amodel.load("/srv/ai/projects/nonneural-speech/models/tri3.pkl")
dec = Decoder(load_arpa(None, "/srv/ai/projects/nonneural-speech/lm/tg3e-7.npz"), load_lexicon(), m.state_of, m.g.selfloop * ACW, m.g.fwd * ACW, lmw=1.0, max_order=3)
R, H = [], {k: [] for k in ["original", "gl_input", "gl_realdec", "gl_code"]}
for f in sorted(glob.glob(f"{D}/speech/*_wav.npz")):
    a = np.load(f[:-8] + ".npz"); w = np.load(f); R.append(norm(str(a["text"])))
    for k in H:
        x = a["wav"] if k == "original" else w[k]
        words, _ = dec.decode(m.loglik(logmel(x.astype(np.float32))) * ACW, beam=13, wbeam=10, maxact=7000, wip=1.0, silp=0.0)
        H[k].append(norm(" ".join(words)))
    print(os.path.basename(f), {k: v[-1][:60] for k, v in H.items()}, flush=True)
out = {k: round(100 * jiwer.wer(R, v), 2) for k, v in H.items()}; out["utterances"] = len(R); out["words"] = sum(len(r.split()) for r in R)
json.dump(out, open(f"{D}/speech_wer.json", "w"), indent=1); print(json.dumps(out))
