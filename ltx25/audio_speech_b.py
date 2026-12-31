"""Speech test, stage B (code only): decode the latents with the code-only audio decoder, then make waveforms with
Griffin-Lim from three log-mels: the original's own (no VAE), the real decoder's, and the code decoder's."""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from audio_decoder import mel_fb, mel_to_mag, griffin_lim
from audio_codec import AudioCodec
D = "/srv/ai/projects/nonneural-visual/ltx25"; fb = mel_fb(); codec = AudioCodec.load(f"{D}/audio_codec.npz")
for f in sorted(glob.glob(f"{D}/speech/*.npz")):
    if f.endswith("_wav.npz"): continue
    z = np.load(f); L = len(z["wav"]); code = codec.decode(z["lat"])
    w = {k: griffin_lim(mel_to_mag(m[0], fb), L, iters=40) for k, m in [("gl_input", z["mel_in"][:, :z["mel_dec"].shape[1]]), ("gl_realdec", z["mel_dec"]), ("gl_code", code)]}
    err = float(np.sqrt(((code - z["mel_dec"]) ** 2).mean()) * 20 / np.log(10))
    np.savez(f[:-4] + "_wav.npz", **{k: v.astype(np.float32) for k, v in w.items()}, code_vs_real_dB=err)
    print(os.path.basename(f), "code mel vs real decoder %.2f dB" % err, flush=True)
print("SPEECH_B_DONE")
