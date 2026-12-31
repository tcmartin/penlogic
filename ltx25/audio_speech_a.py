"""Speech test, stage A (a probe on CPU): 24 LibriSpeech test-clean utterances of 4-9 s from different speakers
go through the real LTX-2.5 audio VAE encoder (to get the latents the transformer would produce) and the real
decoder (reference log-mel). Saves per-utterance arrays to $D/speech/."""
import sys, os, glob, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from audio_ref import load, av, SR, AV
from safetensors.torch import load_file
from safetensors import safe_open
from comfy.ldm.mmaudio.vae.distributions import DiagonalGaussianDistribution
D = "/srv/ai/projects/nonneural-visual/ltx25"; os.makedirs(f"{D}/speech", exist_ok=True)
vae = av.AudioVAE(metadata=safe_open(AV, "pt").metadata())
sd = {("autoencoder." + k[len("audio_vae."):] if k.startswith("audio_vae.") else k): v.float() for k, v in load_file(AV).items()}
vae.load_state_dict(sd, strict=False); vae = vae.float().eval()
fl = sorted(glob.glob("/srv/ai/data/librispeech/LibriSpeech/test-clean/*/*/*.flac")); rng = np.random.default_rng(1)
picked, spk = [], set()
for p in rng.permutation(fl):
    s = p.split("/")[-3]
    if s in spk: continue
    x = load(p)
    if 4 * SR <= len(x) <= 9 * SR:
        picked.append((p, x)); spk.add(s)
    if len(picked) == 24: break
trans = {}
for p, _ in picked:
    d = os.path.dirname(p); tf = glob.glob(d + "/*.trans.txt")[0]
    for l in open(tf): u, t = l.rstrip("\n").split(" ", 1); trans[u] = t
with torch.no_grad():
    for p, x in picked:
        u = os.path.basename(p)[:-5]
        L = (len(x) // 640) * 640; x = x[:L]                           # whole latent frames
        w = torch.from_numpy(x.copy()).float()[None, None].expand(1, 2, L).contiguous()
        mel = vae.preprocessor.waveform_to_mel(w, SR, device="cpu")
        lat = vae.normalizer.normalize(DiagonalGaussianDistribution(vae.autoencoder.encode(mel)).mode())
        dec = vae.autoencoder.decode(vae.normalizer.denormalize(lat), target_shape=vae.target_shape_from_latents(lat.shape))
        np.savez(f"{D}/speech/{u}.npz", wav=x, mel_in=mel[0].numpy(), lat=lat[0].numpy(), mel_dec=dec[0].numpy(), text=trans[u])
        print(u, len(x) / SR, tuple(lat.shape), flush=True)
print("SPEECH_A_DONE")
