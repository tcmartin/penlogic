"""More training data for the code-only audio decoder (a probe on CPU, logged): N extra 5.12 s clips through the
real audio VAE encoder and decoder (no vocoder). Sources never overlap the held-out clips of audio_ref.json:
LibriSpeech dev-clean speakers not used there, test-other speakers, and the first two thirds (in time) of the
tutorial, cat and home-recording sources. Saves $D/audio_more.npz (lat, mel_dec, name)."""
import sys, os, glob, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from audio_ref import load, av, SR, L, AV
from safetensors.torch import load_file
from safetensors import safe_open
from comfy.ldm.mmaudio.vae.distributions import DiagonalGaussianDistribution
D = "/srv/ai/projects/nonneural-visual/ltx25"; N = int(sys.argv[1]) if len(sys.argv) > 1 else 160
TAG = sys.argv[2] if len(sys.argv) > 2 else ""; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 7
vae = av.AudioVAE(metadata=safe_open(AV, "pt").metadata())
vae.load_state_dict({("autoencoder." + k[len("audio_vae."):] if k.startswith("audio_vae.") else k): v.float() for k, v in load_file(AV).items()}, strict=False)
vae = vae.float().eval()
info = json.load(open(f"{D}/audio_ref.json")); used_spk = {c["path"].split("/")[-3] for c in info if c["name"] == "speech"}
used_paths = {c["path"] for c in info}
rng = np.random.default_rng(SEED); clips = []
V = "/home/trevor/Videos/"
for name, p in [("tutorial", V + "How To Uninstall McAfee Antivirus-bKgf5PaBzyg.f251.webm"), ("cat", V + "Bert the Cat vs Cat Balloon-mL3cKY1ptlw.f251.webm"), ("homerec", V + "audio1934095787.m4a")]:
    x = load(p); lim = int((len(x) - L - SR) * 0.62)               # held-out clips start in the last third
    for s in rng.integers(SR, lim, N // 8): clips.append((name, x[s:s + L]))
fl = [p for p in sorted(glob.glob("/srv/ai/data/librispeech/LibriSpeech/dev-clean/*/*/*.flac")) + sorted(glob.glob("/srv/ai/data/librispeech/LibriSpeech/test-other/*/*/*.flac"))
      if p.split("/")[-3] not in used_spk and p not in used_paths]
for p in rng.permutation(fl):
    if len(clips) >= N: break
    x = load(p)
    if len(x) >= L: clips.append(("speech", x[:L]))
lat, mel, names = [], [], []
with torch.no_grad():
    for j, (nm, x) in enumerate(clips):
        t = time.time()
        w = torch.from_numpy(np.ascontiguousarray(x)).float()[None, None].expand(1, 2, L).contiguous()
        m = vae.preprocessor.waveform_to_mel(w, SR, device="cpu")
        z = vae.normalizer.normalize(DiagonalGaussianDistribution(vae.autoencoder.encode(m)).mode())
        d = vae.autoencoder.decode(vae.normalizer.denormalize(z), target_shape=vae.target_shape_from_latents(z.shape))
        lat.append(z[0].numpy()); mel.append(d[0].numpy()); names.append(nm)
        if j % 10 == 0:
            print(j, nm, f"{time.time()-t:.1f}s", flush=True)
            np.savez(f"{D}/audio_more{TAG}.npz", lat=np.stack(lat), mel_dec=np.stack(mel), name=np.array(names))
np.savez(f"{D}/audio_more{TAG}.npz", lat=np.stack(lat), mel_dec=np.stack(mel), name=np.array(names))
print("AUDIO_MORE_DONE", len(lat))
