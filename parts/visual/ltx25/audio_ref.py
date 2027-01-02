"""Reference data for the LTX-2.5 audio VAE (a probe, run on CPU, small and logged).
Cuts 5.12 s clips from local audio (LibriSpeech speech, a narrated screen tutorial, a cat video, a home recording,
two LTX-2.5 outputs), resamples to 16 kHz, then runs the real audio VAE: waveform -> log-mel (64 bins, 100 frames/s)
-> encoder -> latent (8 ch x 16 freq x 25 frames/s, normalised) -> decoder -> log-mel -> vocoder (16 kHz) -> BWE (48 kHz).
Saves inputs and every intermediate to $D/audio_ref.npz. Train/val split by time inside each source."""
import sys, os, json, glob, subprocess, time, numpy as np, torch
sys.path.insert(0, "/home/trevor/Projects/distributed-video-pipeline/vendor/ComfyUI")
torch.set_num_threads(2)
import comfy.cli_args; comfy.cli_args.args.cpu = True
from safetensors.torch import load_file
from safetensors import safe_open
import comfy.ldm.lightricks.vae.audio_vae as av
D = "/srv/ai/projects/nonneural-visual/ltx25"; FF = "/home/trevor/anaconda3/envs/cool/lib/python3.9/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2"
AV = "/home/trevor/Projects/distributed-video-pipeline/vendor/ComfyUI/models/vae/ltx-2.5-audio-vae-bf16.safetensors"
SR, L = 16000, 81920

def load(path):
    raw = subprocess.run([FF, "-v", "quiet", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.float32)

def sources():
    V = "/home/trevor/Videos/"; out = []
    for name, p, n in [("tutorial", V + "How To Uninstall McAfee Antivirus-bKgf5PaBzyg.f251.webm", 9),
                       ("cat", V + "Bert the Cat vs Cat Balloon-mL3cKY1ptlw.f251.webm", 9),
                       ("homerec", V + "audio1934095787.m4a", 9)]:
        x = load(p); starts = np.linspace(SR, len(x) - L - SR, n).astype(int)
        out += [(name, p, int(s), x[s:s + L], i >= 6) for i, s in enumerate(starts)]
    for j, p in enumerate(sorted(glob.glob("/home/trevor/Projects/distributed-video-pipeline/outputs/*/*.mp4"))):
        x = load(p)
        if len(x) >= L: out.append(("ltx", p, 0, x[:L], j == 1))
    fl = sorted(glob.glob("/srv/ai/data/librispeech/LibriSpeech/dev-clean/*/*/*.flac"))
    rng = np.random.default_rng(0); picks = []
    for p in rng.permutation(fl):
        x = load(p)
        if len(x) >= L and p.split("/")[-3] not in [q.split("/")[-3] for q in picks]:
            picks.append(p); out.append(("speech", p, 0, x[:L], len(picks) > 6))
        if len(picks) == 9: break
    return out

if __name__ == "__main__":
    t0 = time.time()
    meta = json.loads(safe_open(AV, "pt").metadata()["config"]) if False else None
    f = safe_open(AV, "pt"); md = f.metadata()
    vae = av.AudioVAE(metadata=md)
    sd = load_file(AV); sd = {("autoencoder." + k[len("audio_vae."):] if k.startswith("audio_vae.") else k): v.float() for k, v in sd.items()}
    missing, unexpected = vae.load_state_dict(sd, strict=False); print("missing", missing[:5], len(missing), "unexpected", unexpected[:5], len(unexpected), flush=True)
    vae = vae.float().eval()
    clips = sources(); print(len(clips), "clips", time.time() - t0, flush=True)
    rec = {k: [] for k in ["wav", "mel_in", "lat", "mel_dec", "wav16", "wav48"]}; info = []
    with torch.no_grad():
        for name, p, s, x, val in clips:
            t = time.time()
            w = torch.from_numpy(np.ascontiguousarray(x)).float()[None, None].expand(1, 2, L).contiguous()
            mel = vae.preprocessor.waveform_to_mel(w, SR, device="cpu")           # (1,2,T,64)
            lat_raw = vae.autoencoder.encode(mel)
            from comfy.ldm.mmaudio.vae.distributions import DiagonalGaussianDistribution
            lat = vae.normalizer.normalize(DiagonalGaussianDistribution(lat_raw).mode())
            lat_dn = vae.normalizer.denormalize(lat)
            mel_dec = vae.autoencoder.decode(lat_dn, target_shape=vae.target_shape_from_latents(lat.shape))
            t1 = time.time()
            voc_in = mel_dec.transpose(2, 3)
            if val:   # the vocoder is slow on CPU: run it on held-out clips only, and reuse its 16 kHz output for the BWE stage
                voc = vae.vocoder
                w16 = voc.vocoder(voc_in); x16 = w16; T_low = x16.shape[-1]; T_out = T_low * voc.output_sample_rate // voc.input_sample_rate
                if T_low % voc.hop_length: x16 = torch.nn.functional.pad(x16, (0, voc.hop_length - T_low % voc.hop_length))
                w48 = torch.clamp(voc.bwe_generator(voc._compute_mel(x16)) + voc.resampler(x16), -1, 1)[..., :T_out]
            else:
                w16 = torch.zeros(1, 2, 82080); w48 = torch.zeros(1, 2, 246240)
            print(f"  vae {t1-t:.1f}s vocoder {time.time()-t1:.1f}s", flush=True)
            for k, v in zip(rec, [w[0, 0], mel[0], lat[0], mel_dec[0], w16[0], w48[0]]): rec[k].append(v.numpy().astype(np.float32))
            info.append(dict(name=name, path=p, start=s, val=bool(val)))
            print(name, val, tuple(mel.shape), tuple(lat.shape), tuple(mel_dec.shape), tuple(w16.shape), tuple(w48.shape), f"{time.time()-t:.1f}s", flush=True)
    np.savez(f"{D}/audio_ref.npz", **{k: np.stack(v) for k, v in rec.items()})
    json.dump(info, open(f"{D}/audio_ref.json", "w"), indent=0)
    print("AUDIO_REF_DONE", time.time() - t0)
