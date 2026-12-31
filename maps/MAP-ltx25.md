# Map: LTX-2.5 audio-video system

Version 1, 31 Dec 2026. Updated as findings come in; open questions at the end.
Source: the local ComfyUI files in `distributed-video-pipeline/vendor/ComfyUI/models` (read-only), the ComfyUI and comfy_kitchen code that runs them, and the project's workflow (`scripts/workflows.py`).
Everything here is read from the weight files, one tensor at a time. The 22B transformer was never run. The two VAEs were run on CPU only to make reference outputs for the code-only decoders (logged in `ltx25/`).
Scripts and raw numbers: `ltx25/` (this repo) and `/srv/ai/projects/nonneural-visual/ltx25/`.

## The whole system in one picture

```
prompt ──► Gemma-4 12B (48 layers, width 3840; 40 sliding-window + 8 global attention layers)
             all 49 hidden states (embeddings + 48 layers), each RMS-normalised per token, concatenated: 188,160 per token
             ├─ video projection: linear 188,160 -> 4096        ┐  saved as the "conditioning" file:
             └─ audio projection: linear 188,160 -> 2048        ┘  tokens x 6144 (computed on the Mac in this project)
                                                     │
 TRANSFORMER FILE (21.0 B parameters, int8 + ConvRot)│
  video connector: 8 blocks, width 4096 ◄────────────┤  prompt padded to 1024 tokens with 128 learned registers (tiled)
  audio connector: 8 blocks, width 2048 ◄────────────┘  (same padding), RoPE over token index, gated attention
                │ text context (1024 x 4096)        │ text context (1024 x 2048)
                ▼                                    ▼
  video tokens: 1 per latent voxel                  audio tokens: 1 per latent frame
  (128 numbers = 32x32 px x 8 frames) -> 4096       (128 = 8 ch x 16 mel rows, 25/s) -> 2048
  ┌──────────────── 48 dual-stream blocks, in this order inside each block ───────────────┐
  │ video self-attention (3-D RoPE t,y,x; 32 heads x 128)        AdaLN shift/scale, gate  │
  │ video text cross-attention (AdaLN on queries AND on the text keys/values)  gate        │
  │ audio self-attention (RoPE on time; 32 heads x 64)            AdaLN, gate              │
  │ audio text cross-attention                                     gate                    │
  │ audio -> video cross-attention (Q video, K/V audio; 32 x 64; RoPE on time in seconds)  │
  │ video -> audio cross-attention (Q audio, K/V video; same)        both gated by AdaLN   │
  │ video feed-forward 4096 -> 16384 -> 4096 (GELU-tanh, no bias)                          │
  │ audio feed-forward 2048 -> 8192 -> 2048                                                │
  └────────────────────────────────────────────────────────────────────────────────────────┘
  every attention also has a per-head output gate 2*sigmoid(W x + b) ("gated attention")
  proj_out 4096 -> 128 (video velocity), audio_proj_out 2048 -> 128
                │                                    │
  8 Euler-ancestral steps, sigmas 1.0, .994, .988, .981, .975, .909, .725, .422 -> 0; CFG 1 (no negative pass)
                ▼                                    ▼
  VIDEO VAE decoder (0.73 B): latent 128 x T/8 x H/32 x W/32 -> frames
  AUDIO VAE decoder (2-D conv on log-mel) -> log-mel 2 x 64 bins x 100 frames/s
       -> vocoder (BigVGAN-type, 16 kHz) -> bandwidth extension (48 kHz)
  optional: latent spatial upscaler x2 (1.0 B parameters, 3-D conv ResNets at 1024 channels)
```

Parameter budget of the transformer file (21.0 B):

| family | parameters | share |
|---|---|---|
| video feed-forward | 6.44 B | 30.7% |
| video self-attention | 3.23 B | 15.4% |
| video text cross-attention | 3.23 B | 15.4% |
| video text connector | 1.61 B | 7.7% |
| audio feed-forward | 1.61 B | 7.7% |
| audio -> video and video -> audio attention | 2.43 B | 11.6% |
| audio self- and text cross-attention | 1.62 B | 7.7% |
| audio text connector | 0.40 B | 1.9% |
| timestep (AdaLN) networks | 0.43 B | 2.0% |

So the video stream is 62% of the model, the audio stream 15%, and the joints between them 12%.

### How the int8 weights are stored (ConvRot)

Every large matrix is int8 with one float scale per output row, stored after a rotation of its input side.
The rotation is a normalised 256 x 256 Hadamard matrix H (the 4 x 4 one, Kronecker-multiplied with itself four times), applied to each group of 256 input columns.
To recover the weight: `W = (q * scale_row).reshape(out, in/256, 256) @ H.T`, reshaped back. H is symmetric and orthogonal (`ltx25/common.py`).
Singular values and row norms do not depend on the rotation. Column (input-side) statistics do, so those need the rotation undone.

## What changed from LTX-2

| part | LTX-2 (from MAP-ltx2.md) | LTX-2.5 |
|---|---|---|
| video VAE compression | 32 x 32 px x 8 frames per 128-number voxel | the same |
| video VAE encoder | widths 128-256-512-1024-2048; mid block at 2048 | widths 128-256-512-1024-1024; the last stage stays at 1024 (half the width); 4 instead of 6 ResNets at 512 |
| video VAE decoder upsampling | three (t,h,w) x2 depth-to-space steps, each with a residual copy of its input | two (t,h,w) x2 steps, then one time-only x2 and one space-only x2; **no residual copy anywhere** |
| decoder ResNets | 5 + 5 + 5 + 5 = 20 | 2 (1024) + 2 (512) + 4 (512) + 6 (256) + 4 (128) = 18: more of them at fine scales |
| decoder noise / timestep input | LTX-2 config: timestep conditioning (noise added before decoding) | none |
| audio | not studied for LTX-2 here | a joint audio stream inside the transformer, a mel-spectrogram VAE and a 16 kHz vocoder with a 48 kHz bandwidth extension |
| text | (not studied) | Gemma-4 12B, all 49 hidden states feed two linear projections; two 8-block connectors with learned registers |

The decoder change matters for code-only decoding. In LTX-2 the residual copies carried a plain upsampled version of the latent straight to the output. In 2.5 every pixel has to pass through the learned convolutions.

## The timestep side is a table (`ltx25/tx_adaln.py`, `adaln_tables.npz`, `adaln_blocks.json`)

The distilled sampler only ever uses 8 sigmas (plus sigma 0 for conditioning frames in image-to-video).
All 8 timestep networks (0.43 B parameters) take only that scalar, so each collapses exactly into a table with 8 rows.
Added to each block's static scale_shift tables, this gives the real modulation every sublayer gets at every step.
Per block and step that is 16 x 4096 + 16 x 2048 numbers; for all 48 blocks and 8 steps, 37.7 M numbers instead of 0.43 B parameters. This part of the model needs no network at all.

What the tables say (mean |gate| over channels; first step sigma 1.0 / last step sigma 0.42):

| depth | video self-attn | video text cross-attn | video FF | audio FF | audio -> video | video -> audio |
|---|---|---|---|---|---|---|
| blocks 0-9 | 0.06-0.09 | 0.88 | 0.08-0.17 | 0.3 / 1.0-1.15 | 0.08 | 0.01-0.04 |
| blocks 20-29 | 0.13-0.25 | 0.88 | 0.2-0.6 | 0.6-0.9 / 1.3-1.6 | 0.11-0.25 | 0.05-0.11 |
| blocks 36-45 | 0.29-0.50 | 0.88 | 0.7-2.7 | 1.1-1.5 / 1.8-2.2 | 0.16-0.18 | 0.08-0.13 |
| block 47 | 0.62 | 0.88 | 0.7 | 0.6 / 1.3 | 0.10 | 0.03 |

- Self-attention and feed-forward gates grow steadily with depth: early blocks write little into the stream, late blocks a lot.
- The text cross-attention gate is the same (0.87-0.89) in every block and at every step. Text is offered evenly through the whole depth.
- The video gates hardly change with sigma. The audio feed-forward gate triples from the first to the last step: the audio stream is shaped late in sampling.
- The joints between the streams are weak and mid-depth. The audio -> video gate is 0.07-0.09 in blocks 0-15, peaks at 0.19-0.25 in blocks 25-32, and falls to 0.10 at the end. The video -> audio gate is smaller still: 0.01-0.04 early, 0.10-0.13 in blocks 28-44.
- The input scale (1 + scale) before video self-attention rises from 0.6-0.9 in the first blocks to 1.3-1.4 at the end.

## How audio and video are joined (`ltx25/tx_avcross.py`, `avcross.json`)

The only places where the streams meet are the two cross-attentions in every block (audio -> video and video -> audio, 2.43 B parameters).
Both use rotary position on time only, in seconds, measured at the middle of each token (a video token spans 8 frames, 333 ms at 24 fps; an audio token spans 40 ms).
In the split layout each of the 32 heads owns 32 consecutive rotation frequencies from a geometric ladder. That fixes a time scale per head:

| heads | rotation speed | time window (half-width of the best-case kernel) | share of q/k weight energy |
|---|---|---|---|
| 0-7 | 0.16-1.6 rad/s | 1.8 s to beyond 3 s: no time selectivity | 33-35% |
| 8-15 | 1.6-16 rad/s | 0.2-0.6 s: about one video token (333 ms) and its neighbours | 32% |
| 16-23 | 16-160 rad/s | 20-60 ms: the one or two audio tokens at the same moment | 21-22% |
| 24-31 | 160-1570 rad/s | 5-10 ms: finer than one audio token (40 ms), so position is effectively scrambled | 12-13% |

(The share comes from the q- and k-norm gains times the row norms of W_q and W_k per frequency pair; even spread would be 25% per group.)
- So the weights put two thirds of their energy into heads that align audio and video loosely (from "this video token" to "anywhere in the clip"), a fifth into heads that can lock onto the sound at one instant, and the least into the heads whose positions are scrambled (those can only match on content).
- The content-free part (the biases of q and k) gives almost flat position kernels (range 0.05). There is no built-in lead or lag between sound and picture; alignment has to come from content.
- The per-head output gates have a static part of 1.00 (2·sigmoid of a near-zero bias). All gating comes from content and from the AdaLN gates above.
- The value and output projections of these attentions are larger in the middle blocks (output RMS 0.016 at blocks 24-36 against 0.002-0.007 at blocks 0 and 47), agreeing with the gates: the exchange happens mid-depth.

## The audio VAE and vocoder (`ltx25/audio_*.py`)

```
waveform 16 kHz (stereo; mono input is duplicated)
 log-mel: STFT 1024 / hop 160 (100 frames/s), 64 Slaney mel bands 0-8 kHz, ln(magnitude) clamped at 1e-5
 ENCODER (2-D convs over time x mel; causal in time: each conv sees the current and two earlier rows)
  conv_in 2 -> 128; down 0: 2 ResNets (128), stride-2 conv        T/2, 32 bands
  down 1: 2 ResNets (128 -> 256, 1x1 shortcut), stride-2 conv      T/4, 16 bands
  down 2: 2 ResNets (256 -> 512); mid: 2 ResNets (no attention)
  pixel norm, SiLU, conv_out 512 -> 16 = 8 means + 8 log-variances
 LATENT 8 channels x 16 frequency rows x 25 frames/s; normalised by 128 stored means/stds (one per channel x row);
        the transformer sees each frame as one 128-number token
 DECODER (mirror; causal in time)
  conv_in 8 -> 512; mid: 2 ResNets; up 2: 3 ResNets (512), nearest x2 + conv
  up 1: 3 ResNets (512 -> 256), nearest x2 + conv; up 0: 3 ResNets (256 -> 128)
  pixel norm, SiLU, conv_out 128 -> 2: log-mel, 2 channels x 64 bands x 100 frames/s
 VOCODER (BigVGAN type: transposed-conv upsampling x5 x2 x2 x2 x2 x2 = 160, anti-aliased Snake-beta ResNets,
          1536 channels at the start): log-mel -> 16 kHz
 BANDWIDTH EXTENSION: its own 64-band mel of the 16 kHz signal -> a second BigVGAN-type net (x6 x5 x2 x2 x2 = 240)
          -> residual added to a x3 resampled copy -> 48 kHz
```
The audio VAE is the same family as the image VAE studied before (SD-type AutoencoderKL), with pixel norm in place of GroupNorm and no attention.
One latent cell covers 4 mel frames (40 ms) x 4 mel bands. Audio carries 128 numbers per 40 ms; video carries 128 numbers per 32 x 32 px x 333 ms.

## Stage roles (hypotheses, with status)

(Filled in as the readings finish. See the sections below.)

## Open questions

- See the end of each section.
