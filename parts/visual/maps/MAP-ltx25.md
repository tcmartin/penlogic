# Map: LTX-2.5 audio-video system

Version 2, 1 Jan 2027. Updated as findings come in; open questions at the end.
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
- The video gates hardly change with sigma: over the 8 steps the whole video modulation varies by 8-11% around its mean (audio: 20-27%). The audio feed-forward gate triples from the first to the last step: the audio stream is shaped late in sampling.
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

## How text enters (`ltx25/tx_textproj.py`, `tx_io.py`, `tx_adaln.py`)

1. **All of Gemma, evenly, almost like a random projection.** The projection reads all 49 hidden states (embeddings + 48 layers). Each is RMS-normalised per token first, and the weight energy is the same for every layer (2.0-2.1% each, for both video and audio). Each layer's block is also nearly as flat in spectrum as random noise: its top 32 singular directions hold 4.1-4.8% of the energy for video (a random matrix of that shape: 3.1%) and 8.2-9.4% for audio (random: 4.4%), with no trend over depth (`tx_textproj2.py`). So the projection mixes every Gemma layer into the 4096 / 2048 numbers with only weak learned structure on top.
2. **Two separate projections.** Video gets 4096 numbers per token, audio 2048, from two independent linear maps of the same 188,160 inputs. The saved conditionings have token RMS about 7 for both halves. Positive prompts here are 96-198 tokens. The negative prompt is either 26 tokens or a single token (probably an empty prompt); with CFG 1 it has no effect on the result.
3. **Padding with noise.** Each connector pads the prompt to 1024 tokens by tiling 128 learned "register" vectors. Their values have kurtosis 1.80 and no value beyond 3 standard deviations: they are uniformly distributed, as at initialisation, and unrelated to each other (effective rank 124-126 of 128, mean cosine 0.0002). So 80-90% of the text context the transformer sees starts as random vectors, which the 8 connector blocks then fill by attending to the real prompt tokens. A code-only system could regenerate them from a seed.
4. **Every block, same strength.** The text cross-attention output gate is 0.87-0.89 in all 48 blocks at all 8 steps (above). The text keys and values are themselves modulated by the timestep: they are scaled by about 1.08 (video) and 1.22 (audio).

## Where the transformer meets the latents (`ltx25/tx_io.py`)

- Video: the input projection (128 -> 4096) reads all 128 latent channels almost equally (coefficient of variation 4%); so does the output projection. Neither ranking correlates with the VAE decoder's reading (rank correlation 0.01-0.08). The transformer treats the normalised latent channels as equals.
- The output projection approximately undoes the input one: in proj_out x patchify_proj (128 x 128), 81% of the energy is on the diagonal.
- Audio: the input projection reads the 16 frequency rows a little unevenly, the lowest rows about 10% more than the highest; the output projection writes the low rows about 15% more. This follows the latent spread, which also falls from low to high rows (std 1.27 -> 1.07).
- The 2.5 video VAE decoder reads its 128 latent channels much more evenly than LTX-2's did: 62 channels hold half of conv_in's input weight energy (LTX-2: 29) and 115 hold 90% (LTX-2: 99). Weighted by the stored latent spreads, 6 channels hold half.

## Who writes the final prediction (`ltx25/tx_direct.py`)

The output projection reads a 128-dimensional subspace of the residual stream (video: of 4096; audio: of 2048).
For each sublayer's output matrix, the share of its energy inside that subspace says how directly it writes the prediction.
A random matrix would put 3.1% (video) or 6.25% (audio) there.

- The subspace where the latent enters (patchify_proj) and the one the output reads overlap by 50% (random: 3%). Part of the input latent can pass straight to the output along shared directions.
- In blocks 4-44, every sublayer writes **less** than random into the output subspace (video 1.4-3.4%, audio 3.5-5.6%). The middle of the network writes into hidden features and keeps away from the output directions.
- The last two blocks write the answer. Block 47's audio text cross-attention puts 33% of its output there (block 46: 13%), its video feed-forward 6.9%, and its audio -> video attention 5.7%. Block 0's audio feed-forward (20%) and block 2's video feed-forward (8.4%) also write directly, early.
- So for audio, the final word comes from text: the last block's audio cross-attention to the prompt writes straight into the predicted audio latent.

## Where attention is flat enough to be an average (`ltx25/tx_flat.py`, `tx_heads.py`)

Queries and keys are RMS-normalised over the whole layer and then multiplied by the q-norm and k-norm gains, so a head's logits are bounded by about |g_q,h| |g_k,h| / sqrt(d). When that bound B is small, all attention weights are within a factor exp(2B) of each other and the attention is simply the average of the values.

| attention | median head bound, block 0 / 8 / 16 / 24 / 32 / 47 |
|---|---|
| video self-attention | 0.53 / 3.0 / 5.8 / 10.6 / 13.9 / 21.5 |
| video text cross-attention | **0.11 / 0.18 / 0.33 / 1.96 / 3.73 / 2.0** |
| audio self-attention | 0.39 / 3.4 / 3.9 / 6.5 / 8.0 / 8.8 |
| audio text cross-attention | 2.1 / 2.2 / 2.8 / 4.0 / 5.1 / 6.4 |
| audio -> video / video -> audio | 0.15-0.17 / 1.8 / 2.5-2.9 / 5.2-5.5 / 6.4-7.0 / 7.1-7.7 |

- The video stream's text cross-attention is almost uniform in the first half of the network: in blocks 0-6, 8, 9 and 14 every head stays within a factor 2 of uniform (bound < 0.35). There it just adds the average of the 1024 text-context tokens, the same vector for every video token. For a given prompt that is one fixed vector per block: a table entry, computed once.
- The audio stream reads text selectively from the start (bound about 2 from block 0), which fits the last block's audio text attention writing the audio prediction directly.
- In block 0 every attention is close to flat (bounds 0.15-0.53): the first block mostly mixes global averages.
- Sharpness grows with depth everywhere; video self-attention ends the sharpest (21).

## Transformer statistics by depth (`ltx25/tx_stats.py`, `tx_summary.py`, `tx_stats.jsonl`)

Big int8 matrices were read at blocks 0, 4, 12, 20, 28, 36, 44 and 47 (all blocks for the small tensors). E16 = share of a matrix's energy in its top 16 singular directions (randomised SVD); for a random 4096 x 4096 matrix it would be about 1%.

| matrix | E16, block 0 / 4 / 12 / 20 / 28 / 36 / 44 / 47 |
|---|---|
| video self-attention query | 0.53 / 0.13 / 0.12 / 0.09 / 0.08 / 0.06 / 0.07 / 0.15 |
| video text cross-attention query | 0.52 / 0.53 / 0.39 / 0.35 / 0.08 / 0.17 / 0.11 / 0.22 |
| video text cross-attention key | 0.83 / 0.63 / 0.32 / 0.34 / 0.16 / 0.47 / 0.47 / 0.50 |
| video text cross-attention value | 0.12 / 0.13 / 0.12 / 0.12 / 0.09 / 0.45 / 0.48 / 0.72 |
| video feed-forward input | 0.48 / 0.28 / 0.22 / 0.08 / 0.07 / 0.05 / 0.06 / 0.10 |
| video feed-forward output | 0.33 / 0.08 / 0.06 / 0.06 / 0.03 / 0.02 / 0.04 / 0.16 |
| audio text cross-attention key | 0.47 / 0.42 / 0.37 / 0.33 / 0.29 / 0.36 / 0.36 / 0.48 |
| audio -> video query / video -> audio key (read the video stream) | 0.61-0.59 / 0.19-0.27 / 0.15-0.16 / 0.11-0.15 / 0.09-0.10 / 0.07-0.08 / 0.08-0.09 / 0.14-0.16 |

- **Block 0 reads through a keyhole.** Every matrix that reads the stream in block 0 has half or more of its energy in 16 directions (stable rank 3-4). At that point the stream holds little more than the 128-number latent and the timestep, so there is little to read. By block 12 the reading matrices are near full rank.
- **The first feed-forwards lean on a few stream dimensions**: in blocks 0 and 4 the strongest input column of the video feed-forward carries 106x and 80x the median column's energy, and the top 1% of columns 12% and 7% of it. After block 12 the inputs are even (max / median about 2).
- **Text enters the video stream through a narrow key space early and a narrow value space late.** The text keys are low-rank in the first blocks (E16 0.63-0.83), which together with the flat attention there means early text attention averages a few text features. From block 36 on, the values are low-rank instead (E16 0.45-0.72): late blocks copy a few text directions into the video stream.
- The audio stream's text keys stay low-rank at every depth (E16 0.29-0.48; stable rank 6-15).
- Weight sizes (RMS) rise from block 0 to the middle (20-36) and fall again at block 47 for almost every matrix. The AV output projections are largest at block 28 and smallest at block 47 (0.002-0.004).
- The connectors' matrices are near full rank and evenly read (top 1% of input columns: 1.1-1.9% of energy), consistent with their near-random input projection.

## The video VAE 2.5 (`ltx25/vae25_read.py`, `vae25_read.json`)

```
video 3 x T x H x W (T = 1 + 8k)
 ENCODER (causal in time)
  patchify 4x4 -> 48; conv_in -> 128; 4 ResNets (128); conv 128 -> 64, space-to-depth 2x2   -> 256, H/8
  6 ResNets (256); conv 256 -> 256, time-to-depth x2                                      -> 512, T/2
  4 ResNets (512); conv 512 -> 128, (t,h,w)-to-depth x2                                   -> 1024, T/4, H/16
  2 ResNets (1024); conv 1024 -> 128, (t,h,w)-to-depth x2                                 -> 1024, T/8, H/32
  2 ResNets (1024); pixel norm, SiLU, conv_out 1024 -> 129 (128 means + 1 shared log-variance)
 LATENT 128 x (1 + T/8) x H/32 x W/32, normalised by 128 stored means and stds
 DECODER (not causal; no residual copies)
  conv_in 128 -> 1024; 2 ResNets (1024)
  conv 1024 -> 4096, depth-to-(t,h,w) x2 -> 512; 2 ResNets (512)
  conv 512 -> 4096, depth-to-(t,h,w) x2 -> 512; 4 ResNets (512)
  conv 512 -> 512, depth-to-time x2 -> 256; 6 ResNets (256)
  conv 256 -> 512, depth-to-space 2x2 -> 128; 4 ResNets (128)
  pixel norm, SiLU, conv_out 128 -> 48 -> unpatchify 4x4 x 3 colours
```

| stage | hypothesis | evidence (weights only) |
|---|---|---|
| encoder convs | causal motion detectors reading mostly the newest frame, as in LTX-2 | 54-79% of kernel energy on the newest time tap (the last two ResNets, after all compression, are even: 36%); motion-like (past minus newest) share 0.17-0.51, highest in the downsampling convs (0.45-0.51) |
| decoder first stage (1024 ch) | the same "local gain control" as LTX-2's middle block | the first conv of its two ResNets puts 76% and 50% of its energy in one direction (LTX-2: 77-87%); the next stage 13-19%; all later ResNets 2-5% (full rank) |
| decoder upsamplers | write separate sub-frames; time detail is made here | the two time halves of each output channel are almost unrelated: median cosine 0.08 (first), 0.14 (second), 0.04 (the time-only step). LTX-2 had 0.32, 0.26, 0.15. The time-only step puts 47% of its energy in the time difference (50% would mean fully independent halves). Motion-like share is highest in the three time-doubling convs (0.26, 0.37, 0.33) |
| decoder fine stages | spatial detail only | the space-only upsampler and the last 4 ResNets are centre-heavy in time (52-60% on the current frame) and least motion-like (0.05-0.07) |

### What the decoder's motion looks like, and how much code captures (`ltx25/video_motion*.py`)

Data: 21 held-out clips (cat video, home recording, screen capture; 17 frames, 256 px), decoded by the real 2.5 VAE. 24 training clips decoded the same way.
The real 2.5 VAE reproduces the original clips at **30.4 dB; LTX-2's VAE manages 24.8 dB on the same clips**. Same compression, a far better decoder.

- A perfect still decoder (each 8-frame block replaced by its mean) would score 25.8 dB against the real decoder. So motion costs at most about 5 dB here; the rest of the gap is spatial detail.
- The change inside a block has a simple time shape. One profile shared by all pixels holds 56% of it (three hold 85%): a step from the first half of the block to the second, with the switch in frames 3-5 (profile -0.46 -0.43 -0.24 -0.13 0.01 0.35 0.45 0.46). This matches the weights: the time-doubling convs write the two halves of each step almost independently.
- With the best per-pixel amplitude on that profile (an oracle), the score rises from 25.8 to 28.4 dB.
- Pure translation inside the block explains part of it: moving each block's image along its own gradient with the best velocity per voxel gives 27.0 dB (still: 25.8; best per-pixel step: 28.4).
- It is not translation between blocks: warping each block's mean along block-matching flow between neighbouring blocks gives nothing (25.65 dB, below still). A cross-fade between neighbouring block means gives +0.5 dB.
- Code-only results (latents in, frames out), against the real decoder:

| decoder | numbers | 24 training clips | 62 training clips |
|---|---|---|---|
| still table (one patch per voxel, repeated) | 0.79 M | 20.20 dB / 0.00 | 20.40 / 0.00 |
| still table with the 3x3 neighbouring voxels | 3.5 M | - | 20.58 / 0.00 |
| full block table (voxel -> 8 frames) | 3.6 M | 20.37 / 0.64 | 20.62 / 0.77 |
| full block table from 3 latent frames | 10.6 M | 20.22 / 1.02 | 20.85 / **1.47** |
| still table + cross-fade rule (16 fitted numbers) | 0.79 M | 20.30 / 0.39 | - |
| block-matching warp of decoded key images | 0.79 M | 20.02 / -0.18 | - |
| gated tables chosen by k-means on the latent's time difference | 20-40 M | 19.91 / 0.62 | 20.71-20.80 / 1.29-1.48 |
| still table + step-profile amplitude table (3 latent frames) | 2.0 M | 20.47 / 1.04 | 20.67 / 1.14 |
| still table + 3 step profiles (3 latent frames) | 3.9 M | - | 20.75 / 1.47 |
| **3x3 still table + 3 step profiles, with neighbours** | 16.5 M | - | **20.91** / 1.19 |
| in-sample ceiling of the 3-frame block table (fitted on the held-out clips too) | | | 22.00 / 2.64 |
| still table + motion field read from the latents (velocity + brightness change per voxel) | 0.79 M + 1,925 | - | 20.52 / 0.43 (66 clips) |
| 3-frame block table at rank 128 | 3.2 M | - | 20.81 / 1.50 (66 clips) |
| 3-frame block table + the centre voxel's squares and absolute values | 16.9 M | - | 21.10 / 1.22 (66 clips) |
| **3-frame block table + a piecewise-linear response per latent number (hinges at 0, +-0.75, +-1.5 on the centre voxel)** | 25.2 M | - | **21.30** / 1.34 (66 clips) |
| same with 9 hinges, or hinges on all three frames | 37-57 M | - | 21.26 / 21.01 (overfit) |

Entries are PSNR / motion SNR against the real decoder on the 21 held-out clips. The 62-clip set adds 38 clips that were only encoded; their training target is the original video.
(Motion SNR: how much of each block's change around its mean is reproduced; 0 dB means none, 3 dB would mean half.)
- With 24 clips the step-profile model won (fewer outputs, less overfitting). With 62 clips the plain 3-frame block table catches up and captures the most motion (1.47 dB, about 29% of the motion energy); the neighbour tables give the best PSNR (20.91 dB).
- Explicit nonlinearity helps, as it did for audio: letting each latent number act through a piecewise-linear curve (5 hinges) instead of a straight line adds 0.45 dB to the 3-frame table (21.30 dB, the best code-only video decoder here). This is a set of gated tables where the gate is a fixed code rule on each number's value. Finer hinges, or hinges on the neighbouring frames too, overfit with 66 clips.
- Data is the limit. Going from 24 to 62 training clips added 0.2-0.6 dB to every table, and the in-sample ceiling sits 1.2 dB higher still. Gating by a k-means motion code never helped.
- For comparison, the same tables for LTX-2's latents, fitted to LTX-2's own decoder on the same clips, score 20.63 (still), 20.88 (block), 20.98 dB (3-frame block): about 0.2 dB easier to imitate than 2.5, even though LTX-2's decoder is 5.6 dB further from the real video.

So time is made in the middle of the 2.5 decoder (from 1024 channels down to 256), and the last two stages work frame by frame.
Without LTX-2's residual copies, there is no plain "repeat the coarse frame" path; every output frame is synthesised by convolutions whose two time halves are nearly independent.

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

### What the audio VAE does (`audio_weights.py`, `audio_decoder*.py`, `audio_eval.py`)

Reference data: 38 clips of 5.12 s (speech from LibriSpeech dev-clean, a narrated screen tutorial, a cat video, a home recording, two LTX-2.5 outputs), 25 for fitting and 13 held out, split by time inside each source.
The real encoder-decoder round trip is very accurate: held-out log-mel error 0.83 dB RMS. On audio that LTX-2.5 itself made, it is 0.04 dB: the VAE reproduces its own outputs almost exactly.

| stage | hypothesis | evidence |
|---|---|---|
| decoder straight-through path | each latent channel paints one fixed log-mel pattern; the decoder is shift-invariant in time and frequency, so the pattern is the same at every row and step | **read** (`audio_weights.py`): patterns reach 2 rows back and 4-13 rows (40-130 ms) forward, about +-6 mel bands; only 6-40% of a pattern's energy falls in its own 4 x 4 cell. Stereo halves agree (cosine 0.84-0.99). As a decoder with 9 fitted numbers: 9.0 dB error, against 27.3 dB for predicting each band's mean. So the straight path carries the coarse spectrum; the branches carry most of the detail |
| decoder causality | each mel frame depends on the current and two earlier latent frames | **supported**: a table reading latent frames t-2..t beats t-1..t+1 (2.59 vs 2.96 dB) and t-2..t+2 (2.64 dB) |
| decoder nonlinearity | modest and smooth | **supported**: adding the squares of the three latent frames as features takes the table from 2.59 to 2.01 dB; two tables chosen by a k-means rule on the newest latent frame reach 1.66 dB; with 10x the training clips, a searched feature set and a small mel-domain post-filter, 1.17 dB (real round trip 0.83 dB). A speech recogniser loses 3.9 WER points on code-decoded speech (real decoder: 1.6) |
| encoder vs decoder | a matched pair, as in the image VAE | **weakly**: each channel's reading pattern matches its own painting pattern at cosine 0.41-0.59 (the image VAE: 0.78-0.95) |
| vocoder | turns a smooth log-mel into a waveform with natural phase | **first layer read** (`vocoder_read.py`): 75% of its input kernel energy sits on the next two mel frames (taps +1, +2), which fits the measured ~20 ms offset of its output; the left channel gets 63% of the weight, the right 37%, with different kernels (cosine 0.34); weight per band falls steadily from low to high bands. The bandwidth-extension net's first layer reads mostly the top mel bands (52% in the highest 14) and is low-rank (31 of 512 directions for 90%) |

Weight statistics by depth (`maps/weight_stats.py ltx25_audio_vae`, `stats_ltx25_audio_vae.json`; effective rank as a fraction of the smaller side):

| stage | matrices | effective rank / size (median) | top direction share (max) |
|---|---|---|---|
| encoder conv_in / down 0 / down 1 / down 2 / mid | 1 / 5 / 6 / 5 / 4 | 0.92 / 0.59 / 0.50 / 0.32 / 0.36 | 0.10 / 0.13 / 0.11 / 0.21 / 0.14 |
| encoder conv_out (8 means + 8 log-variances) | 1 | 0.10 | **0.92** |
| decoder conv_in / mid / up 2 / up 1 / up 0 | 1 / 4 / 7 / 8 / 7 | 0.85 / 0.40 / 0.67 / 0.71 / 0.69 | 0.04 / 0.18 / 0.08 / 0.04 / 0.16 |
| vocoder: input conv / upsamplers / ResNets | 1 / 6 / 108 | 0.22 / 0.42 / 0.52 | 0.03 / 0.18 / 0.47 |
| bandwidth extension: input conv / upsamplers / ResNets | 1 / 5 / 90 | 0.06 / 0.33 / 0.50 | 0.19 / 0.24 / 0.47 |

- As in the image VAE, the encoder's output conv is nearly one direction (92%): the 8 log-variances are one shared pattern, so the encoder's uncertainty is about one number per cell.
- The middle blocks of both encoder and decoder are the low-rank stages (0.32-0.40), the same narrow-middle shape seen in the LTX-2 and Z-Image VAEs.

## Stage roles (hypotheses, with status)

| stage | hypothesis | status |
|---|---|---|
| Gemma -> projections | a near-random mixing of all 49 Gemma layers into 4096 + 2048 numbers per token | **supported** by weights: equal energy per layer, near-random spectra (top-32 share 1.4x random for video, 2x for audio) |
| connectors | fill 1024 slots, most of them random padding registers, from the prompt tokens | registers are uniform random numbers (kurtosis 1.80); connector function not read |
| timestep networks | a fixed schedule, not a learned function at sampling time | **exact**: 8-row tables per block (37.7 M numbers replace 0.43 B parameters) |
| early blocks (0-15) | build features; little writing (gates 0.06-0.12 on video self-attention and FF) | gates; direct-write shares below random |
| middle blocks (16-36) | where audio and video exchange | **supported**: AV gates peak at blocks 24-32; AV output projections largest there |
| late blocks (37-45) | heavy feature writing by FF (gates up to 2.7) | gates |
| last blocks (46-47) | write the prediction; for audio, the text cross-attention writes it directly | **supported**: 13% and 33% of audio text cross-attention output lands in the output subspace (random 6%) |
| AV cross-attention heads | a fixed ladder of time scales, from "whole clip" to "same 20 ms" | **read** from RoPE frequencies and norm gains; two thirds of q/k energy in the loose-alignment heads |
| text cross-attention | the same strength at every depth and step; for video, a plain average of the text context in the first half | gate 0.87-0.89 everywhere; head logit bounds below 0.35 in 10 early blocks |
| video VAE decoder | first stage = gain control; middle = time synthesis; last = spatial detail per frame | weights (time taps, rank-one test, upsampler time halves) |
| audio VAE decoder | shift-invariant painting of 8 patterns + a smooth nonlinearity | **supported**: weight patterns match data tables (cosine 0.83); squared features cut the error by 22% |

## Open questions

- What do the connectors compute? They turn ~900 random registers plus the prompt into the 1024-token context. Reading them needs real prompt activations; the saved conditionings give the inputs, but running the connector is running part of the transformer.
- Which content do the "scrambled-position" AV heads (24-31) match on? Only a logged probe could tell.
- Is the near-random text projection really barely trained, or is its learned part a small low-rank piece on top of random-looking weights? Subtract the best rank-k fit per layer and compare the remainder with Gaussian statistics.
- The video decoder's time synthesis: are the two time halves of the upsamplers driven by a small set of motion directions in the 512-channel stage? Read their difference kernels against the first stage's gain-control direction.
- Audio vocoder: not read. Its first conv (1536 channels from 64 mel bands) is the place to start.
