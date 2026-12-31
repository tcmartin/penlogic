# Code-only image and video: what the weights of image and video models compute

Date: 31 December 2026. Part of the "compress the models into code" project (see `../nonneural-lm`, `../nonneural-vision`).

The aim is to understand and generate images, and a little video, without running a neural network.
I read the weights of strong local models, worked out what parts of them compute, and turned that into small tables and code.
Every number below is on held-out data. Every size is in bytes.

Models studied (licences): Qwen3.5-0.8B vision tower (Apache-2.0), Qwen4-35B-A3B mmproj (local GGUF), DINOv2 ViT-g/14 (Apache-2.0),
Z-Image-Turbo 6B and its FLUX.1-type VAE (Apache-2.0), and the LTX-2 video VAE (LTX-2 community licence; the repo is not gated).
LTX-2.5 is gated on Hugging Face. The token's account has not accepted its terms, and I did not accept them myself.
To use it, someone signed in to the token's account needs to open https://huggingface.co/Lightricks/LTX-2.5 and accept.
`/srv/ai/projects/nonneural-visual/watch_ltx25.sh` checks every 10 minutes and then fetches only the 2.5 video VAE. It is not running now: it stopped along with the download unit, so start it again after accepting the terms.

## How the work was done

- I read the weights on the CPU, one tensor at a time from memory-mapped files.
- Early on, before Trevor's "weights only" rule, I ran the real models to collect data.
  The Z-Image VAE encoded and decoded 2,000 training and 500 validation Imagenette crops (256 px).
  The LTX-2 VAE encoded and decoded 96 training and 42 validation clips (17 frames, 256 px) cut from three local videos.
  Z-Image-Turbo made 144 reference images (12 subjects x 6 settings x 2 seeds, 512 px).
  Those outputs are kept and used only as data to fit against and score against. No more model runs were made after the rule.
- Following Trevor's "gestalt" request, each model has a system map in `maps/` (`MAP-zimage-vae.md`, `MAP-ltx2.md`, `MAP-glimmer-vision.md`).
  Each map gives the block order and shapes, statistics by depth, and a hypothesis per stage with its evidence. The pieces below are read in the context of those maps.
- Two small early probes also ran the real decoders, both before the rule. One added small random changes to the latents to test linearity. The other decoded single-voxel changes through LTX-2.
- The code-only decoders and the generator use no neural network at inference: only numpy table lookups, sums and FFTs.
  Some tables were fitted to the model outputs with closed-form least squares. Others come from the weights alone; each section says which.

## 1. Patch-embedding layers: about 66 numbers describe each one

Files: `understand/banks.py`, `understand/gram.py`, `understand/gram_report.json`, `understand/eigenfilters_*.png`.

The first layer of a vision transformer cuts the image into patches and multiplies each patch by a bank of filters.
Seen one at a time, the filters look like noise (`understand/filters_*.png`).
That is expected: the next layer can rotate them freely, so only the space they span and the gain along each direction matter.
That information is in the bank's Gram matrix, W^T W.

| bank | filters | ranks for 95% energy | Gram energy on the DCT x colour diagonal | diagonal explained by a radial curve | energy on brightness / red-green / blue-yellow |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | 768 x 3x16x16 | 255 | 0.82 | 0.93 | 0.80 / 0.08 / 0.11 |
| Qwen4-35B-A3B mmproj | 1152 x 3x16x16 | 252 | 0.86 | 0.91 | 0.79 / 0.10 / 0.11 |
| DINOv2 ViT-g/14 | 1536 x 3x14x14 | 214 | 0.86 | 0.94 | 0.75 / 0.12 / 0.13 |
| Muse Glimmer 1.5 mmproj | 1536 x 3x14x14 | 201 | 0.87 | 0.94 | 0.80 / 0.08 / 0.12 |

What the weights compute, in plain terms:
- Take a JPEG-style transform of the patch: a 2-D cosine transform, done separately for brightness, red-green and blue-yellow.
- Multiply each coefficient by a gain that depends only on its spatial frequency and colour channel. That is 22 numbers per channel for Qwen, about 66 in all.
- Brightness gets a band-pass gain, which rises to a peak at middle frequencies and then falls. This roughly undoes the 1/f spectrum of natural images.
- Colour gets a low-pass gain. Colour detail above about 5 cycles per patch is mostly ignored.
- The colour curves are nearly the same in all four models (pairwise correlation 0.82-0.93).
  The brightness curves differ in where they peak.
  The Qwen family and Muse Glimmer peak at about 0.1 cycles per pixel, while DINOv2 peaks at 0.25, so it puts more weight on fine detail.
- The two video frames of Qwen and Glimmer use nearly the same filter (cosine 0.94-0.97). No filter is motion-like, so these encoders do not detect motion in their first layer.

Muse Glimmer 1.5's vision encoder (`understand/glimmer_vision.py`, read from its GGUF, `glimmer_vision.json`) gives the same picture: 1,536 filters of 3x14x14, 87% of Gram energy on the DCT x colour diagonal, radial R^2 0.94, 80% brightness.
Its other parts:
- Position table (32x32 grid): 37% of its energy is one vector shared by every position.
  The rest is not smooth. The lowest 8x8 waves hold only 51% of the energy, and 197 directions hold 90%.
  Neighbouring positions have cosine 0.59. Beyond about 4 patches apart, the cosine falls to the shared floor of 0.36.
  So it encodes "which patch, locally" rather than a smooth coordinate system.
- Projector into the language model: the first matrix takes each 2x2 group of patches, using a separate block of weights for each of the four positions.
  Those blocks are almost orthogonal (cosine 0.003), so it keeps where in the group a feature was instead of averaging.
  The last matrix, into the 6,656-wide language model, uses 194 directions for half its energy and 535 for 90%. Vision reaches the language model through a fairly narrow channel.
- Attention, all 50 layers (`understand/glimmer_deep.py`, weights only):
  - In blocks 0-33, almost every head writes back the negative of what it reads: the median OV copy score is -0.97 to -1.0, and 621 of 800 heads score below -0.5.
  - From block 39 on, heads copy (+0.75 to +0.85 in blocks 45-49).
  - From position alone, layer 0's heads attend almost uniformly across the image: mean attention distance is 16.0-16.7 patches, against 16.7 for uniform attention.
  - Together: early and middle layers subtract a weighted average of the other patches from each patch (centre-surround, or "remove what the whole image shares"), and the last ten layers gather information.
    In code, layer 0 from position alone is "subtract the image mean", one line. How content changes the attention has not been read.
- Layer-0 MLP neurons, pulled back to pixels: mostly brightness edge and texture detectors (median colour share 0.21, median frequency 0.24 cycles per pixel).
- Naming late neurons with text tokens does not work as a static reading. I sent each last-layer neuron through the linearised projector and found the nearest Glimmer token embeddings.
  The answers are whitespace, punctuation and word pieces (median cosine 0.067).
  A second try (`understand/glimmer_lens2.py`) removed the mean and the top 10 directions of the token table, and compared against random directions sent through the same projector.
  Real neurons and random directions score the same (median top cosine 0.060 for both). So the static path from a vision neuron to words carries no readable concept.
  Concepts probably appear only after the language model's own layers process the visual tokens. A static neuron-to-word table is not a usable artefact.
- Depth statistics (`maps/MAP-glimmer-vision.md`): blocks 0-2 use about a quarter of their directions and shrink their input (norm scales 0.17-0.4). Rank and norm scale rise with depth.

Classification test (Imagenette, same pooling and ridge classifier for every bank): see section 4.

## 2. The image VAE decoder (Z-Image, FLUX.1 type): small tables reproduce most of it

Files: `decode/`. Real VAE round trip on the 500 held-out crops: 30.28 dB PSNR against the original.
Every number in the table below is PSNR against the real VAE decoder's output from the same latent.

| decoder (code only) | where the table comes from | numbers | stored size | PSNR vs real decoder |
|---|---|---|---|---|
| own latent pixel -> 8x8 patch | fitted to decoder outputs | 3,264 | **`tiny_decoder_r0.py` = 3,752 bytes** | 20.57 dB |
| 3x3 latent neighbourhood -> patch | fitted | 27,840 | 21 KB at 6 bits | 22.08 |
| 3x3 + squares, abs, tanh of the centre | fitted | 37,056 | **`tiny_decoder_r1x.py` = 39,203 bytes** | 22.84 |
| 5x5 + extras | fitted | 86,208 | 65 KB | 22.72 (6 bit) / 22.93 (float) |
| 4 linear regimes (k-means on the latent), 3x3 | fitted | 111,424 | 111 KB at 8 bits | 23.18 |
| 16 linear regimes | fitted | 445,696 | 446 KB | 23.64 |
| straight-through path of the weights, 17 numbers fitted | **weights** | 17 fitted + weights | see below | 21.08 (300 val crops) |

Bits per number: 6-bit tables lose almost nothing. 4-bit tables lose 0.5-1 dB, and 3-bit tables lose about 2 dB.

Reading the decoder from its weights alone (`decode/weights_vae.py`, no model run, no data except 17 numbers):
I multiplied the convolutions along the decoder's straight-through path (conv_in, the ResNet shortcuts, the upsampling convolutions and conv_out), leaving out the ResNet side branches.
This gives one fixed RGB pattern for each of the 16 latent channels.
Those patterns match the data-fitted table with median cosine 0.90 (lowest 0.85).
Used as a decoder with one gain per channel plus a bias, they reach 21.08 dB, which beats the data-fitted one-pixel table (20.57 dB).
So most of what the decoder does linearly is set by its straight-through path. The side branches and attention add the nonlinear detail.
Each channel's pattern keeps 67% of its energy inside its own 8x8 block. The rest spills into the neighbouring blocks, which is why the 3x3-neighbourhood tables do better.
Adding the ResNet side branches back in (linearised, with weight beta) makes the patterns slightly closer to the data table: cosine 0.915 at beta 0.05.
But PSNR goes down (20.92 dB at 0.05 and 20.02 at 0.1), so the plain straight-through reading is the best weight-only decoder I found.
As self-contained files (`decode/make_tiny_w.py`), these weight-read decoders score as follows on all 500 held-out crops:
`tiny_wdecoder_r1_beta0.0.py` is 29,533 bytes and gets 21.08 dB.
`tiny_wdecoder_r0_beta0.0.py` is 3,751 bytes and gets 18.81 dB, because cutting each pattern to its own block loses the spill.
Both take only 17 numbers from data.

The encoder, read the same way (`decode/weights_encoder.py`), mirrors the decoder.
Each latent channel reads pixels with nearly the same pattern its decoder counterpart paints (cosine 0.78-0.95, median 0.88), and the best match is always the same channel.
So along its straight-through path the VAE behaves like an analysis/synthesis transform pair, the same structure as JPEG's cosine transform.
With 32 fitted numbers, the weight-only encoder predicts the real latents with median R^2 0.58 per channel.
Most patterns paint brightness: 14 of 16 channels are 80-96% brightness. Only channels 8 and 9 (blue-yellow, 33-41%) and channel 2 (red-green, 16%) carry much colour.

The decoder's one attention layer (`decode/vae_attention.py`, weights only) is close to trivial.
Its query-key form has rank 1: a single direction holds over 90% of its energy.
So every pixel weights the others by the same single feature, which amounts to a global, feature-weighted average.
Its value-output path has small gain (0.24 of identity) and is slightly suppressive (copy score -0.17).
In code it is one 512-number key vector, one query vector, and a rank-49 output map for 90% of its energy.

What fails: everything stops at about 22-24 dB, against 30.3 dB for the real decoder.
The missing part is sharp detail: edges, text and fine texture.
A probe that adds small random changes to the latent shows the decoder is only partly linear, even for tiny changes.
Only 63-74% of the output change flips sign when the change flips sign.
Piecewise-linear tables gain about 1 dB per 4x more regimes, which is a poor trade for their size.
`decode/compare_decoders.png` shows original, real VAE, the 39 KB table and the 3.7 KB table side by side.

## 3. The LTX-2 video VAE: latents paint almost still blocks; motion lives in the nonlinear part

Files: `video/`. The latent is 128 channels per 32x32 pixels per 8 frames (1:136 compression).
The real VAE round trip scores 24.56 dB on held-out clips.

Linear table fitted to the decoder outputs (each latent voxel paints an 8-frame 32x32 block):
20.58 dB against the real decoder. By video: cat 22.5 dB, home recording 21.8 dB, screen capture 17.5 dB.
A 3x3 neighbourhood helps only a little (21.05 dB) and costs 32 M numbers.

What the table says about time (`video/compress_ltx.py`):
- 91% (median) of each channel's painted block is the same picture in all 8 frames.
- Of the part that changes, 82% follows one curve: a steady ramp from the first frame to the last.
- If time is dropped entirely, so that each channel paints one still patch, and the patches are stored at half resolution, PSNR falls only from 21.33 to 21.06 dB (mean per clip). The table shrinks 8x, to 0.37 MB at 6 bits.

What the weights say (`video/weights_ltx.py`, no model run):
- Encoder 3-D convolutions are causal: 64-74% of their weight sits on the newest frame. 36% of their energy is motion-like (past minus future).
- Decoder convolutions are symmetric in time. 21% of their energy is motion-like overall, and up to 42% in the middle block.
- The decoder's first layer reads the 128 latent channels unevenly: 29 channels carry half of its input energy, and 99 carry 90%.
  This weight-only ranking agrees with the data-fitted table's channel energies (correlation 0.93 on a log scale).
- The first layer alone does not show which channels carry motion. Its per-channel motion share is flat (0.11-0.19) and is uncorrelated with the data (r = 0.0).
- The encoder's input patch bank puts 44% of its energy on brightness and 56% on colour. The decoder's output bank puts 64% on brightness.
- Decoding a one-voxel change through the real decoder (an early probe) changes the image mostly along the edges that are already there.
  The change spreads over about 16 frames, and only 13% of it lands in the voxel's own 32x32 block.
  So the decoder edits existing structure rather than painting a fixed pattern, which is why linear tables plateau at about 21 dB.
- The three upsampling convolutions each write 8 sub-voxels (2 time steps x 2 x 2) per position (`video/ltx_upsamplers.py`).
  Only 24-26% of their weight energy is shared by all 8 sub-voxels, twice the level of unrelated blocks.
  The two time halves of each channel are far apart (median cosine 0.32, 0.26 and 0.15 from coarse to fine).
  So the decoder makes new time detail at every upsampling step, while a separate residual path carries the plain copy.
  In the data-fitted linear table this detail averages out to still patches, which places the decoder's motion in its content-dependent (nonlinear) part.
- The decoder's middle block is the narrowest stage (`video/ltx_midblock.py`). In each of its 5 ResNets, the first convolution is nearly rank one: one direction holds 77-87% of its energy.
  That direction is a blurred, single-signed mix of 500-670 channels over all 27 taps, written into about 80 output channels.
  It acts like a local gain control: a measure of "how much signal is here" that rescales a set of channels.
  As code it is a 1,024-weight channel mix, a box blur and an 80-channel output vector per ResNet.
- Weight statistics by depth and the open questions are in `maps/MAP-ltx2.md`.

## 4. Understanding: Imagenette classification without a neural network

Imagenette (10 ImageNet classes). Trained on train/ (9,469 images) and scored on val/ (3,925 images). Ridge settings were chosen on a held-out fifth of train.

| features | val top-1 | notes |
|---|---|---|
| hand-written (colour, gradients, LBP), earlier work | 70.3% | `../nonneural-vision` |
| Qwen3.5 patch filters as a fixed bank, earlier work | 70.0% | |
| k-means "visual words" (1,600 words of 6x6 patches, Coates-Ng 2011) | **79.9%** | `understand/kmeans_features.py`; dictionary 739 KB |
| hand + k-means + Qwen bank, one ridge over summed kernels | **80.25%** (top-5 97.2%) | weights 0.5 / 1 / 0.5 chosen on held-out train; adds only 0.35 points over k-means alone |

Filter-bank test (`understand/eval_banks.py`). Each bank is 768 filters of 16x16, used in the same way: stride 8, rectified responses pooled by mean and max over 5 regions, then ridge regression.

| bank | stored | val top-1 |
|---|---|---|
| Qwen3.5-0.8B patch filters (real weights) | 1.18 MB (bf16) | 69.6% |
| rebuilt from the 66-number gain curve (random rotation from a seed) | 66 bytes | 67.8% |
| plain cosine transform, no gains, random rotation | 0 bytes | 69.3% |
| random Gaussian filters | 0 bytes | **69.8%** |

So the 66 numbers describe the layer well, but for this classifier the layer's weights carry nothing useful beyond "a complete set of filters".
Random filters do as well as the trained ones.
Whatever the first layer contributes inside Qwen, it is about how later layers use it, and pooled rectified responses cannot exploit it.
This is a negative result about using first layers as feature extractors, not about the reading itself.

Muse Glimmer's first-layer filters (1,536 of 14x14, `eval_banks.py glimmer_mmproj real`) score 72.6% alone, 3 points above Qwen's 768.
That is not a like-for-like comparison: Glimmer's bank has twice as many filters, and I did not test random filters at that size.
Added to k-means in one ridge (`combine.py kmeans,glimmer_bank`), they give 79.3%, no better than k-means alone (79.9%).
So Glimmer's first layer adds nothing the k-means words lack.

ImageNet-1k was not available (the folder is still empty), so there is no ImageNet number.
After Trevor's rule I did not run Qwen3.5-0.8B as a zero-shot comparison. No measured local VLM number is included.

## 5. Generation: a 62 KB text-to-image and text-to-video file

Files: `generate/`. Prompt grid: 12 subjects x 6 settings. 48 pairs were used for fitting. 24 pairs (48 images) were held out, and every subject and setting appears in training, but never together.

What Z-Image's latents showed: at low resolution, a prompt's latent is close to a sum of a subject part, a setting part and a shared mean.
On held-out pairs this additive model explains 76% of the 2x2-grid latent variance, 67% at 4x4 and 61% at 8x8.
For comparison, the real model's own seed 0 predicts its seed 1 with 88%, 85% and 78%.
The rest is texture. I model it as random-phase noise with a stored spectrum per word.

`generate/nnv_gen_g8.py` (61,990 bytes, numpy only; texture at half strength) holds an 8x8x16 layout per word, the texture spectra and the 39 KB decoder table.
Texture strength is a trade-off. Full texture matches the real images' sharpness profile but adds speckle that lowers the layout score. I picked half strength.
It reads the prompt and makes a 512x512 image, a 24-frame morph between two prompts, or a clip of slowly drifting texture.

| measure on held-out prompts | ours | real model |
|---|---|---|
| prompt words parsed correctly | 144/144 | - |
| 32x32 colour layout, PSNR against the real image for the same prompt and seed | 13.4 dB for the file (half texture); 12.7 dB full texture; 13.6 dB no texture; 13.2 dB at a 16x16 grid with full texture (59 KB of tables) | 14.8 dB (seed 0 vs seed 1 of the real model) |
| same, with one average image for every prompt | 9.9 dB | |
| spectrum gap to real images (0 = same sharpness and noise profile) | 0.38 full texture, 0.70 half, 1.41 none | the 39 KB decoder on real latents: 0.38 |

What it looks like (`generate/heldout_real_vs_code_g8.png`): the right colours in the right places, such as a red blob for "red apple", dark scenes for "at night" and an orange blob for "parachute".
There are no object shapes, and the texture is speckle.
Decoding our latents with the real VAE (`heldout_real_vs_ourlatents_realvae.png`) looks the same.
So the generator's latents are the weak link, not the decoder.
This is far from the real model: it does not draw a dog or a church.

The weight study of Z-Image's 6B transformer was not done. That is where the shape knowledge lives.

## Sizes of what the system needs at inference

| part | bytes |
|---|---|
| image decoder, small (`decode/tiny_decoder_r0.py`) | 3,752 |
| image decoder, better (`decode/tiny_decoder_r1x.py`) | 39,203 |
| generator + decoder (`generate/nnv_gen_g8.py`) | 61,990 |
| patch-embedding gain curves (4 models) | 57-66 numbers each, under 100 bytes each |
| k-means classifier: dictionary + whitening (float32, unpacked) | 739,018 (+ ridge weights 8,000 x 10) |
| LTX-2 still-patch video decoder table at 6 bits | about 371,520 |

## What is not done, and what fails

- Shapes. The generator has none, so held-out images are colour layouts, not objects.
- Sharp detail. Code decoders stop at about 22-24 dB, against 30 dB for the real one.
- Real video motion. The video demos are a morph between layouts and drifting texture, not object motion.
- No speech work. That is another agent's part of the project.
- No reinforcement learning or continual learning in this part.
- The Z-Image transformer and the LTX transformer were not studied. LTX-2.5 needs its terms accepted first.
- Content-based attention (what the query-key forms do on real patch content) was not read, in either the VAE or Glimmer.
- The same-Gram filter-bank control and the remaining Glimmer depth statistics were cut for time.

## Reproducing

Python: `/srv/ai/projects/nonneural-visual/.venv312` (torch 2.8 CPU/GPU, diffusers 0.44). Data and model outputs are in `/srv/ai/projects/nonneural-visual/`.
Every heavy step ran under `systemd-run --user` with a memory cap and nice 10.
