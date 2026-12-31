# Map: Z-Image VAE (FLUX.1-type AutoencoderKL)

Version 1, 31 Dec 2026. This file is updated as findings come in, and the open questions are listed at the end.
Source: `/srv/ai/models/Z-Image-Turbo/vae` (config + 244 tensors, 84 M parameters). Read from the files; the model is not run for this map.

## Data flow

```
pixels 3 x H x W (scaled to [-1,1])
 ENCODER
  conv_in 3x3: 3 -> 128
  down block 0 (128): 2 ResNets, stride-2 conv            H/2
  down block 1 (256): 2 ResNets (first changes width), stride-2 conv   H/4
  down block 2 (512): 2 ResNets, stride-2 conv            H/8
  down block 3 (512): 2 ResNets (no downsampling)
  mid: ResNet -> self-attention (1 head, 512) -> ResNet
  GroupNorm(32) -> SiLU -> conv_out 3x3: 512 -> 32 = 16 means + 16 log-variances
 LATENT 16 x H/8 x W/8   (the diffusion model sees (z - 0.1159) * 0.3611)
 DECODER
  conv_in 3x3: 16 -> 512
  mid: ResNet -> self-attention (1 head, 512) -> ResNet
  up block 0 (512): 3 ResNets, nearest x2 + 3x3 conv     H/4
  up block 1 (512): 3 ResNets, nearest x2 + conv          H/2
  up block 2 (256): 3 ResNets (1x1 shortcut 512->256), x2 + conv   H
  up block 3 (128): 3 ResNets (1x1 shortcut 256->128)
  GroupNorm(32) -> SiLU -> conv_out 3x3: 128 -> 3
```
ResNet = x + conv2(SiLU(GN2(conv1(SiLU(GN1(x)))))), with a 1x1 shortcut when the width changes.
Nothing is shared between blocks. The two attention layers are the only places where information can travel further than a convolution's reach.

## Stage roles (hypotheses, with status)

| stage | hypothesis | evidence so far |
|---|---|---|
| decoder straight-through path (conv_in, shortcuts, upsampling convs, conv_out) | sets what each latent channel paints: a fixed, smooth RGB pattern about 1.5 latent pixels wide | **supported**: composing only these weights gives patterns with cosine 0.90 to the data-fitted table, and 21.1 dB as a decoder with 17 fitted numbers (`decode/weights_vae.py`) |
| decoder ResNet side branches | add sharp, content-dependent detail (edges, texture), the part missing from linear tables (22-24 dB against 30 dB) | indirect: linearised branches do not help PSNR, so their useful action is nonlinear. To test: read the branch weights layer by layer in the context of the straight-through features that feed them |
| decoder mid attention | a global, feature-weighted average (scene-level colour or brightness context) | **supported by weights**: query-key form has rank 1; value-output gain 0.24, slightly suppressive |
| encoder conv_in | an edge and colour filter bank on 3x3 pixels | to read |
| latent channels (decoder view) | a few colour channels plus many brightness-structure channels | **supported** (patterns composed along the straight-through path): 14 of 16 channels paint 80-96% brightness. Channels 8 and 9 carry blue-yellow (33% and 41%), and channel 2 carries some red-green (16%). Almost none of the patterns is a flat colour fill (0-10% of each colour part is flat). Average frequency is 0.05-0.08 cycles per pixel: smooth shapes about 12-20 px across. So colour is coded by very few channels, as in JPEG chroma |
| encoder straight-through path | the encoder reads with the same patterns the decoder paints (a matched analysis/synthesis pair, like an orthogonal transform) | **supported** (`decode/weights_encoder.py`, weights only): each latent channel's reading pattern matches its own decoder painting pattern with cosine 0.78-0.95 (median 0.88). For all 16 channels the best-matching decoder pattern is the same channel. Used as an encoder with 32 fitted numbers (a gain and offset per channel), these readings predict the real latents with median R^2 0.58 (0.24-0.80 by channel) |

## Global statistics by depth

From `maps/weight_stats.py zimage_vae` (`stats_zimage_vae.json`). Ranks are fractions of each matrix's smaller side; convolutions are flattened to output x (input x 3 x 3).

| stage | matrices | RMS weight (median) | effective rank / size (median) | rank for 90% / size (median) | top direction share (max) |
|---|---|---|---|---|---|
| decoder.conv_in | 1 | 0.0528 | 0.68 | 0.64 | 0.031 |
| decoder.conv_out | 1 | 0.0143 | 0.99 | 1.00 | 0.411 |
| decoder.mid_block | 8 | 0.0307 | 0.43 | 0.47 | 0.992 |
| decoder.up_blocks.0 | 7 | 0.0325 | 0.65 | 0.63 | 0.047 |
| decoder.up_blocks.1 | 7 | 0.0372 | 0.67 | 0.66 | 0.033 |
| decoder.up_blocks.2 | 8 | 0.0374 | 0.62 | 0.61 | 0.041 |
| decoder.up_blocks.3 | 7 | 0.0403 | 0.55 | 0.60 | 0.140 |
| encoder.conv_in | 1 | 0.1204 | 0.91 | 0.81 | 0.075 |
| encoder.conv_out | 1 | 0.0577 | 0.17 | 0.41 | 0.651 |
| encoder.down_blocks.0 | 5 | 0.0394 | 0.56 | 0.57 | 0.101 |
| encoder.down_blocks.1 | 6 | 0.0487 | 0.52 | 0.54 | 0.070 |
| encoder.down_blocks.2 | 6 | 0.0472 | 0.47 | 0.52 | 0.084 |
| encoder.down_blocks.3 | 4 | 0.0457 | 0.49 | 0.48 | 0.088 |
| encoder.mid_block | 8 | 0.0507 | 0.24 | 0.34 | 0.197 |

Norm scales: median 0.962, range 0.777-1.590 (mean of each scale vector).

What this says:
- The decoder body is close to full rank: most convolutions need about 60% of their directions for 90% of the energy.
  So there is no large low-rank shortcut inside it. Compression has to come from understanding its function, not from factorising matrices.
- The decoder's middle block contains one direction with 99% of a matrix's energy. That is the rank-1 query-key form of the attention layer.
- The encoder's conv_out is dominated by one direction (65%, effective rank 0.17 of 32). The 16 log-variance outputs are nearly one shared pattern, so the encoder's uncertainty is almost a single number per pixel.
- The encoder's middle block has lower rank (0.34) than the rest of the encoder.
- Norm scales stay near 1 (median 0.96), so no stage is switched off or strongly amplified by its norms.

## Open questions

- What do the side branches of the last up block compute, given the straight-through features entering them?
- Are the 16 latent channels split into colour and structure channels? Read conv_out of the encoder together with conv_in of the decoder.
- Answered: yes, approximately. Encoder reading and decoder painting patterns match channel by channel (median cosine 0.88).
- Which channels does the weight-only encoder miss (channels 3, 5 and 10 have R^2 0.24-0.36)? These are probably where the side branches matter most.
