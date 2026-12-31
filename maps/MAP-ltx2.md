# Map: LTX-2 video VAE

Version 1, 31 Dec 2026. Updated as findings come in.
Source: `Lightricks/LTX-2` `vae/` (184 tensors, 1.22 B parameters, bf16). LTX-2.5 is gated, and the account has not accepted its terms.
Read from the files; the model is not run for this map. (An early probe decoded one-voxel changes; see the README.)

## Data flow

```
video 3 x T x H x W (T = 1 + 8k)
 ENCODER (causal in time: a frame only sees itself and earlier frames)
  patchify 4x4 pixels -> 48 channels, order (colour, column, row)
  conv_in 3x3x3: 48 -> 128
  down 0 (128): 4 ResNets; conv 128 -> 64, then space-to-depth 2x2       -> 256 ch, H/8
  down 1 (256): 6 ResNets; conv 256 -> 256, then time-to-depth x2         -> 512 ch, T/2
  down 2 (512): 6 ResNets; conv 512 -> 128, then (t,h,w) x2 to depth      -> 1024 ch, T/4, H/16
  down 3 (1024): 2 ResNets; conv 1024 -> 256, then (t,h,w) x2 to depth    -> 2048 ch, T/8, H/32
  mid (2048): 2 ResNets
  conv_out 3x3x3: 2048 -> 129 = 128 means + 1 shared log-variance
 LATENT 128 x (1 + T/8) x H/32 x W/32; stored latents_mean/std (128 each) normalise it
 DECODER (not causal)
  conv_in 3x3x3: 128 -> 1024
  mid (1024): 5 ResNets
  up 0: conv 1024 -> 4096, depth-to-(t,h,w) x2 -> 512 ch (plus a residual upsample of the input); 5 ResNets at 512
  up 1: conv 512 -> 2048 -> 256 ch at x2; 5 ResNets at 256
  up 2: conv 256 -> 1024 -> 128 ch at x2; 5 ResNets at 128
  conv_out 3x3x3: 128 -> 48 -> unpatchify to 4x4 pixels x 3 colours
```
There are no attention layers and no learned norm scales: the ResNets hold no norm tensors.
All movement of information is by 3x3x3 convolutions and by reshaping depth into space and time.
Resolution grows only in the upsampling convs. Each one writes 8 sub-voxels (2 in time x 2 x 2 in space) per input position.
So its weights say directly how a coarse voxel becomes 8 finer ones, including how the two time steps differ.

## Stage roles (hypotheses, with status)

| stage | hypothesis | evidence so far |
|---|---|---|
| encoder convs | causal motion detectors that read mostly the newest frame | weights: 64-74% of each kernel's energy on the newest tap; 36% motion-like (past minus future) |
| latent | 128 channels: about 30 carry most of the signal; motion is not channel-specific | weights: 29 channels carry 50% of the decoder's input energy and 99 carry 90%; this ranking matches data (r = 0.93, log scale). Per-channel motion share is flat (0.11-0.19) and does not match data (r = 0.0) |
| decoder linear part | each latent voxel paints a nearly still 32x32 patch (91% still) plus a ramp | data-fitted table; still-only half-resolution table loses 0.27 dB |
| decoder mid block | where time detail is made: the most motion-like weights in the decoder (up to 42%) | weights only |
| upsampler convs | split each voxel into 2 time steps; how different the two halves are is the decoder's own motion synthesis | **read** (`video/ltx_upsamplers.py`): the share of weight energy common to all 8 sub-voxels is 0.24-0.26, twice what unrelated blocks would give (1/8). Time, row and column differences each hold 0.12-0.15, about the level of unrelated blocks. The rest (0.33-0.38) is interactions. The two time halves of a channel have median cosine 0.32, 0.26 and 0.15 (up0 to up2). So the convs write 8 largely separate sub-voxels around a shared core, and the plain copy of the coarse voxel goes through the separate residual upsample (depth-to-space of the input, repeated). Time detail is created at every upsampling, and more independently at finer scales |

## Global statistics by depth

Pending: `maps/weight_stats.py ltx2_vae` is queued.

## Open questions

- Answered: the time halves differ (median cosine 0.15-0.32). Next: is the difference a fixed motion basis? SVD of (t1 - t0) blocks per upsampler, read together with the residual path's copy.
- Why does a linear table (fitted to data) see 91% still patches when the upsamplers write different time halves? Likely because the time differences are driven by content through the ResNet nonlinearities and average out over many clips. This needs a probe or a per-content fit.
- Does conv_out paint mostly brightness (64%) with colour carried at low resolution?
- Is the encoder's shared log-variance channel constant?
