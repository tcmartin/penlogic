# Map: Muse Glimmer 1.5 vision encoder and projector

Version 1, 31 Dec 2026. Updated as findings come in.
Source: `/srv/ai/models/muse-glimmer-1.5-30b/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (Q4_1/Q8_0 blocks, F32 embeddings, BF16 projector).
The language model's token table comes from `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (202,048 tokens x 6,656).
Read on the CPU, one tensor at a time.

## Data flow

```
image (two frames for video; a still image uses the same frame twice), scaled to [-1,1]
 patch embedding: 14x14 pixels x 3 colours x 2 frames -> 1536 (no bias)
 + learned position table (32 x 32 grid; larger images need it resized)
 pre_ln
 50 x [ ln1 -> self-attention (16 heads x 96, q/k/v/out with biases) -> residual
        ln2 -> MLP 1536 -> 8960 -> 1536 (GELU) -> residual ]
 post_ln
 2x2 patch merge: 4 x 1536 = 6144
 projector: mm.0 6144 -> 4096, mm.1 4096 -> 4096, mm.2 4096 -> 6656 (no biases; activations between them assumed)
 -> 6,656-wide vectors placed among the language model's token embeddings
```
Image size 896 px means 64 x 64 patches and 32 x 32 merged tokens: 1,024 visual tokens.
It is unknown whether there is also rotary position inside attention: the GGUF does not say.

## Stage roles (hypotheses, with status)

| stage | hypothesis | evidence so far |
|---|---|---|
| patch embedding | an opponent-colour cosine transform with a band-pass brightness gain and a low-pass colour gain | **supported**: 87% of Gram energy on the DCT x colour diagonal; radial curve R^2 0.94; 80% brightness; the two frames are nearly identical (cosine 0.97) |
| position table | a shared offset (37% of energy) plus a local "which patch" code | **supported**: neighbour cosine 0.59, down to the 0.36 floor beyond about 4 patches; not smooth (51% of energy in the lowest 8x8 waves) |
| early attention | local mixing by position | queued: layer-0 QK read on the position table (`understand/glimmer_deep.py`) |
| all heads, OV | copying heads versus suppressing heads by depth | queued: OV eigenvalue copy score for 50 x 16 heads |
| MLP | colour and texture detectors early, object parts late | queued: layer-0 neurons pulled back to pixels; last-layer neurons through the projector to the nearest text tokens |
| projector | keeps where in each 2x2 group a feature was, then squeezes into a narrow part of the language model's space | **supported**: the four position blocks of mm.0 are orthogonal (cosine 0.003); mm.2 uses 194 directions for 50% and 535 for 90% of its energy |

## Global statistics by depth

Pending: `maps/weight_stats.py glimmer_vision` is queued.

## Open questions

- Which layer first mixes distant patches?
- Do late MLP neurons name objects when sent through the projector, or does the linearised projector scramble them?
- Is anything in the first layer useful for Imagenette beyond k-means? Queued: Glimmer bank features plus k-means in one classifier.
