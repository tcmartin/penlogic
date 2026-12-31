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
| layer-0 attention, by position | local mixing by position | **rejected** (`understand/glimmer_deep.py`): from the position table alone, all 16 heads attend almost uniformly over the 32x32 grid. The correlation of logit with distance is -0.02 to -0.08, and the mean attention distance is 16.0-16.7 patches, against 16.7 for perfectly uniform attention |
| attention OV circuits | copying versus suppressing by depth | **read**: in blocks 0-33 the median head has copy score -0.97 to -1.0: it writes back the negative of what it reads. 621 of 800 heads score below -0.5. From block 39 on, heads turn positive, reaching +0.75 to +0.85 in blocks 45-49 (93 heads above +0.5) |
| gestalt of the above | early and middle blocks subtract a weighted average of the other patches from each patch (centre-surround, or "remove what is common to the image"); the last ~10 blocks gather and copy information into each patch | consistent with both findings: uniform positional attention with a negative OV means "subtract the image-wide mean" in layer 0. Content-based attention was not read yet |
| layer-0 MLP | colour and texture detectors | **read**: the 8,960 neurons, pulled back to pixels through the patch filters, are mostly brightness detectors (median colour share 0.21; 6% are mostly colour) at fairly high frequency (median 0.24 cycles per pixel): edge and texture detectors |
| last-layer MLP -> text tokens | late neurons name objects | **not supported (first try)**: through the linearised projector, the nearest token embeddings are whitespace, digits and word pieces, with median cosine 0.067. The second try (centred embeddings, top 10 token-table directions removed) scores the same as random directions (median top cosine 0.060 vs 0.060), so the static projection names nothing. Rejected as a route to a concept table |
| projector | keeps where in each 2x2 group a feature was, then squeezes into a narrow part of the language model's space | **supported**: the four position blocks of mm.0 are orthogonal (cosine 0.003); mm.2 uses 194 directions for 50% and 535 for 90% of its energy |

## Global statistics by depth

From `maps/weight_stats.py glimmer_vision` (sampled blocks 0, 1, 2, 10, 15, 20, 25; the run was cut short so that the deep reading could go first; `stats_glimmer_vision.log`).
Ranks are fractions of the smaller side.

| block | attention q/k/v/out effective rank | attention rank for 90% | MLP up/down effective rank | MLP rank for 90% | ln1 scale (mean) | ln2 scale (mean) |
|---|---|---|---|---|---|---|
| 0 | 0.16-0.35 | 0.23-0.27 | 0.23 / 0.31 | 0.43-0.45 | 0.17 | 0.26 |
| 1 | 0.16-0.27 | 0.21-0.28 | 0.44 / 0.42 | 0.44-0.51 | 0.28 | 0.69 |
| 2 | 0.16-0.25 | 0.19-0.24 | 0.27 / 0.32 | 0.36-0.37 | 0.21 | 0.42 |
| 10 | 0.24-0.35 | 0.25-0.32 | 0.40 / 0.52 | 0.47-0.54 | 0.67 | 1.05 |
| 15 | 0.26-0.34 | 0.26-0.31 | 0.41 / 0.51 | 0.51-0.55 | 0.68 | 1.25 |
| 20 | 0.33-0.37 | 0.32-0.34 | 0.54 / 0.60 | 0.60-0.61 | 0.90 | 1.38 |
| 25 | 0.40-0.46 | 0.38-0.41 | - | - | - | - |
| projector mm.0 / mm.1 / mm.2 | 0.33 / 0.47 / 0.17 | 0.37 / 0.46 / 0.13 | | | | |

What this says:
- The early blocks (0-2) are simple. Their attention and MLP matrices use only about a quarter of their directions, and their norms scale the input down (0.17-0.4).
  That fits low-level work: smoothing, local mixing and colour or edge features.
- Rank and norm scale rise steadily with depth, so later blocks do more varied work.
- The projector's last matrix is the narrowest part of the whole path (effective rank 0.17).

## Open questions

- Which layer first mixes distant patches?
- Do late MLP neurons name objects when sent through the projector, or does the linearised projector scramble them?
- Answered: the first layer adds nothing for Imagenette beyond k-means. Alone it scores 72.6% (1,536 filters); combined with k-means it scores 79.3%, against 79.9% for k-means alone.
- Next: read the content-based QK of the early layers. Do the negative-OV heads attend to similar-looking patches (subtract the local texture mean) or to neighbours?
