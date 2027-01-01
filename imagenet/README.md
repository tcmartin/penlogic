# ImageNet-1k without a neural network

An ImageNet-1k classifier that runs no neural network. It is the classic 2010-2012 recipe:
dense SIFT-like and colour descriptors, Fisher vectors against fixed Gaussian mixtures, and one linear
classifier per class. Everything is image filtering, table lookups and matrix arithmetic.

__RESULTS__

## How it works

1. **Decode** (CPU): JPEG -> RGB. The centre is cropped to an aspect ratio of at most 1.6, then the image is
   resized to one of three fixed shapes: 160x160, 160x212 or 212x160 (at most ~20% stretch).
2. **Descriptors**: dense SIFT-like gradient histograms (4x4 cells x 8 orientations = 128 dims) at cell sizes
   4, 6 and 8 px on a 4 px grid, RootSIFT-normalised (about 3,700-5,000 per image); and colour descriptors
   (4x4 cells x mean and standard deviation of 3 opponent colour channels = 96 dims, about 1,200-1,700 per image).
3. **PCA**: SIFT 128 -> 64 dims, colour 96 -> 48 dims, whitened; the patch's (x, y) position is appended
   (Sanchez et al. 2012's spatial augmentation instead of a spatial pyramid).
4. **Fisher vectors**: gradients of a diagonal GMM (256 Gaussians for SIFT, 128 for colour) with respect to
   means and variances, then signed square root and L2 normalisation per block.
   SIFT gives 33,792 dims and colour 12,800, so 46,592 in all.
5. **4-bit codes**: each entry is scaled by sqrt(block dim) x 2, rounded and clipped to [-7, 7], and two entries
   are packed per byte: 23,296 bytes per image (cosine 0.983 with the float vector).
6. **Classifier**: 1,000 one-vs-rest logistic regressions (linear), trained by SGD.

The same descriptor code exists twice with the same definitions: numpy/OpenCV (`feats.py`, used on the CPU)
and batched torch (`tfeats.py`, used on the GPU). Their codes agree on 99.85% of entries (cosine 0.99994).

Files:

| file | what |
|---|---|
| `make_split.py` | index of all 1,281,167 training images; dev split = per class, the 25 images with the smallest sha256(image path) |
| `feats.py`, `tfeats.py`, `fv.py`, `pipeline.py` | descriptors, PCA/GMM/Fisher vector, the frozen pipeline |
| `fit_model.py` | fits PCA + GMM tables on 8,000 training images from shards 0-19 (no dev images) |
| `extract.py`, `run_extract.sh` | one pass over the shards that writes 4-bit codes for the dev split and a training subset |
| `train_clf.py` | one-vs-rest logistic regression on the GPU (small memory: 50 classes at a time) |
| `score.py` | the sealed-evaluation script |
| `pilot.py`, `pilot_data.py`, `pilot_results.jsonl` | the 100-class pilot, including the weight-reading tests |
| `make_dev_shards.py` | writes 2,494 dev images into 3 parquet files to test `score.py` |
| `model/` | the frozen tables and classifier |

## Pilot and the weight-reading test (100 classes)

`pilot.py`: classes 0, 10, ..., 990 from training shards 0-19 (no dev images), about 67 training and 17 test
images per class, kernel ridge on the Fisher vectors. One run, numbers in `pilot_results.jsonl`.

| descriptor block | top-1 | top-5 |
|---|---|---|
| dense SIFT Fisher vector | 37.4% | 59.9% |
| colour Fisher vector | 37.4% | 62.0% |
| SIFT + colour | **46.2%** | 70.3% |
| raw 14x14 patches projected on Muse Glimmer's first-layer subspace (top 64 directions) | 34.1% | 61.1% |
| same patches, top-64 PCA of the data (weight-free control) | 34.2% | 60.6% |
| same patches, random 64-dim subspace | 29.8% | 54.0% |
| raw 16x16 patches on Qwen3.5-0.8B's first-layer subspace | 29.0% | 55.7% |
| same patches, data PCA (control) | 32.6% | 59.6% |
| SIFT + colour + Glimmer patches | 47.5% | 71.6% |
| SIFT + colour + PCA patches (control) | 47.7% | 70.8% |

What was read from weights: the first-layer patch filters of Muse Glimmer 1.5 (1,536 x 3x14x14, from its mmproj GGUF)
and Qwen3.5-0.8B (768 x 3x16x16), as fixed projections for raw patches. Glimmer's subspace is exactly as good as
plain PCA of the data (34.1% vs 34.2%, and 47.5% vs 47.7% on top of SIFT + colour); Qwen's is worse than PCA
(29.0% vs 32.6%). Neither beats the weight-free control, so nothing read from weights is in the final model.
This matches the Imagenette result in `../README.md`: first-layer filters amount to "a complete set of local
filters", which the data's own PCA already gives. The patch block added about 1.3 points over SIFT + colour,
but it costs CPU time this machine didn't have, so it was left out.

## What helped and what didn't (dev split, 25,000 images)

| change | dev top-1 | dev top-5 | notes |
|---|---|---|---|
| 200 images per class, softmax, 3 epochs (CPU) | 24.7% | 44.0% | `train_clf.py`, lr 60 with centred features; lr 2 and 8 learned far too slowly |
| + pair specialists for the 300 most confused pairs | +0.6 | | 24.5% -> 25.1% on the half of dev not used to pick the threshold (`confusions.py`) |
| + test-time mirror averaging | +0.1 | +0.3 | 24.7% -> 24.8%; not worth doubling the run time, left out (`flip_eval.py`) |
| class-sampled softmax (32 classes per step), 3 passes | 22.5% | 42.2% | `train_gpu.py` on CPU: 2.2 points below the full softmax, about 8x less arithmetic |
| 4-bit codes instead of floats | | | cosine 0.983 to the float vectors; 23 KB per image |

## Compute notes (measured on this machine, Dec 31)

The machine has 4 cores shared with many other jobs (load average 30-110 during this work), so our niced
processes usually got well under one core in total. The GPU beside Glimmer had 0.7-1.8 GB free, changing minute to minute.

| path | throughput | memory |
|---|---|---|
| CPU: 4 worker processes, numpy/OpenCV SIFT + torch Fisher vectors | 12-18 images/s (7-8 when sharing with other work) | ~2 GB |
| GPU via gpu_run.sh, batch 2, eager torch | 8-16 images/s | ~390 MB (CUDA context alone is 256-302 MB) |
| GPU, batch 4 | 14 images/s under load (31 images/s in a quiet moment) | ~490 MB |
| GPU, CUDA graphs | not used: one batch-2 graph holds an 80 MB pool, too big for the slice | |

Per image on one core: decode 3 ms, dense SIFT 17-19 ms, SIFT Fisher vector 22 ms, colour 2 + 4 ms.
A CPU and a GPU extractor can work on the same pass: each shard is claimed once (`extract.py`).
The CPU extractor was once killed by the 4 GB memory cap while it held the 24 GB output as a writable memmap;
it now writes rows with `pwrite`.

__MORE__

## Published non-neural ImageNet numbers

- Sanchez, Perronnin, Mensink, Verbeek, "Image Classification with the Fisher Vector: Theory and Practice",
  IJCV 105(3), 2013 ([PDF](https://pure.uva.nl/ws/files/19494509/SanchezIJCV2013.pdf)). ILSVRC 2010 (1.2M training
  images): 64K-dim Fisher vectors (SIFT + local colour statistics, 256 Gaussians each, no spatial pyramid,
  one-vs-rest linear SVMs) reach 73.1% top-5; 4K-dim Fisher vectors reach 39.7% top-1. The paper quotes
  Sanchez & Perronnin (CVPR 2011) at 74.5% top-5 with 1M-dim vectors, and the 2010 winner (NEC-UIUC) at 71.8% top-5.
- Russakovsky et al., "ImageNet Large Scale Visual Recognition Challenge", IJCV 2015
  ([arXiv:1409.0575](https://arxiv.org/abs/1409.0575)). ILSVRC 2012 classification: ISI (Fisher vectors)
  26.2% top-5 error and XRCE (Fisher vectors) 27.1%, against 15.3% for SuperVision (AlexNet).
- Our setup is much smaller than those: images of 160x212 pixels instead of about 100k pixels, 5,000 instead of
  about 10,000 descriptors per image, 4-bit codes, and a CPU shared with many other jobs.
  Our dev split is drawn from the training set; the published numbers are on the official val/test sets.

