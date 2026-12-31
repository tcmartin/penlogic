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

__REST__
