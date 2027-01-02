# Visual lessons in chat

The ordinary chat and text learner remain non-neural. Two explicit image
commands add an optional CPU neural encoder. In all four modes the classifier
is kernel ridge regression fitted to the examples in one user message. It does
not save the images or change shared weights.

Start the server with NumPy and Pillow installed. Use an environment with
PyTorch for the optional encoder. This machine already has the local weights.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python chat.py --serve 18090
```

Send one text part and several inline PNG or JPEG image_url parts through the
chat completions API. Put the labeled images in the same order as the labels.
The final image is the query. Use at least two classes and at most 32 examples.
The request body must fit the server's 2 MB limit. Leave the tools list empty.

| Text part for four examples and one query | What it uses |
|---|---|
| `Classify images: east, east, west, west` | Grayscale pixels and low-frequency cosine coefficients |
| `Spatial images: east, east, west, west` | Two RGB grid sizes and color distribution |
| `JEPA images: east, east, west, west` | A neural encoder from the local JEPA project |
| `Hybrid images: east, east, west, west` | The spatial options plus the neural encoder |

Spatial and hybrid modes need at least two examples per class. They choose a
representation by leaving each labeled image out of the ridge fit in turn,
then comparing accuracy and squared error. Centering uses the full support set.
The query does not influence the choice. Hybrid mode runs the encoder even
when a simpler representation wins.

## What the compression kept

The source is the local jepa-sadl-20261214 weights/model.safetensors file.
The compiler drops the action head, predictor and other unused parts. It
quantizes convolution and linear weights to signed bytes with per-output
scales. The resulting archive occupies 5,717,679 bytes versus 83,824,520 for
the entire source checkpoint. The runtime expands weights to CPU float32.
This comparison measures disk size and includes the effect of dropping modules.

On 256 freshly rendered T-pushing scenes at 112 pixels, the mean cosine
similarity between original and compact encoder outputs was 0.999986. A
classifier learned from the first 32 frames and predicted the quadrant of
each object in the remaining 224. The original encoder got 143 pusher and
125 block quadrants correct. The compact one got 142 and 125. Raw RGB grids
got 67 and 203. These are static location tests, not robot control trials.

A second comparison used four fresh seeds with 24 examples and 96 queries
each. All options received the same images and example labels.

| Representation | Pusher / 384 | Block / 384 |
|---|---:|---:|
| 14 by 14 color grid | 93 | 310 |
| 4 by 4 color grid | 118 | 329 |
| Color moments | 283 | 294 |
| Compact JEPA | 229 | 175 |
| Hybrid selection | 269 | 311 |

The selector chose JEPA on one of eight fits. The best simple feature
depended on the object. These results do not justify enabling a neural encoder
for every request.

An earlier attempt compressed the patch filters into 32 grayscale directions
in a 6,770-byte archive. On 300 five-way episodes from scikit-learn's digits
data it got 4,635 of 6,000 decisions right. Pixels plus cosine coefficients got
4,910. The patch projection remains an experiment. The first half of each
digit class supplied examples and the second half supplied queries. Images
can recur between episodes. We did not use MMLU or ARC questions.

## Reproduction

Run in a fresh checkout with the local sibling project available. Install
safetensors for the encoder export and scikit-learn for the digit comparison.
The two compilers create new archives next to the checkout. They refuse to
overwrite an existing archive. PENLOGIC_JEPA and PENLOGIC_PATCH can point the
loaders at other copies. Use trusted local archives.

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PROJECT=../../jepa-sadl-20261214
python jepa_patch.py "$PROJECT/weights/model.safetensors"
python jepa_sensor.py "$PROJECT/weights/model.safetensors"
python patch_eval.py
python sensor_eval.py "$PROJECT"
python hybrid_eval.py "$PROJECT"
python -m unittest test_visual_lesson
```

The comparison scripts import the original simulator and model from that
project. Runtime chat needs only the selected archive and the dependencies
above. [Run logs](results/visual/) include all baselines.
