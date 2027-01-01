# What survived the transfer from Glimmer?

Glimmer's weights helped PenLogic learn new word categories from a few
examples. We couldn't show the same benefit on four-choice science questions.

## Try the learner

In `python3 -S chat.py`, send these turns with the compiled tables installed.

```text
Learn labels: piano -> L; trumpet -> L; red -> Q; blue -> Q
Classify: green
Add labels: horse -> V; dog -> V
Classify: piano
```

The answers are Q and L. You choose the labels. Each chat can hold up to 48
examples. The HTTP client must send the earlier turns. A new “Learn labels”
turn starts a fresh lesson. Adding an example preserves explicit labels. A new
class can still change predictions on unseen words. The one-shot JSON version
accepts a question and examples in the same turn.

```text
/classify {"examples":[["red","Q"],["blue","Q"],["trumpet","L"],["piano","L"]],"query":"green"}
```

## What we read

We opened the local Muse-Glimmer-1.5-30B-UD-Q4_K_XL GGUF on CPU. We read
15,731 word rows from each of the input and output tables, plus the attention
key matrices from blocks 0, 26 and 51. Each key matrix has 256 rows and
6,656 columns. The compiler projects input words onto the normalized key
directions. For the vocabulary tables it sums signed, permuted coordinates
into 512 buckets. It centers, normalizes and quantizes each set of features to
signed bytes. These five tables occupy about 27 MiB. No transformer runs.

At chat time each user example becomes a point in this space. PenLogic computes
pairwise similarities, adds 0.15 to the diagonal and solves a small linear
system. It sums the coefficients by label. For multiple words it normalizes the
sum of available word vectors. This loses word order and ignores missing words.
The weight fit approximates a mixture of five predictors by fitting their
scores on training episodes, clipping negative weights, then using the resulting
mixture inside a single kernel ridge classifier.

## Five-way category transfer

We used the first noun sense and first direct hypernym in the
[WordNet archive](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip).
We kept sibling groups with at least five covered words. The fit used 250
episodes drawn from 152 groups with 1,309 words. The test used the other 152
groups with 1,273 words. Each of 400 test episodes assigned new labels to five
groups, gave two examples per group and asked about three more per group.
Words recur across episodes. The 6,000 decisions are not independent.

| Features | Correct | Accuracy |
|---|---:|---:|
| Permuted word identities | 1,228 | 20.47% |
| Input | 2,834 | 47.23% |
| Output | 3,616 | 60.27% |
| Equal input and output | 3,736 | 62.27% |
| Refit input and output | 3,744 | 62.40% |
| Refit with all three key projections | 4,001 | 66.68% |

The classifier never sees the test groups during coefficient fitting. Glimmer
may have seen the words and their relationships during its own training. This
experiment tests transfer, not discovery of new concepts from scratch. The
chat implementation matched the vectorized predictions on 60 sampled decisions.

## Four-choice science questions

A separate ranker uses similarities and a 512 by 512 correlation matrix.
Training adds the outer product of each question vector and its correct answer
vector minus the mean of its four candidates. Cross-fitting keeps an example
from building its own association score during fitting. Ridge regression learns
39 scoring weights. Chat marks these guesses as unverified.

We split the SciQ training parquet by normalized support hash, removed duplicate
questions and required four distinct choices and nonempty support. We used
6,142 for initial fitting and 2,163 for development. We refit on all 8,305
before scoring 2,082 reserved questions. Only question and candidate text
enter the ranker. Vocabulary selection includes terms from science passages
outside the reserved hash bucket. We did not evaluate on the official SciQ test.

| Fit | Correct | Accuracy |
|---|---:|---:|
| Lexical features | 616 | 29.59% |
| All five metrics with lexical features | 745 | 35.78% |
| Metrics with correlation memory | 837 | 40.20% |
| Same fit after permuting word identities | 842 | 40.44% |

The control preserves consistent word identities, so the correlation matrix
can learn repeated associations even with scrambled features. The real weights
won 282 questions the control missed and lost 287 the control got right.
There is no demonstrated advantage for Glimmer semantics here. Chat scores
matched the vectorized winners on 91 sampled questions.

## Reproduce locally

Use a fresh output directory on little-endian Linux. Install numpy, gguf and
pyarrow for offline fitting. The runtime uses the Python standard library.
The source checkpoint, derived tables and third-party datasets stay local.

```sh
export OPENBLAS_NUM_THREADS=1
python passage_store.py --science sciq-train.parquet
python bake_glimmer.py /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf ../glimmer-v1 ../science.sqlite
python fit_space.py sciq-train.parquet
python bank.py sciq-train.parquet
python freeze_space.py sciq-train.parquet
python check_space.py sciq-train.parquet
python episode_fit.py ../wordnet.zip
python kernel_check.py ../wordnet.zip
python3 -S -m unittest test_space test_reader
```

Set PENLOGIC_WEIGHTS to relocate the runtime directory. Keep files 0 through 4,
terms.json, kernel.json, bank.f32 and fit.json. Other generated files are
offline experiment intermediates. See the [run logs](results/glimmer/).
