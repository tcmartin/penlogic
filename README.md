# nnstruct: sentence structure without a neural network

This library reads English and returns who did what to whom, how many, when and where,
independently of the wording. It uses the classic pre-neural recipe: an averaged-perceptron
tagger and a transition-based dependency parser trained on Universal Dependencies treebanks,
then rules over VerbNet and WordNet for semantic roles. The hot loops are C; the rest is
Python. No neural network runs at any point, and inference needs only the standard library.

```python
from nnstruct import frames, signature
signature(frames("Jo gave Kim 3 apples.", main_only=True))
signature(frames("Kim received three apples from Jo.", main_only=True))
signature(frames("3 apples were handed to Kim by Jo.", main_only=True))
# all three: ('transfer', (('agent','jo'), ('recipient','kim'), ('theme','apple')), (('apple', 3.0),), False)
```

How to call it from other modules: [INTEGRATION.md](INTEGRATION.md). The design and what we
learned building it: [MAP-structure.md](MAP-structure.md).

## What's inside

| Piece | Method | Size on disk |
|---|---|---|
| Tokeniser and sentence splitter | rules, plus lists learned from train: contractions split the way UD splits them, hyphen prefixes kept whole, abbreviations | 24 KB |
| Tagger (UPOS and XPOS jointly) | averaged perceptron, 32 feature slots per word including the WordNet parts of speech a word can take and clusters from penlogic's weight-derived neighbour table; second pass also sees first-pass tags to the right | 5.5 MB |
| Lemmatiser | train-set table, WordNet morphy, learned suffix edits | 1.3 MB |
| Parser | arc-hybrid transitions with labelled moves; averaged perceptron over 104 Zhang–Nivre style feature templates; beam 8 trained with max-violation updates; training tags are 5-fold jackknifed tagger output | 34 MB |
| Roles | voice-normalised slots from the tree, VerbNet frame matching ranked by WordNet sense counts, PP reattachment where the verb licenses the preposition, pronoun resolution, then a canonical layer (converse verbs turned round, money as amount, placement targets as goal) | VerbNet 0.7 MB, WordNet 1.6 MB |

Weights are hashed feature tables stored as sparse float16. At run time the tables are dense
(about 420 MB of memory). Speed on this loaded machine: about 3,400 words a second of CPU time
with the beam parser (8,600 with the greedy one) and a few milliseconds a sentence for frames.

All training used EWT and GUM train; every choice was made on dev. GUM is CC BY-NC-SA, so the
shipped models carry its non-commercial condition; EWT alone is CC BY-SA.

## Results

RESULTS_TEST

### Development numbers (dev sets, used while building)

| | EWT dev | GUM dev |
|---|---|---|
| UPOS / XPOS (gold tokens) | 95.74 / 95.03 | 97.27 / 96.95 |
| Lemmas (predicted tags) | 96.91 | 98.58 |
| UAS / LAS, greedy parser, gold tokens | 85.97 / 83.20 | 86.04 / 83.56 |
| UAS / LAS, beam-8 parser, gold tokens | 86.86 / 84.01 | 87.48 / 84.95 |
| same with gold tags (upper bound for this parser) | 89.67 / 87.90 | 89.16 / 87.32 |
| Tokens / sentences F1 from raw text | 97.65 / 79.84 | 99.47 / 92.86 |

What each step bought on dev (UAS, mixed EWT+GUM dev): jackknifed training tags +0.3;
WordNet part-of-speech features in the tagger +0.2 UPOS on EWT, +0.5 on GUM; beam 8 with
max-violation training +0.9 on EWT and +1.4 on GUM over the greedy dynamic-oracle parser;
clusters from Glimmer's word tables instead of the neighbour basins: no gain; preposition
affinity templates: +0.1 (not kept).

Blind role set, dev half (150 groups, 593 wordings): 41% of groups give one identical frame
for every wording, 76% of single wordings get every gold role exactly right, 97% get the numbers
right, and 99% of distractors are told apart from their group.
