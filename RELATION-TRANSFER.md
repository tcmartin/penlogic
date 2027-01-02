# Can a learner trained on nouns generalize to actions?

A label you invented can now determine which rule applies. These turns ran
through the workspace HTTP server.

```text
Learn labels: piano -> L; trumpet -> L; red -> Q; blue -> Q
Rules: L -> west; Q -> east; east -> gate 3; west -> gate 9
Route green using my labels.
My guess is gate 3. I inferred the first step. green → q → east → gate 3
```

The rules after the first step come from the prompt. Without “using my
labels”, the model compares the query word to the available starting categories.
It can also rank alternatives directly.

```text
Which action best describes sprint: run, sleep or eat?
My best guess is run.
Rules: Every bird is a flyer. Every fish is a swimmer. Every flyer gets a yellow pass. Question: What does an eagle get?
My guess is a yellow pass. I inferred the first step. eagle → bird → flyer → a yellow pass
```

Rules are case-insensitive, with one destination per key and up to 48 links.
An explicit link wins over an inferred link. Conflicts and cycles stop the
walk. Use a single message or ask immediately after the rules. Examples remain
in the chat history. The learner may pick a poor match when no choice fits.
An uncovered word can also prevent inference. The chat wrapper handles these
explicit requests before the workspace parser. The separate workspace arbiter
does not calibrate the guesses.

## Category ranking

We used WordNet first senses, splitting nouns by a hash of each word. We
dropped pairs that crossed partitions or had ambiguous relations. We fit
on 1,269 pairs, developed on 159, then refit on their union. Each question
asks which of five options is a direct parent. The harder version draws four
alternatives near the true parent in the original output table. It can contain
other plausible answers. Chance is 20%.

The new verb test uses first-sense verb relations after removing every word
in the noun fit. The classifier receives no verb training pairs. Words recur
across test questions. Glimmer may have encountered the words or relations
during pretraining. The noun set informed the representation choice and
serves as a development comparison here.

| Noun-trained scorer | Nouns / 427 | Hard nouns / 427 | Verbs / 1,570 | Hard verbs / 1,570 |
|---|---:|---:|---:|---:|
| Previous five views | 256 | 211 | 782 | 580 |
| Two full-coordinate views | 320 | 262 | 976 | 779 |
| Combined seven views, used in chat | 318 | 263 | 989 | 765 |
| Refit after shuffling word identities | 81 | 89 | 312 | 312 |

The classifier centers each candidate set's features and fits ridge regression.
The seven inputs are cosine similarities from two signed projections, three
attention key projections, and two full-width tables. Each full-width table
holds 15,731 by 6,656 signed bytes, centered over the vocabulary and normalized
by row before quantization. Both together require about 200 MiB on disk.
Chat memory maps the files read-only. The broader-term comparison uses a
separate direction learned from the five original views (337/427 on nouns).
No network runs at answer time.

A 96-question check permuted the labels and destinations in two-step rule
chains. The runtime agreed with the offline choice in all 96 cases, including
the errors. It reached the correct destination on 57. These are sampled
questions from the table, not an independent benchmark.

## Testing deeper weights

We also read matching gate, up and down coordinates from blocks 12, 34 and 49
of the Glimmer GGUF. The resulting projections improved noun ranking to
283/427, but removing matched input/output products gave 284. In a separate
check centered over the 2,338 involved words, the aligned projections gave
282. Three signed permutations of their axes gave 280, 283 and 276. The
experiment does not establish a special benefit from the feed-forward
weights. Retaining more information from the original vocabulary rows helped
more. See the [control log](results/relations/relation-control.log).

## Learning from examples

The existing five-way, two-example protocol in [GLIMMER.md](GLIMMER.md)
used 250 training episodes. The combined classifier improved from 4,001 to
4,535 correct out of 6,000 on the reused noun test. It gained 714 decisions
and lost 180. The two wide tables alone scored 4,580. On a separate transfer
test with 59 groups of verbs, 526 distinct words and 200 episodes, the old
classifier got 1,435/3,000, the combined classifier 1,709 and the two wide
tables alone 1,739. Each episode provides example labels for its own groups.
The combined fit is the version checked against the continual learner.
Set PENLOGIC_COMPACT_LABELS=1 before starting chat to restore the prior fit.

The optional stream check imports SuffRidge from the separate continual
project. Updating the seven weights one episode at a time reproduced the
batch solution within 2.4e-14. This is a numerical consistency check.
It does not guarantee retention of predictions on unseen words. No user
messages are written to shared weights.

## Reproduction

Start with the five original tables and WordNet archive from GLIMMER.md.
Run each compiler once in a fresh data directory. The deeper projection fit
also writes relations/model-old.json, used for broader-term comparisons.

```sh
export OPENBLAS_NUM_THREADS=1
python bake_relations.py "$GGUF" ../glimmer-v1
python relation_fit.py ../wordnet.zip --final
python projection_control.py "$GGUF" ../wordnet.zip
python bake_wide.py "$GGUF" ../glimmer-v1
python fit_wide.py ../wordnet.zip
python wide_labels.py ../wordnet.zip
python stream_labels.py ../wordnet.zip
# Optionally check sequential fitting with the sibling project
python stream_labels.py ../wordnet.zip ../../nonneural-continual
python check_wide.py ../wordnet.zip
python3 -S -m unittest test_category_transfer test_space test_reader
```

The [logs](results/relations/) record scores including unfavorable controls.
Source data and compiled tables stay on the operator's machine.
