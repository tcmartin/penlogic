# How to use the structure layer

`nnstruct` reads English sentences and returns their structure: tokens, lemmas, part of
speech, a dependency tree, and frames that say who did what to whom, how many, when and
where. No neural network runs. Everything is C and Python over learned weight tables,
WordNet and VerbNet.

## Install and call

The library lives in `/home/trevor/Projects/Research/nonneural-structure`. Inference needs only
Python 3.9+ and its standard library (it also runs under `python3 -S`); the C core is prebuilt in
`nnstruct/_core.so` and rebuilds itself with gcc if `core.c` is newer. Training needs numpy.
Models are in `nnstruct/models/`.

```python
import sys; sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-structure")
from nnstruct import parse, frames, signature

parse("Kim was handed 3 apples by Jo.")
# [[Word(i=1, form='Kim', lemma='Kim', upos='PROPN', xpos='NNP', head=3, deprel='nsubj:pass', start=0, end=3), ...]]

frames("Kim was handed 3 apples by Jo.", main_only=True)
# {'event': 'transfer', 'pred': 'hand', 'vn': 'send-11.1-1', 'voice': 'passive', 'neg': False,
#  'roles': {'agent': {'head': 'Jo', ...}, 'recipient': {'head': 'Kim', ...},
#            'theme': {'head': 'apple', 'num': 3, ...}},
#  'numbers': {'apple': 3}, 'sent': 0, 'i': 3}

signature(frames("Kim received three apples from Jo.", main_only=True))
# ('transfer', (('agent','jo'), ('recipient','kim'), ('theme','apple')), (('apple', 3.0),), False)
```

- `parse(text, repair=False)`: sentences of `Word` objects (1-based `i`; `head` 0 is the root;
  `start`/`end` are character offsets into `text`). `repair=True` gives a verbless sentence its
  most likely verb; `frames` uses it, treebank-style parsing doesn't.
- `frames(text)`: one frame per predicate, across all sentences, with pronouns resolved.
  `frames(text, main_only=True)`: the main event of the last sentence only.
- Roles: `agent, theme, recipient, beneficiary, source, goal, instrument, location, time, amount`.
  Each filler has `head` (lemma for common nouns, the name for people, the number for amounts),
  `text`, `num` (attached count), `sent`, `i`. Conventions: the giver/seller/lender/teacher is the
  agent whatever the verb (`receive`, `buy from`, `borrow`, `learn from` are turned round); money
  that changes hands is an `amount`; placement targets are `goal`; perceivers are agents.
- `event` is a coarse class (`transfer`, `communicate`, `act_on`, `perceive`, `create`, `consume`,
  ...); `pred` is the verb lemma (with particle, e.g. `hand over`); `vn` is the VerbNet class used.
- Questions parse into the same frames, with the wh-phrase in the role it asks about and
  `"wh": True` on that filler: "Who did Daniel give the football to?" gives `recipient = who`,
  `agent = Daniel`; "How many apples did Jo give Kim?" gives `theme = apple (wh)`.
- `signature(frame)` is a hashable normal form: two wordings of the same event should give the
  same signature. Use it to match a question's frame against stored facts.

It imports directly into standard-library-only processes (penlogic's `python3 -S`, penlogic-math's
venv). Where you'd rather not load 420 MB of tables into your own process, use the pipe interface:

```sh
echo "Jo gave Kim 3 apples." | python3 -m nnstruct main     # JSON frame
python3 -m nnstruct parse < text.txt                         # CoNLL-U
python3 -m nnstruct serve   # one JSON request per line: {"op": "frames"|"parse"|"main", "text": "..."}
```

`serve` keeps the models loaded (loading takes a few seconds; parsing runs at about 3,400 words
a second of CPU with the beam parser and frames at a few milliseconds a sentence; memory is about
420 MB).
Any Python 3.9+ works: `python3 -m nnstruct serve` from the repo folder.

## What each consumer should do with it

**penlogic-math (gsm2).** Two ways, both measured on the 420 reworded problems (see README):
1. `downstream/canon.py` rewrites each sentence whose one quantity is fully captured by one
   frame into canonical wording ("Jo gave 3 apples to Kim."), leaving everything else as written.
   Feed the canonical text to `formal2.forced_value(prepare(text))` when the raw text refuses.
2. `downstream/roleform.py` is a separate formaliser that reads frames, not wording: stocks,
   transfers, gains, losses, comparisons ("4 more than", "twice as many as") and group totals,
   solved exactly, refusing unless every number is used and the answer is forced
   (12 of 14 right on GSM8K dev-train, 0 of 1 on the reworded set: precise but narrow).
   `forced_value(question) -> Fraction | None`.
   Neither edits gsm2; `downstream/run_math.py` shows how to call gsm2 from its venv.

**nonneural-qa (question analysis).** Parse the question; the wh-word's head and the frame give
the focus and the answer slot: in "Who gave Kim the apples?" the wh-word fills `agent` of a
`transfer` frame. Match the question frame against frames of candidate passages with
`signature` (ignore the role the wh-word fills). Voice and converse verbs no longer matter:
"Who received apples from Jo?" matches "Jo gave Kim apples".

**penlogic workspace / learn / adaptive-chat (astra).** Where a module refuses because the wording
is new, parse first and route on structure: predicate lemma + role set instead of surface
patterns. For bAbI-style stories, `frames` plus coreference gives who-has-what directly
(`transfer` frames with agent, recipient, theme). The pipe interface keeps penlogic's own
process free of numpy.

**nonneural-icl.** Frames give features that survive rewording: use `signature(frame)` or
(predicate, role) pairs as the input representation for fitting demonstrations, so that
"X received Y from Z" and "Z gave X Y" land on the same point.

**arc, arc3.** Grids, not language: no direct use, except parsing natural-language task
descriptions if any appear.

## Limits to know about

- Parser accuracy on held-out UD test: 86.9% (EWT) and 87.3% (GUM) of words attached correctly,
  84.1% / 84.8% with the right label. Simple declarative sentences do better, but one wrong
  attachment changes a role. On the blind role set, 72% of single wordings come out exactly right
  and 45% of groups give one identical frame for every wording.
  Check `frame["voice"]` and the role set before trusting a frame for a computation.
- Only verbs make frames. Nominal predicates ("Tim's payment was $300") give no frame; light verbs
  ("made a payment", "gave Kim a call") are mapped to their verb.
- Coreference is simple: he/she/it/they to the nearest compatible earlier mention, subject first.
  No gender knowledge for names.
- Comparatives, rates and percentages are not in frames; `roleform.py` reads comparatives from
  the tree itself.
- GUM is CC BY-NC-SA: the shipped tagger and parser were trained on EWT+GUM, so they carry the
  non-commercial condition. Retrain on EWT only (`scripts/train_*.py`) for commercial use.
