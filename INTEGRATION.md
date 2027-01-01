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
- Quantities (structure-freeze-2): a filler that carries a number also has `unit` (dollar, mile, hour,
  pencil...), `kind` (`money`, `measure`, `duration`, `count`), and where it applies `per` (the rate's
  denominator: "$18 an hour" -> amount 18, per hour; "each box holds 12 pencils" -> theme 12 pencils, per box),
  `proportion` and `owner` ("loses 20% of them" -> theme marble, proportion 0.2; "half of his money" ->
  amount money, proportion 0.5, owner Derek), and `each` on a noun determined by each/every.
  A number of time units is a `duration` role ("for 3 hours", "has 3 hours", "takes her 45 minutes",
  "in five days"); a time phrase that is also a duration keeps its `time` role too.
  `frame["quantities"]` lists every number in the predicate's own clause with its noun, unit, kind and the
  role it fills (None if none), so no number is lost; `frame["relations"]` holds the relations below
  that sit in the clause.
- `relations(text)` returns quantity relations, each a dict with `type` and, by type:
  `more` (subject, than, thing, value; the subject is always the larger side, so "Ben has 4 fewer than
  Ada" gives subject Ada), `times` (subject, than, thing, value: "twice as many" 2, "half as many" 0.5),
  `rate` (thing, value, unit, per: "$2 each", "$15 an hour", "60 miles per hour", "each box holds 12 pencils"),
  `percent` (kind part/discount/increase, subject, of, value), `fraction` (thing, owner, value: "half of
  his money", "a quarter of the apples"), `rest` (thing: "the rest of the cookies", "the remaining pages",
  "the cookies that were left"; a bare "the rest" takes the last counted noun).
- Questions parse into the same frames, with the wh-phrase in the role it asks about and
  `"wh": True` on that filler: "Who did Daniel give the football to?" gives `recipient = who`,
  `agent = Daniel`; "How many apples did Jo give Kim?" gives `theme = apple (wh)`. Wh-adverbs fill
  roles too (`where` -> location or goal, `when` -> time, `why` -> reason, `how` -> manner, `how long` ->
  duration), stranded prepositions work ("Who was the book written by?", "What did Sam cut the rope
  with?"), `whose` marks the filler with `asks: owner`, and embedded questions ("Tell me who...",
  "Do you know where...") return the embedded clause's frame.
- Answer types (round 3): every filler has `type` (PERSON, ORG, PLACE, DATE, NUMBER, MONEY,
  DURATION, MEASURE, THING, or NAME for a capitalised name WordNet doesn't know, which should count
  as compatible with PERSON, PLACE and ORG). A question frame has `frame["asks"] = {"role", "type",
  "lat", "unit"}`: the role the wh-phrase fills, the expected answer type, the lexical answer type
  word ("which river" -> lat river; "what year" -> type DATE; "how many moons" -> type NUMBER, unit
  moon; "What is the capital of France?" -> a `be` frame, asks attribute, lat capital). For QA's frame
  matcher (nnqa/qframes.py): instead of mapping your atype to roles through WH_BY_TYPE, take
  `asks["role"]` as the slot, and reject a candidate when the filler in that slot has a `type` that
  can't match `asks["type"]` (PERSON vs PLACE vs DATE vs NUMBER); that is where about half of the
  new wrong answers came from. Copular questions and statements now have `be` frames (theme, attribute).
- Frames without verbs (round 3, `nnstruct/predication.py`): copulas and predicate adjectives give
  `be(theme, attribute)` ("The box is heavy"; a prepositional predicate gives a location: "How many
  letters are in the word banana?" -> theme letter [wh, how many], location banana); existentials
  give `exist(theme, location)`; relational nouns give `relation` frames with pred = the noun
  ("What is the capital of France?" -> capital(theme France, attribute what [wh]), asks type PLACE,
  lat capital; "Who is the author of Hamlet?" -> asks PERSON); operation nouns and infix arithmetic
  give `operation` frames with operand1, operand2, ... and value ("What is 7 times 8?" ->
  product(7, 8, value what [wh]); "the sum of the numbers"; "the number of things Fred is carrying"
  -> count(operand thing, restriction = the relative clause's frame)). In a question the main frame
  is the most specific frame holding the wh-phrase (operation, then relation, then verb, then be).
  Yes/no questions get `asks = {"type": "YESNO"}`.
- Confidence (round 3): every frame has `confidence`, the estimated probability that every role the
  event has is found with the right filler (an extra role doesn't count against it), from a logistic model over the parser's beam margin, tag ambiguity, unknown words,
  sentence length, frame kind, VerbNet coverage, pronoun fillers and how close optional roles were
  to the attach threshold, and whether the beam's runner-up tree gives the same frame (set
  NNSTRUCT_NOALT=1 to skip that second pass, which doubles frame time). It is only moderately
  discriminative (cross-validated AUC 0.65 on blind dev; frames above 0.8 were right 83% of the time,
  all frames 67%). Trained on the used blind sets plus blind set 3's dev half, Platt-scaled there;
  held-out calibration is in results/structure-freeze-3.txt. Use it to refuse: keep frames above a
  threshold you pick from that table.
- Optional roles (round 3): place, goal, source, instrument, beneficiary and recipient phrases pass
  through a calibrated attach-or-drop decision (`nnstruct/calibrate.py`): a treebank-trained model
  decides whether the phrase belongs to the verb at all, and a model trained on the used blind sets
  names its role. Numbers with units and time phrases stay with the rules. Set NNSTRUCT_NOCALIB=1 to
  get the old rule-only roles.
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
   Since freeze-2 it also multiplies rates by quantities (`per`, `per_value`, unit conversion) and
   takes proportions of a stock: 20 of 24 right on dev-train, 1 of 2 on the reworded set. Chained
   after math-freeze-4 and the canonical rewrite it lifts the reworded set from 13 to 15 right.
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

- Parser accuracy on held-out UD test (freeze-2): 87.2% (EWT) and 87.3% (GUM) of words attached
  correctly, 84.5% / 84.6% with the right label; the EWT-only set gets 86.5% / 83.6% on EWT. Simple declarative sentences do better, but one wrong
  attachment changes a role. On the harder second blind set, 58% of single wordings come out exactly
  right and 27% of groups give one identical frame for every wording.
  Check `frame["voice"]` and the role set before trusting a frame for a computation.
- Only verbs make frames. Nominal predicates ("Tim's payment was $300") give no frame; light verbs
  ("made a payment", "gave Kim a call") are mapped to their verb.
- Coreference is simple: he/she/it/they to the nearest compatible earlier mention, subject first.
  No gender knowledge for names.
- Comparatives, rates and percentages are not in frames; `roleform.py` reads comparatives from
  the tree itself.
- Licensing: two model sets ship. The default (`nnstruct/models/`) is trained on EWT+GUM; GUM is
  CC BY-NC-SA 4.0, so it is for non-commercial use. `NNSTRUCT_MODELS=ewt` selects
  `nnstruct/models/ewt/`, trained on EWT only (CC BY-SA 4.0; its tokeniser lists, lemma table,
  tagger and parser all come from EWT alone). WordNet, VerbNet and the penlogic neighbour table are
  shared by both. Set the variable before importing `nnstruct`.
