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
- Confidence (refitted at freeze-4): every frame has `confidence`. There are two models. Statements
  use the label "every gold role right", fitted on the used blind role sets 1-3 with an isotonic map
  fitted on blind-4 dev. Questions (anything with a wh-filler, a question mark or an asked-for role)
  use PenLogic's label "the wording reads back to the canonical frame", fitted on
  penlogic/learn/dev/frame_pairs.jsonl split by canonical question. On the held-out fifth of those
  pairs the question model has AUC 0.83 and calibration error 0.04. Statement reliability on
  blind-4 test is in results/structure-freeze-4.txt. Signals: beam margin, tag ambiguity, unknown
  words, length, frame kind, VerbNet coverage, pronoun fillers, attach margins, whether the beam's
  runner-up tree gives the same frame (re-read only for sentences where the runner-up differs near
  the frame; NNSTRUCT_NOALT=1 skips it), and for questions the wh-word, question mark, whether the
  frame's verb is the root, wrappers and quotes. Use it to refuse: pick a threshold from the table.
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

## Passages: `passage_state(text)`

For a story of several sentences followed by a question (GSM8K style, or bAbI-style object
tracking), `passage_state` reads every sentence, links the people and things across sentences, and
replays what happens to them in order.

```python
from nnstruct import passage_state
st = passage_state("Maya had 12 marbles. She gave 5 to her brother Leo. Then she found 3 more. "
                   "How many marbles does Maya have now?")
st["entities"]   # [{"id": "e1", "name": "Maya", "kind": "person", "mentions": [[0, 1, "Maya"], ...]},
                 #  {"id": "e2", "name": "marble", "kind": "thing", ...}, {"id": "e3", "name": "Leo", ...}]
st["events"]     # in story order: {"sent": 1, "type": "gives", "agent": "e1", "recipient": "e3",
                 #  "thing": "e2", "amount": 5, "amount_kind": "number", "amount_value": 5, "pred": "give", ...}
st["states"]     # {"after_sent": 1, "owner": "e1", "thing": "e2", "quantity": 7}, ... (-1 = before the story)
st["question"]   # {"asks": "quantity", "owner": "e1", "thing": "e2", "after_sent": 2, "answer": 10,
                 #  "check": {"numbers_stated": 3, "numbers_unused": 0}, "frame": {...}}
```

- **Entities.** People and groups (names, pronouns and descriptions linked by coreference),
  places and containers, and one entity per kind of counted thing ("apple"; "red pen" and "blue
  pen" stay apart). Sentence and token numbers in `mentions` are 0-based sentences, 1-based tokens.
- **Event types.** `has` (a stated stock), `gives` (agent to recipient; "Kim got 3 from Jo" is Jo
  gives to Kim), `gains`, `loses`, `moves` (an object goes to a person or place and they become its
  only holder). Amounts can be numbers, a proportion of the current stock ("half of them", "20% of
  her money"), "the rest", per member ("2 to each of her 3 friends"), a share ("shared them equally
  among 4 friends" gives `each_value`), or relative to another stock ("5 more than Jo", "twice as
  many"). "Kept 12 and put the rest in a box", "already had 9", "each box held 8 crayons", "45 of
  them went on a trip" and "bought a game for $35" are handled.
- **States** are replayed with exact fractions. A stock that is never stated is an unknown; later
  statements ("now she has 13 left") become equations, so "at first" questions are solved
  backwards. `quantity` is None when it can't be worked out.
- **Question.** `asks` is quantity, amount (how many were given/eaten/bought in an event),
  location or owner. `after_sent` is the time asked about (-1 for "at first").
- **Refusals.** The answer is withheld (`answer` None, value kept in `unchecked_answer`) when a
  number stated in the story was not used by any event, or when a count comes out negative or not
  whole. On my 42 development passages this keeps 40 answers, all right; see the README for the
  blind numbers, which are much lower.
- **Several readings (since freeze-5).** `passage_state(text, beam=8, max_changes=3)` keeps more
  than one reading. A sentence can be read with the parser's runner-up tree, and a pronoun can
  point to its second or third candidate antecedent (a subject pronoun continuing the previous
  subject is cheap). Each combination of changes is replayed exactly and scored by the cost of its
  changes plus penalties for broken constraints: a stated number left unused (ages, years, clock
  times, dates, page and room numbers are not counted as stated numbers), a negative or
  fractional count, contradictory totals, an object given by someone who doesn't hold it, an event
  about a time or an occasion instead of an object, and a question left unanswered. The best
  reading is returned; `st["beam"]` summarises the others (how many, how many break no
  constraint, the margin to the best reading with a different answer, the weighted share of
  readings that agree with the answer, whether the runner-up agrees), and `st["reading"]` says
  which changes the chosen reading made. `beam=1` gives the single greedy reading.
- **Confidence and refusals.** `st["confidence"]` (also `question["confidence"]`) is the
  probability that the answer is right, from a logistic model over the beam summary and simple
  signs of a poor reading (unused numbers, sentences with no event, unknown amounts, pronoun-named
  entities, number of entities and numbers), fitted by `scripts/train_passage_conf.py`. The answer
  is given only when it is above 2/3, the break-even point when a right answer scores +1 and a
  wrong one -2; otherwise `answer` is None, the value is in `unchecked_answer` and
  `question["refused"]` says why.
  Two fitted models ship. The default (`models/passage_conf.json`) is fitted on blind-style
  passages only (blind sets 4 and 5 dev), where our readings are usually wrong; it almost never
  reaches 2/3, so in practice it refuses. `NNSTRUCT_PCONF=nnstruct/models/passage_conf_mixed.json`
  selects a model also fitted on plainer passages (my 51 and a visible 120-passage set written by
  another agent); it answers about a third of plain passages at 90% precision but loses on
  blind-style ones. Read `unchecked_answer` if you check answers yourself.
- **Licence.** With the default model set, pronouns and descriptions are linked by a model
  trained on GUM's coreference annotation (non-commercial). With `NNSTRUCT_MODELS=ewt` the same
  function runs on the rule-based pronoun resolver plus the passage rules (same noun, "the rest",
  "3 of them"), with no GUM-derived weights.

Tests: `python3 tests/test_passage.py` (7 passages in the maths agent's style) and
`python3 dev/run_mypassages.py -a -v` (42 passages with answers).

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
- Coreference (since freeze-4) is a mention-ranking model trained on GUM: on GUM dev with
  predicted trees it links 81% of anaphoric pronouns and about half of repeated names and definite
  descriptions to a right antecedent. It has no gender knowledge for names, so two women in one
  story are still a common error. The EWT-only set uses the older rules (he/she/it/they only).
- Comparatives, rates and percentages are not in frames; `roleform.py` reads comparatives from
  the tree itself.
- Licensing: two model sets ship. The default (`nnstruct/models/`) is trained on EWT+GUM; GUM is
  CC BY-NC-SA 4.0, so it is for non-commercial use. `NNSTRUCT_MODELS=ewt` selects
  `nnstruct/models/ewt/`, trained on EWT only (CC BY-SA 4.0; its tokeniser lists, lemma table,
  tagger and parser all come from EWT alone). WordNet, VerbNet and the penlogic neighbour table are
  shared by both. Set the variable before importing `nnstruct`.
