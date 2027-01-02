# Map: the language-structure layer

This is the whole design on one page. Keep it current as pieces change.

## Why

Every module in the no-neural system reads language with hand-written patterns and
fails on wording it hasn't seen (maths formaliser: 42 forced answers on original
wording, 8 on reworded). This layer recovers sentence structure independently of
word choice: who did what to whom, how many, when and where. It uses the classic
pre-neural recipe: averaged-perceptron taggers and a transition-based dependency
parser trained on treebanks, then rules over VerbNet/WordNet for roles.

## The pipeline

```
text
 │  tokenise.py      rules: UD-style tokens, clitic split (don't → do n't), sentence split
 ▼
tokens
 │  tagger (C core)  averaged perceptron, joint UPOS|XPOS classes, greedy left to right
 │  lemma.py         train-set table (form, XPOS) → lemma; learned suffix edits; WordNet
 ▼
tagged tokens
 │  parser (C core)  arc-hybrid, labelled moves, dynamic oracle with exploration,
 │                   averaged perceptron over ~80 Zhang–Nivre style templates
 ▼
dependency tree (UD relations)
 │  roles.py         predicate → arguments from the tree (voice-aware), VerbNet class
 │                   frames + WordNet for the role names; canonical event frames so that
 │                   give/receive/hand, buy/sell, active/passive map to one frame
 │  coref            simple pronoun → most recent compatible named/nominal antecedent
 │  numbers          nummod / number words attached to their noun
 ▼
frames: [{event, roles: {agent, theme, recipient, ...}, numbers, polarity, tense}]
```

## Pieces and files

| Piece | File | Learned from | Measured by |
|---|---|---|---|
| CoNLL-U io | `nnstruct/conllu.py` | – | – |
| Tokeniser, splitter | `nnstruct/tokenise.py` | rules + abbreviation list from train | token and sentence F1 on dev raw text |
| Feature hashing core | `nnstruct/core.c` → `_core.so` (ctypes) | – | speed |
| Tagger | `nnstruct/tagger.py` + core | EWT+GUM train | UPOS/XPOS accuracy on dev |
| Lemmatiser | `nnstruct/lemma.py` | train table, suffix edits, WordNet exceptions | lemma accuracy on dev |
| Parser | `nnstruct/parser.py` + core | EWT+GUM train | UAS/LAS on dev |
| Roles | `nnstruct/roles.py`, `nnstruct/lexicon/` | VerbNet 3 classes, WordNet, hand mapping of classes to canonical events | blind role-invariance set (dev half) |
| API | `nnstruct/__init__.py`: `parse(text)`, `frames(text)` | – | – |
| Maths consumer | `downstream/roleform.py` | rules over frames | 420 reworded GSM8K problems, counts only |

## Data rules

- UD test files only at a frozen tag, once per tag. Dev for all tuning.
- GUM is CC BY-NC-SA 4.0 (non-commercial); EWT is CC BY-SA 4.0. Models trained on GUM
  inherit the non-commercial condition. An EWT-only model can be trained with the same code.
- Blind role set lives outside this repo (`../nonneural-structure-blind/`); I never read
  its sentences. Score with `eval/roleset.py`, which prints counts only. Dev half for
  work, test half once at a freeze.
- Reworded GSM8K: counts only (`downstream/eval_reworded.py`). Develop the role
  formaliser on GSM8K dev-train problems only (their tune/dev-check originals are the
  source of the reworded set).

## State of each piece (dev numbers; test only at a freeze)

| Piece | Status | Dev result | What limits it |
|---|---|---|---|
| Tokeniser | rules + learned lists (MWT table only where the corpus usually splits; hyphen prefixes; abbreviations) | EWT tokens 97.7 F1, sentences 79.8; GUM 99.5 / 92.9 | EWT web text has many sentences with no final punctuation |
| Tagger | two passes (second sees first-pass tags to the right), 32 feature slots incl. WordNet POS set and weight-derived neighbour clusters | UPOS EWT 95.7, GUM 97.3 | unknown capitalised words at sentence start; verbs tagged as nouns in verbless-looking sentences |
| Lemmatiser | table, WordNet morphy, learned suffix edits | 96.9 / 98.6 with predicted tags | corpus conventions differ (people/person) |
| Parser | arc-hybrid, beam 8 with max-violation training (greedy dynamic-oracle version kept in code), trained on 5-fold jackknifed tags | UAS/LAS EWT 86.9/84.0, GUM 87.5/85.0 (greedy 86.0/83.2, 86.0/83.6) | ~3 points lost to tag errors (gold tags give 89.7/87.9); PP attachment; questions |
| Roles | deep slots, VerbNet frame matching ranked by WordNet sense counts, reattachment of PPs the verb licenses, canonical layer, wh-questions, copular event nouns | blind dev: 76% of wordings exactly right, 41% of groups fully invariant | parser errors on the one argument that matters; nominal and quantity wordings |
| Maths consumer | (1) canonical rewriter feeding formal2, (2) separate role formaliser | role formaliser 6/6 right on all 5,983 dev-train problems but forces very few; reworded: see README | real problems need units, rates and percentages |

## What we learned

- Glimmer k-means clusters as parser features: no gain over the neighbour-basin clusters.
- Jackknifed training tags: +0.3 UAS on predicted tags (gold-tag training overfits to perfect tags).
- WordNet part-of-speech sets as tagger features: +0.2 UPOS EWT, +0.5 GUM.
- Verbless repair (retag the likely verb when a sentence has none) helps frames but costs 0.3 LAS
  on EWT, where verbless fragments are common; so it's on for frames only.
- The blind set's distractors are almost always told apart (they differ in roles), so invariance,
  not discrimination, is the hard part. Event names: synonyms fall into different WordNet verb
  files; a coarse event class fixes most of it and is reported separately.
- Canonical rewriting of original GSM8K wording doesn't help formal2 (it was built on that wording);
  its possible value is on new wording.

## Round 2 (toward structure-freeze-2)

```
tagger (feature v2: neighbours' ambiguity classes)  ──top-3 candidate tags──┐
                                                                             ▼
joint beam parser: SHIFT comes in three variants, one per candidate tag; candidate features
(tag x stack/buffer context) score on the shift class; preposition-affinity templates (fset 1)
                                                                             ▼
roles.py ── quantity.py: rates (per), durations, proportions, units, each; relations
            (more / times / rate / percent / fraction / rest); wh-adverbs, stranded prepositions,
            embedded questions, support verbs and event nouns, clefts, scene inheritance
```

- Two model sets: `nnstruct/models/` (EWT+GUM, non-commercial) and `nnstruct/models/ewt/` (EWT only,
  CC BY-SA), chosen with NNSTRUCT_MODELS; `scripts/chain.sh` trains a whole set.
- A fresh blind set (`../nonneural-structure-blind2/`, 300 groups, 100 dev / 200 test, plus 150
  quantity-relation items) replaces the used one. It is much harder: on its dev half the freeze-1
  frames got 41% of wordings exactly right against 76% on the first set's dev half.
- Joint tags come out slightly below the tagger's own (EWT UPOS 95.3 vs 95.5), so output POS stays
  the tagger's; the joint model's gain is in the trees.

## structure-freeze-5 (held-out, once): several readings per passage

Blind set 5 test (160 passages): 79.2% of anaphoric mentions linked right, 36.1% of known-quantity
states exact, 103 candidate answers with 29 right; after the confidence check 1 answered (wrong),
159 refused, score -2. Greedy: 30 right of 92 candidates, all refused. The beam doesn't help yet.

Round 5 pieces: `passage.py` split into `_reading` (one reading, with constraint penalties and
reading statistics) and `passage_state` (beam over runner-up trees and pronoun choices, ranked by
change cost plus penalties; `passage_features`/`passage_confidence`); `corefmodel.OVERRIDE` and
`pronoun_choices`; tree repairs in `pipeline.py` (distributive double objects, reduced relatives,
hyphenated number words); `dev/visible_passages.jsonl` + `dev/run_visible.py`.

What fails now: events missed entirely or attached to the wrong thing (65% of gold events found;
"other thing" is the commonest mismatch: partitive containers, the purchased item versus the
money, pronouns naming the wrong object); "the rest"/"each of them" links (29%); sentence-level
time (two events in one sentence when the question asks between them); a per-passage confidence
that can tell right answers from wrong ones on real, harder text.

## structure-freeze-4 (held-out, once): passages

Blind set 4 test (160 passages): 81.0% of anaphoric mentions linked right (pronouns 84.6%), 31.6% of
known-quantity states reproduced exactly, 70.6% of events found, question target read right
about 90%, but only 13 right of 56 answered. GUM test coreference: pronouns 78.1%, names 64.5%.
Confidence refit: statements AUC 0.78 / ECE 0.077 on blind-4 test; questions AUC 0.83 / ECE 0.036
on held-out PenLogic frame pairs. Reworded GSM8K chain: 20 right of 47 answered (was 15 of 28).

Round 4 pieces: `corefmodel.py` (mention ranking on GUM Entity annotation, binding and possessor
constraints, passage links for "the rest", partitives, repeated nouns; rules on the EWT-only set),
`passage.py` (`passage_state`: entity table, events from frames, exact replay with unknowns as
variables and later statements as equations, question pointer, refusal check), two-model
`confidence.py` with isotonic maps, selective runner-up check in `roles.alt_signatures`.

What fails now: early state errors carry forward (most wrong later states had an earlier one
wrong); events credited to the wrong holder when two people share a gender; recipients missed in
"gave 3 of her neighbours 5 each"-type parses; "the rest"/"each of them" links only about half
right; location questions in object stories 7 of 22 answered right. The refusal check alone
doesn't stop wrong answers; a per-passage confidence (frame confidence didn't separate right from
wrong answers on dev) is the next thing to build.

## structure-freeze-3 (held-out, once)

Blind set 3 test: 53.0% of wordings exactly right (dev 59.5%), 63.3% with every gold role right,
24% of groups invariant, relations 80.7%. Confidence AUC 0.74 (overconfident by ~7 points).
Parser unchanged (second-order features and beam 16: no gain).

Round 3 pieces: `calibrate.py` (attach model from UD dev attachments + role model from used blind
sets, threshold tuned on blind-3 dev), `predication.py` (copula, existential, relational nouns,
operations), `answer.py` (filler types, asks), `confidence.py` (logistic over beam margin,
runner-up-tree stability, tag ambiguity, unknown words, frame kind; Platt-scaled on blind-3 dev).

What fails now: extra location/source/goal roles for scene-setting phrases; goal recall 71%;
recipients from to-phrases with unknown names; percent "of" (77%); invariance across wordings is
flat at ~24% because any one wording's error breaks the group.

## structure-freeze-2 (held-out, once)

UD test, gold tokens, default models: EWT UAS/LAS 87.21/84.49 (+0.4), GUM 87.27/84.58 (flat).
EWT-only models: EWT 86.48/83.64. Blind set 2 test: 27.0% of groups fully invariant, 57.8% of
wordings exactly right, 95.8% numbers right; relations 66.9% of wordings exactly right.
Reworded GSM8K: freeze-4 then canonical text then role formaliser 28 answered / 15 right (was 24 / 13).

What fails now: extra roles the gold leaves out (136 on test, mostly location/goal), goal vs
location for the same phrase, nominal wordings (13% of groups invariant), time groups (14.5%),
percent relations (20 of 42 wordings), rates whose 'thing' is the earner or item (81%).

## structure-freeze-1 (held-out, once)

UD test, gold tokens: EWT UPOS 95.82, UAS 86.85, LAS 84.08; GUM 97.00 / 87.28 / 84.78. Raw text:
EWT LAS 79.53, GUM 83.48. Blind role set test half: 45.3% of groups fully invariant, 72.3% of
wordings exactly right, 97.3% numbers right, 98.7% distractors told apart. Reworded GSM8K:
math-freeze-4 with canonical text as fallback 26 answered / 14 right (was 24 / 13).

## What fails (from the counts)

- Parser: about 13% of words get the wrong head; questions, fronted phrases and short sentences
  with unknown names are where roles suffer most. Gold tags would add ~3 points.
- Relative clauses and nominalisations are the weakest variation types (10% and 20% of test
  groups invariant); location (75% recall) and beneficiary are the weakest roles.
- Synonyms sometimes land in different coarse event classes (communicate vs transfer).
- The maths formalisers, not sentence reading, limit the downstream gain.

## Open questions / next moves

- Beam search paid: +0.9 UAS on EWT dev, +1.4 on GUM, and +1.3 points of group invariance on the
  blind dev half. It is 2.5 times slower than greedy.
- Preposition-affinity templates (verb x preposition): +0.1 UAS greedy; not worth a beam retrain.
- Inference runs without numpy (weights loaded by a C half-float scatter).
- Nominal predicates ("his payment was $300"), comparatives and rates as frame relations.
- Numpy-free inference path for standard-library consumers (the pipe interface covers it for now).
