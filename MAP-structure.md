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

## Open questions / next moves

(kept current below)
