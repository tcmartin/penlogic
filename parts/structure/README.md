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

### Round 5: several readings per passage, held-out test at `structure-freeze-5` (scored once)

Full output: [results/structure-freeze-5.txt](results/structure-freeze-5.txt). Blind set 5 was written
for this round by a separate agent: 240 passages (80 dev / 160 test; 160 quantity, 80 object
stories), with same-gender pronouns in 97, distributive amounts in 70, number words in 91,
background numbers in 25, and questions about the end, an intermediate time, the start, an event,
who and where. A second agent wrote 120 *visible* passages (dev/visible_passages.jsonl), which I
read to find reading errors; the blind sets I only ever scored.

**What changed:** `passage_state(text, beam=8)` keeps several readings (runner-up tree per
sentence, second or third antecedent per pronoun, a subject pronoun continuing the previous subject
made cheap), replays each exactly and ranks them by change cost plus constraint penalties (unused
stated numbers with ages/years/times/dates/page numbers excluded, negative or fractional counts,
contradictory totals, objects given by someone who doesn't hold them, events about occasions
instead of objects, an unanswerable question). A per-passage confidence is calibrated for the
+1 / -2 / 0 utility. Reading fixes found on the visible set: "gave 3 of her neighbours 5 cookies
each" (a tree repair plus keeping receivers found through partitives), "Each of the 20 children
ate 2", "the 3 teachers ate one each", "forty-two", "all but 5", "none", "$6 on a ticket and
$2.50 on a lemonade", purchases that also gain the item, taking from a jar, splitting with a
cousin, "2 packs with 10 stickers in each", "A box contained 64 crayons" (a reduced-relative
repair), comparisons scoped to their own clause, question times ("before her uncle gave her the
$5", "after lunch"), totals ("altogether") and differences ("how many more ... than"). Object
stories: single items, starting places ("the remote was on the armchair"), people walking to
rooms, carrying, putting things down where the person is, and who-questions that look through
containers (the letter is in the bag Dora has).

| blind set 5, test half | beam 8 | greedy (beam 1) | EWT-only, beam 8 |
|---|---|---|---|
| anaphoric mentions linked right | **79.2%** (pronouns 79.1%, rest/each/subset 29.0%) | 79.2% | 73.5% |
| states with a known quantity reproduced exactly | **36.1%** (431/1194) | 35.8% | 32.9% |
| events found for the right thing | 65.3% | 65.5% | 64.2% |
| question target: kind / owner / thing / time | 97.5% / 93.8% / 90.6% / 70.6% | same | similar |
| candidate answers (before the confidence check) | 103, **29 right** | 92, 30 right | 92, 28 right |
| answered / right / wrong / refused | **1 / 0 / 1 / 159** | 0 / 0 / 0 / 160 | 0 / 0 / 0 / 160 |
| score, +1 right, -2 wrong, 0 refused | **-2** | 0 | 0 |

With the other confidence model (also fitted on plainer passages) the same test gives 4 right,
5 wrong, 151 refused, score -6.

**What this shows.** The beam barely changes anything: on these passages the errors are mostly
missed or misread events, not close calls between two readings, so the runner-up readings rarely
produce a different consistent answer. Reading quality rose (blind states 31.6% exact on set 4 at
freeze-4, 36.1% on set 5 now), but a candidate answer is still right only 28% of the time, and
nothing in the beam summary or the reading separates the right ones well enough to pass the
2/3 break-even point. So the calibrated default refuses almost everything: honest, but useless on
blind-style text. On plainer passages the picture is different: on the visible set the beam's
candidate answers are right 57 of 88 times (greedy 55 of 85), and on my own 51 passages 49 of 50;
the mixed confidence model answers a third of those at about 90% precision.

**Calibration** (5-fold cross-validated, scripts/train_passage_conf.py). Fitted on blind sets 4
(dev and the used test half) and 5 (dev), 179 candidate answers, 36 right: calibration error
0.071, confidence never above 0.7, so at the 2/3 threshold it answers nothing (score 0, against
-250 if it answered everything). Adding the visible set and my passages (317 candidates, 142
right): calibration error 0.047; answering above 2/3 scores +29 on mine, +13 on the visible set,
-4, -13 and -5 on the three blind halves.

### Round 4: passages, held-out test at `structure-freeze-4` (each scored once)

Full output: [results/structure-freeze-4.txt](results/structure-freeze-4.txt). Blind set 4 was written
for this round by a separate agent: 240 passages of 3–5 sentences plus a question (80 dev / 160
test; two thirds with changing quantities, one third object tracking), each annotated with every
mention, the entity it refers to, the state of every (owner, thing) pair after each sentence, the
events, and the question's target. Plus 150 new role groups (50 / 100).

**What changed:** `passage_state(text)` (entities, events in order, states, the question's owner,
thing and time, and a checked answer); a mention-ranking coreference model trained on GUM's
entity annotation (non-commercial; the EWT-only set keeps the pronoun rules); passage rules for
"the rest", "3 of them", repeated nouns and kinds told apart by adjectives; a cheaper runner-up-tree
check; confidence refitted as two models (statements and questions) with isotonic maps.

| | dev half (built on) | test half (once) |
|---|---|---|
| anaphoric mentions linked to an earlier mention of the same entity | 77.2% | **81.0%** (1353/1671) |
| of which pronouns / definite NPs / names | 79% / 81% / 94% | 84.6% / 85.4% / 93.3% |
| of which "the rest", "each of them", subsets | 42% | 53.1% |
| states with a known quantity reproduced exactly | 28.2% | **31.6%** (304/961) |
| events found in the right sentence for the right thing | 68.6% | 70.6% |
| question target read right (kind / owner / thing) | 93% / 95% / 80% | 92.5% / 91.3% / 72.5% |
| questions answered | 18 of 80 | **56 of 160** |
| answered and right | 6 | **13** (23% of answered) |

With the EWT-only model set (rule coreference) on the test half: 68.8% of anaphoric mentions
linked (repeated names weren't linked on that path; fixed after the freeze), 27.5% of states exact,
61 answered, 15 right.

This is weak. The question is usually read right, but states go wrong early and the error
carries forward: of the wrong later states, 91 had an earlier state already wrong and 49 had no
event for that owner and thing in the sentence where the gold state changes (a missed
recipient, a pronoun resolved to the other person of the same gender, or an event credited to
the wrong holder). The refusal check (every stated number used, whole non-negative counts) cut
wrong answers but not enough: 43 of the 56 test answers are wrong. On my own 42 development
passages it answers 40, all right, so the blind set is much harder than the passages I wrote.

**Coreference on GUM test** (predicted trees, 12-sentence windows): 78.1% of anaphoric pronouns,
64.5% of repeated names and 52.7% of definite descriptions linked to a right antecedent; 92% of
first mentions of names and descriptions correctly left new. The old rules get 21.8% of GUM
pronouns, mostly because they don't handle I/you/we.

**Confidence.** Statements (blind-4 roles test, label "every gold role right"): AUC 0.784, mean
confidence 0.76 against 0.68 right, expected calibration error 0.077. By bin: 0.9–1.0 was right
87%, 0.8–0.9 83%, 0.7–0.8 71%, 0.6–0.7 60%, 0.5–0.6 25%, below 0.5 3%. Still somewhat
overconfident in the middle. Questions (PenLogic's frame pairs, the fifth held out by canonical
question, label "reads back to the canonical frame"): AUC 0.828, calibration error 0.036; by bin
0.0–0.1 right 5%, 0.2–0.3 30%, 0.4–0.5 44%, 0.6–0.7 77%, 0.8–0.9 80%.

**Roles on blind-4 test:** 47.2% of wordings exactly right, 68.0% with every gold role right,
57% of groups invariant, distractors told apart 95%. Numbers right only 65.9%: this set counts
money handed over as the theme's number and doesn't count "a", which differs from our `numbers`.

**Speed:** the runner-up-tree check now re-reads only sentences whose runner-up tree differs near
a frame. On 300 EWT dev sentences: 9.7 ms CPU per sentence before, 8.6 after, 7.5 with no check
(the check's cost halved); 744 of 764 frames got the same stability value and confidence as the
full re-read.

**Downstream, the 420 reworded GSM8K problems (counts only):** `passage_state` answers 23 and gets
6 right. Chained after math-freeze-4 and the role formaliser it adds 21 answers, 6 of them right:
the chain goes from 15 right of 28 answered to 20 right of 47. So it adds right answers but at low
precision; use its answer as a candidate for a checker, not as final.

UD test is unchanged from freeze-3 (the parser wasn't retrained): EWT 87.21 / 84.49, GUM
87.27 / 84.58, EWT-only 86.48 / 83.64.

### Round 3: held-out test at `structure-freeze-3` (each scored once)

Full output: [results/structure-freeze-3.txt](results/structure-freeze-3.txt). Blind set 3 was written
for this round by a separate agent (300 role groups, 100 dev / 200 test, with noun-modifying
phrases that are *not* roles in about half the groups; 150 quantity-relation items).

**What changed:** a calibrated attach-or-drop decision for optional roles (a treebank-trained model
on UD dev decides whether a phrase belongs to the verb; a model trained on the used blind sets 1
and 2 names the role); frames from copulas, existentials, predicate adjectives, relational nouns and
arithmetic; answer types on every filler and an `asks` record on questions; a per-frame confidence;
more relation patterns (hourly/daily, km/h, "per cent", "marked down", hyphenated fractions,
"compared with"). The parser is unchanged: second-order features (+0.0 UAS on dev at epoch 4) and a
wider beam (beam 16: 87.37 vs 87.39 UAS on EWT dev, twice the time) didn't help, so UD test scores
are the same as at freeze-2 (EWT 87.21 / 84.49, GUM 87.27 / 84.58; EWT-only 86.48 / 83.64).

| Blind set 3 | dev half (built on) | test half (once) |
|---|---|---|
| single wordings exactly right | 59.5% (freeze-2 code: 50.9%) | **53.0%** |
| every gold role right (extras aside) | 67.4% (64.5%) | **63.3%** |
| extra roles per wording | 0.20 (0.30) | 0.26 |
| groups with one identical frame | 24% (26%) | **24.0%** |
| numbers right | 97.7% | 96.1% |
| distractors told apart | 98.3% | 98.7% |
| quantity relations, wordings exactly right | 72.3% (63.9%) | **80.7%** (246/305) |

Relations on test by type: fraction 39/40, rest 36/38, more 45/54, rate 49/61, times 36/48,
percent 41/64 (kind 97%, "of" 77%).

**Confidence** (label: every gold role right; an extra role doesn't count): AUC 0.737 on the test
half. It is somewhat overconfident there (mean 0.68 against 0.61 right): frames at 0.70–0.85 were
right 74% of the time, at 0.50–0.70 55%, below 0.5 20%.

The role gains on dev held only partly on test: extra roles are still the commonest error
(205 on 785 test wordings; 73 of them a location the gold frame leaves out), and the attach model,
trained on treebank attachments, doesn't know the set's convention that scene-setting phrases
often aren't roles.

### Round 2: held-out test at `structure-freeze-2` (each scored once)

Full output: [results/structure-freeze-2.txt](results/structure-freeze-2.txt).

**Parser.** Joint tagging and parsing (the beam parser chooses among the tagger's top-3 tags when
it shifts a word) plus preposition-affinity features. Output part-of-speech tags stay the tagger's,
because on dev the joint tags came out slightly worse (EWT UPOS 95.7 vs 95.8).

| UD test, gold tokens | UPOS | Lemmas | UAS | LAS | freeze-1 UAS / LAS |
|---|---|---|---|---|---|
| EWT, default models (EWT+GUM) | 95.84 | 96.91 | **87.21** | **84.49** | 86.85 / 84.08 |
| GUM, default models | 97.03 | 98.41 | **87.27** | **84.58** | 87.28 / 84.78 |
| EWT, EWT-only models (CC BY-SA) | 95.88 | 97.05 | 86.48 | 83.64 | – |
| GUM, EWT-only models (out of domain) | 95.85 | 97.23 | 84.27 | 81.03 | – |

| UD test, raw text | Tokens | Sentences | UPOS | UAS | LAS |
|---|---|---|---|---|---|
| EWT, default | 98.05 | 78.43 | 93.74 | 82.47 | 79.88 |
| GUM, default | 99.33 | 93.65 | 96.42 | 85.97 | 83.35 |
| EWT, EWT-only | 98.03 | 78.35 | 93.79 | 81.70 | 78.95 |

The joint model recovered less than hoped: +0.4 UAS/LAS on EWT test, nothing on GUM test (dev had
shown +0.5 and +0.4). What it did change is how much the parser leans on tags: the gap between
predicted and gold tags on EWT dev fell from 2.8 to 2.0 UAS. The EWT-only set, which is the one
that may be used commercially, is 0.7–0.9 points behind the default on EWT and 3 points behind on
GUM text.

**Roles, fresh blind set (set 2).** Written by a new agent for this round and never seen by me:
300 groups (100 dev, 200 test), much harder than set 1: more relative clauses, clefts, nominal
wordings, and a location or time in most groups. On its dev half, the freeze-1 role code (run with
the round-2 tagger, early in this round) got 40.7% of wordings exactly right; the frozen round-2 code
gets 57.1% there.

| set 2, test half (200 groups, 809 wordings) | freeze-2 |
|---|---|
| groups where every wording gives the identical frame | 54/200 (27.0%) |
| ... and every wording matches the gold frame | 46/200 (23.0%) |
| ignoring the coarse event name | 60/200 (30.0%) |
| single wordings with every gold role right and no extra role | 57.8% |
| single wordings with every gold role right | 61.6% |
| numbers attached to the right noun | 95.8% |
| distractors told apart | 212/227 (93.4%) |

Per role on test (recall / precision): agent 91.2/94.5, theme 82.4/90.2, recipient 81.3/89.7,
time 84.6/98.1, location 78.8/83.9, amount 78.3/86.2, goal 74.5/69.7, instrument 62.5/71.4.
Groups fully invariant by kind: passive 28.8%, synonyms 31.6%, clefts 25.8%, relative clauses 23.3%
(was 10% on set 1), dative 27.0%, quantity 21.6%, converse 20.8%, time 14.5%, nominalisations 13.0%.
Extra roles the gold doesn't have are the commonest error: 136 on test, mostly a location or goal
we add from a phrase the gold leaves out, or a goal where the gold says location.

**Quantity relations, set 2 (150 items, 100 test, 341 wordings).**

| relation | test items | wordings right | items right in every wording | field accuracy (of those found) |
|---|---|---|---|---|
| more ("4 more than", "4 fewer than") | 21 | 56/80 | 5 | subject 96%, than 96%, thing 97%, value 93% |
| times ("twice as many as") | 19 | 40/63 | 2 | subject 91%, than 100%, thing 96%, value 100% |
| rate ("$2 each", "$15 an hour") | 22 | 49/78 | 7 | thing 81%, unit 97%, per 98%, value 97% |
| percent | 13 | 20/42 | 1 | kind 86%, subject 71%, of 69%, value 95% |
| fraction ("half of his money") | 13 | 32/41 | 5 | thing 94%, owner 100%, value 97% |
| rest ("the rest of the cookies") | 12 | 31/37 | 7 | thing 97% |
| all | 100 | **228/341 (66.9%)** | 27 | 55 wordings gave no relation of the right type |

**Downstream, reworded GSM8K (420 problems, counts only, frozen code):**

| reader | answered | right |
|---|---|---|
| math-freeze-4 alone (raw text) | 24 | 13 |
| math-freeze-4, then canonical text from frames when it refuses | 26 | 14 |
| math-freeze-4, then the role formaliser when it refuses | 26 | 14 |
| math-freeze-4, then canonical text, then the role formaliser | **28** | **15** |
| role formaliser alone | 2 | 1 |

The role formaliser now also multiplies rates by quantities ("$18 an hour" x "5 hours", "6 turns
every 30 seconds" x "two hours", with minute/hour/second and cent/dollar conversion) and takes a
proportion of a stock ("lost 20% of them"). On all 5,983 GSM8K dev-train problems it answers 24 and
gets 20 right (83%); the four wrong ones are a fraction of an amount someone earned, a "20 percent
fewer" comparison, a counterfactual ("if Beth had $35 more"), and a nested comparison. On the
reworded set it still refuses almost everything, mostly because of units it doesn't model
(135 problems) and percentages or fractions outside the patterns it knows (81).

### Round 1 (structure-freeze-1)

### Held-out test (tag `structure-freeze-1`, each scored once)

UD English EWT v2.18 and GUM (same release), test files, punctuation included, LAS on the
universal part of the label as in CoNLL 2018. Full output: [results/structure-freeze-1.txt](results/structure-freeze-1.txt).

| EWT test | UPOS | Lemmas | UAS | LAS |
|---|---|---|---|---|
| **this, gold tokenisation** | **95.82** | **96.82** | **86.85** | **84.08** |
| **this, raw text** | **93.63** | **94.61** | **82.13** | **79.53** |
| UDPipe 1 (UD 2.5 model), gold tokenisation [1] | 94.4 | 96.4 | 84.4 | 81.1 |
| UDPipe 1 (UD 2.5 model), raw text [1] | 93.3 | 95.5 | 80.2 | 77.0 |
| CoNLL 2018 baseline UDPipe 1.2, raw text (UD 2.2) [2] | | | | 77.56 |
| CoNLL 2018 best system (HIT-SCIR, neural), raw text [2] | | | | 84.57 |
| UDPipe 2 (UD 2.17 model, neural with contextual embeddings), gold tokenisation [3] | 97.61 | 97.96 | 94.09 | 92.36 |
| UDPipe 2 (UD 2.17), raw text [3] | 96.75 | 97.13 | 91.59 | 89.91 |

| GUM test | UPOS | Lemmas | UAS | LAS |
|---|---|---|---|---|
| **this, gold tokenisation** | **97.00** | **98.40** | **87.28** | **84.78** |
| **this, raw text** | **96.38** | **97.78** | **85.92** | **83.48** |
| UDPipe 1 (UD 2.5 model, a much smaller GUM), gold tokenisation [1] | 94.1 | 95.2 | 82.0 | 77.9 |
| UDPipe 2 (UD 2.17), gold tokenisation [3] | 98.36 | 99.07 | 93.82 | 92.14 |
| UDPipe 2 (UD 2.17), raw text [3] | 98.12 | 98.83 | 93.20 | 91.54 |

Raw-text tokens / sentences F1: EWT 97.92 / 78.43, GUM 99.33 / 93.65.

Plain reading: the parser is at or a little above the classic-baseline level (UDPipe 1, whose
parser is a small feed-forward network over a transition system [4]) and well below current
neural parsers (about 8 LAS points behind UDPipe 2 on both treebanks). For older context on
the Penn Treebank (a different treebank and label set): Zhang and Nivre's perceptron parser with
beam 64 and rich non-local features reached 92.9 attachment [5]. Caveats: the UDPipe 1
numbers are for UD 2.5 data, which is older; GUM in particular has grown a lot since then.
Our test numbers come from a model trained on EWT+GUM together, which helps both.

Role invariance, blind set test half (written by a separate agent; I never saw the sentences;
150 groups, 603 wordings, 159 distractors; scorer prints counts only):

| | test half | dev half |
|---|---|---|
| groups where every wording gives the identical frame | **68/150 (45.3%)** | 41.3% |
| ... and every wording exactly matches the gold frame | 63/150 (42.0%) | |
| same, ignoring the coarse event name | 74/150 (49.3%) | 46.0% |
| same, with fine event names | 57/150 (38.0%) | 36.7% |
| pairs of wordings that agree | 64.0% | 60.8% |
| single wordings with every gold role right and no extra role | 72.3% | 76.1% |
| single wordings with every gold role right | 75.5% | 77.7% |
| numbers attached to the right noun | 97.3% | 97.3% |
| distractors told apart from their group | 157/159 (98.7%) | |

Per role on test (recall / precision): agent 96.0/98.0, theme 91.1/95.2, recipient 81.9/86.6,
goal 88.2/85.5, instrument 88.4/91.0, source 86.5/82.1, time 84.8/100, amount 84.3/87.0,
beneficiary 75.0/90.0, location 74.7/75.6. By kind of variation (groups fully invariant):
passive 49.5%, synonyms 52.3%, word order 37.8%, quantity 32.7%, converse verbs 35.5%, dative
42.9%, particles 45.5%, pronouns 56.2%, nominalisations 20.0% (15 groups), relative clauses
10.0% (10 groups).

Sources: [1] ufal.mff.cuni.cz/udpipe/1/models (UD 2.5 models, performance tables);
[2] universaldependencies.org/conll18/results-las.html; [3] ufal.mff.cuni.cz/udpipe/2/models
(UD 2.17 models); [4] Straka et al., "Parsing Universal Dependency Treebanks using Neural
Networks and Search-Based Oracle", TLT 2015; [5] Zhang and Nivre, "Transition-based Dependency
Parsing with Rich Non-local Features", ACL 2011 (aclanthology.org/P11-2033).

### Downstream: the maths agent's 420 reworded GSM8K problems

The reworded problems keep the numbers and answers of GSM8K tune and dev-check problems but
change the wording. `downstream/eval_reworded.py` and `downstream/run_math.py` print counts only;
the problems were never displayed. Numbers at `structure-freeze-1` (the same counts came out of
one run just before the freeze; the set was looked at three times in all while building):

| reader | answered | right |
|---|---|---|
| formal2 alone (freeze-4 patterns), raw text | 8 | 3 |
| formal2, canonical text from frames when raw refuses | 9 | 3 |
| math-freeze-4, raw text (its own number) | 24 | 13 |
| math-freeze-4, canonical text from frames when raw refuses | **26** | **14** |
| role formaliser (`roleform.py`) alone | 1 | 0 |
| math-freeze-4, then the role formaliser when it refuses | 25 | 13 |

Frames rewrote at least one sentence in 49 of the 420 problems. The rewrite is strict: a
sentence is replaced only when every word in it belongs to the one frame being realised
("Jo gave 3 apples to Kim."). On these problems that bought one more right answer for
math-freeze-4 and one more wrong one; formal2 forced one more answer, not a right one.
The separate role formaliser reads frames instead of wording, is precise when it answers
(12 of 14 right on all 5,983 GSM8K dev-train problems at the freeze; 6 of 6 with the earlier
greedy parser) but almost never answers, because real
problems need units, rates and percentages that it doesn't model. So the honest result is:
frames carry across rewording far better than surface patterns (see the blind set above), but
the maths formalisers that consume them only cover a thin slice of problems, and that, not
reading the sentence, is now their bottleneck.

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
