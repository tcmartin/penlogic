# PenLogic math: a solver with no neural network

This folder tests how far plain code can go on two standard LLM math benchmarks.
The solver uses Python, SymPy and a small linear model. It has no neural network.
We compare it with Qwen3.5-0.8B on the same questions.

Short answer: on held-out questions the solver gets **16.5% of MATH-500** and
**2.1% of GSM8K**. On the 460 held-out GSM8K questions where we have Qwen3.5-0.8B
outputs, Qwen gets **61.1%** and the solver gets 2.8%. The solver is right 95% of
the time on the MATH questions it answers, but it answers few of them. On
grade-school word problems it is not useful.

**Update, math-freeze-2 (Dec 31):** a new GSM8K solver in `gsm2/` answers fewer test
questions but is right twice as often when it answers: 20 of 40 answered (50%
precision, 1.5% accuracy) on all of GSM8K test, against 35 of 138 (25%, 2.7%) before.
Its search would get 9.3% if it never refused. See the gsm2 section below.

**Update, math-freeze-4 (Jan 1):** the strict z3 formaliser now answers alone when
everything else refuses: 39 of 70 answered on all of GSM8K test (55.7% precision, 3.0%
accuracy, above the old solver's 2.7%), and 23 of 32 (71.9%) on the old held-out half.

**Update, math-freeze-3 (Dec 31, late):** a world-state scorer, 11,645 number-swapped
variants of real training problems and a z3 check of story facts raise this to 30 of 53
answered (56.6% precision, 2.3% accuracy) on all of GSM8K test, and 15 of 23 (65.2%) on
the old held-out half. The search alone would get 10.6% if it never refused.

The Qwen MATH-500 run has not happened yet (see "Qwen status" below), so there
is no MATH comparison yet.

## Results

Accuracy counts an abstention as wrong. Precision is accuracy on the questions
the solver chose to answer.

### Held-out (scored once, after the freeze commit)

| Benchmark | n | Solver answered | Solver accuracy | Solver precision | Qwen3.5-0.8B accuracy |
|---|---|---|---|---|---|
| MATH-500 | 242 | 42 | 16.5% (40) | 95% | not run yet |
| GSM8K | 673 | 74 | 2.1% (14) | 19% | 61.1% (281 of the 460 run so far) |

On the 460 held-out GSM8K questions Qwen answered, the solver got 13 right.
On the 65 of those where the solver gave an answer, the solver got 13 right and
Qwen got 41 right. Qwen hit the 1,024-token cap on 42 of the 460.

MATH-500 held-out by subject (solver only):

| Subject | n | Answered | Accuracy | Precision |
|---|---|---|---|---|
| Algebra | 58 | 17 | 29.3% | 100% |
| Counting & Probability | 22 | 2 | 9.1% | 100% |
| Geometry | 20 | 0 | 0.0% | - |
| Intermediate Algebra | 46 | 4 | 8.7% | 100% |
| Number Theory | 28 | 7 | 21.4% | 86% |
| Prealgebra | 42 | 7 | 14.3% | 86% |
| Precalculus | 26 | 5 | 19.2% | 100% |
| All | 242 | 42 | 16.5% | 95% |

### Dev (used to build the solver)

| Benchmark | n | Solver answered | Solver accuracy | Solver precision | Qwen3.5-0.8B accuracy |
|---|---|---|---|---|---|
| MATH-500 | 258 | 95 | 36.8% (95) | 100% | not run yet |
| GSM8K | 646 | 64 | 3.3% (21) | 33% | 64.5% (202 of the 313 run so far) |

The gap between dev and held-out on MATH (36.8% vs 16.5%) shows how much of the
solver is tuned to the problem shapes we saw. Every rule was written to be
general, but problem wording varies a lot, and many rules only fire on a
narrow phrasing.

## GSM8K, second version (`gsm2/`, tag `math-freeze-2`)

The first GSM8K solver (`gsm_solver.py`) searched expression trees over at most four
numbers. It got 2.1% of the held-out half of GSM8K test at 19% precision. `gsm2/`
replaces it. It still has no neural network.

### Protocol for this round

- Development used GSM8K **train** only, split by hash into dev-train (5,983 items) and
  dev-check (1,490 items): an item is in dev-check when the first byte of
  `sha256("gsm8k-train:" + question)` is divisible by 5 (`gsm2/data.py`).
- Dev-train[0:5000] trained the ranking model. Dev-train[5000:5983] ("tune") was never
  trained on; the answer rule was chosen there.
- GSM8K test is the held-out set. The previous round had already looked at test: it
  developed on one half and scored the other half once. In this round nothing read test
  until the freeze commit (`math-freeze-2`). Test was then scored once, all 1,319 items.
- Dev-check was run once with the frozen search model. Four rule-module errors seen in
  that run (a comparison read from the wrong side, coin values, a store shelf losing
  what customers buy, a "triple-flip" read as a multiplier) were fixed before the
  freeze. Dev-check numbers below are therefore slightly optimistic; test is not.

### What the word problems need (map before changes)

We labelled 200 random dev-train problems by what their worked solution uses
(`gsm2/taxonomy.py`: labels come from the solution's steps and from cue phrases; one
problem can have several). We read 45 of them by hand to check the labels.

| Capability the solution needs | Problems of 200 |
|---|---|
| a rate or an "each"/"per" quantity | 92 |
| a number used twice (usually a comparison such as "half as many as") | 75 |
| four or more steps | 70 |
| a fraction ("half", "2/5 of") | 46 |
| a comparison ("3 more than", "twice as many as") | 41 |
| a constant that is not in the text and not a unit conversion | 38 |
| a percentage | 36 |
| "left", "remaining", "the rest" | 36 |
| a count from world knowledge (4 wheels, "both" = 2, weekdays = 5) | 27 |
| a unit conversion (60 minutes, 7 days, 12 months) | 23 |
| working backwards from a total | at least 3 (the cue regex is narrow) |

By hand, the hardest missing piece was most often a hidden constant (about 10 of 45),
a comparison chain that reuses a number (9), a percentage or fraction of something
(9), a rate with a multi-step total (7), working backwards (4), or a long plan (4).
Only 2 of 45 were plain two- or three-step arithmetic.

### How it works

1. `quant.py` reads the quantities: digits, number words, fractions, percentages,
   money, dozens, clock times, "twice", "N times", "twice a week", "two-hour". Each one
   gets a unit. Money, time, length, weight and volume are strict units; counted nouns
   are kept for features but not checked. "Per", "each", "an hour" and "/hour" make a
   rate ($12 an hour is $/hour). A number with no noun takes the last noun before it.
2. `solver.py` turns modifiers into derived values bound to a referent quantity: "half
   as many" = 0.5 × r, "20% off" = 0.8 × r, "5 more than" = r + 5. The referent stays
   usable, which is how a number gets used twice. Derived values can chain ("5 less
   than half as many"). 1 ± p is only offered when a word such as "off", "more",
   "tax" or "rest" is near.
3. A bottom-up search over subsets of quantities combines values with + − × ÷.
   Addition needs equal units; products and quotients combine them. Unit conversions
   (60 min/h, 7 days/week, 100 cents/$, ...) and a few world constants (quarters,
   dimes, pairs, wheels, weekdays) are offered only when their words appear. Every
   number in the text must be used. The result must be a non-negative integer with the
   unit the question asks for, and every intermediate value a whole number of cents.
4. A linear model scores each step and the whole plan. Features are the words around
   each quantity, verb direction (gain or loss), unit shapes and question type. It was
   trained on dev-train with an averaged perceptron and two kinds of updates: inside
   the search, a value that appears in the worked solution should outrank one that
   does not; at the end, a plan with the right answer should outrank the top plan. Two
   shards were trained in parallel and averaged.
5. Rule modules answer first when every number in the problem fits their pattern:
   `chain.py` (named people with values and comparisons), `nchain.py` (the same for
   groups named by nouns), `shop.py` (counts times unit prices, maybe a budget),
   `story.py` (one stock with gains and losses), `products.py` (pure rate products
   with units that cancel), `parts.py` (fractions used up from a whole), `bill.py`
   (unit-rate charges plus fees) and `frames.py` (a total with one comparison or a
   ratio, solved backwards). If two modules disagree, the solver refuses.
6. Otherwise the search answers only when a small logistic model (`confidence.py`)
   is confident enough. Its inputs are the score margin, whether three models (the
   averaged one and its two shards) agree, problem size and plan shape. The cut was
   chosen on the tune items for 60% precision under 5-fold cross-validation.

### Results of math-freeze-2

Accuracy counts a refusal as wrong. Precision is accuracy on the answered questions.
"Top plan always" is what the search would score if it never refused.

| Set | Solver | n | Answered | Correct | Precision | Accuracy | Top plan always |
|---|---|---|---|---|---|---|---|
| GSM8K test, all | math-freeze-1 | 1,319 | 138 | 35 | 25.4% | 2.7% | - |
| GSM8K test, all | **math-freeze-2** | 1,319 | 40 | 20 | **50.0%** | 1.5% | 123 (9.3%) |
| GSM8K test, old held-out half | math-freeze-1 | 673 | 74 | 14 | 18.9% | 2.1% | - |
| GSM8K test, old held-out half | **math-freeze-2** | 673 | 16 | 9 | **56.2%** | 1.3% | 66 (9.8%) |
| dev-check | math-freeze-1 (its weights saw these items) | 1,490 | 158 | 53 | 33.5% | 3.6% | - |
| dev-check | math-freeze-2 | 1,490 | 43 | 32 | 74.4% | 2.1% | 139 (9.3%) |
| tune (dev-train[5000:]) | math-freeze-2 search only | 983 | - | - | - | - | 95 (9.7%) |

On test, by source of the answer: rule modules answered 12 and got 8 right (shop 3/3,
story 4/6, parts 1/1, products 0/1, nchain 0/1); the search answered 28 and got 12
right (43%). On dev-check the rules were 18/20 and the search 14/23.

What this means:

- Precision doubled (25% to 50% on all of test, 19% to 56% on the old held-out half),
  but the solver now answers far fewer questions, so accuracy fell from 2.7% to 1.5%.
- If it answered everything, the new search would get 9.3% of test, three to four times
  the old solver. The ranking is better; telling right from wrong plans is the problem.
  No confidence signal we tried (margins, agreement of three models, plan shape, a
  check of verb directions, problem words) separates them well.
- The rule modules are accurate on the problems they were built from (78/78 on
  dev-train) but drop to 67% on test: they were written from too few examples.
- MATH-500 dev did not change: 95 of 258, the same predictions as before (the MATH
  solver was not touched).

What generalised: unit typing and conversions, derived values for "half as many" and
"20% off", and training on the intermediate values of worked solutions (the search's
top plan went from about 3% to 9% of unseen problems). What did not: the hand-written
rule patterns, and any way to predict when the top plan is right.

### Round 3 experiments after math-freeze-2 (dev only, Dec 31 evening)

These were run on dev-train and generated problems only; GSM8K test was not touched.

**Search width is not the bottleneck.** On 150 tune items the beam (6 plans per subset)
reached the right value in 31% of problems; a 4x wider beam reached 45% and a 10x
wider one 53%; an exhaustive search (`gsm2/oracle_reach.py`) reached 69%, though with
about 220 distinct candidate values per problem many of those hits are coincidences.
Top-plan accuracy stayed at exactly 15 of 150 for all three beam widths. The scoring
model, not the search, decides the score.

**GPU.** Checking candidate programs on the GPU (`torch`, 300 MB beside Glimmer) ran at
397 million programs per second against 1.2 million on the loaded CPU. That would make
exhaustive search cheap, but the point above means exhaustive search alone does not
raise accuracy, so the GPU was not wired into the solver.

**Faster search.** Switching the search from exact fractions to rounded floats gave
the same answers on 60 test problems from dev-train and cut CPU time by 44%.

**Generated problems (`gsm2/gen.py`).** 16 families of word problems with answers known
by construction: shopping, wages, speed, percentages, fractions used up, comparison
chains, stock changes, sharing, unit conversions, working backwards, profit, nested
containers, savings goals, schedules, unit prices, percentages of a group; three more
families (ages, averages, work rates) are held out entirely. Levels 1-4 add steps,
minutes-to-hours conversions and distractor sentences. Training used the intermediate
values of each generated program, the same way it uses GSM8K worked solutions, in a
curriculum from easy (levels 1-2) to hard (levels 1-4), mixed with GSM8K dev-train.

| Model | Generated, trained families | Generated, held-out families | GSM8K tune (300) |
|---|---|---|---|
| math-freeze-2 search | 38% | 28% | 33 (11.0%) |
| + generated curriculum (S3) | 72% | 16% | 26 (8.7%) |
| GSM8K only, with role, count and template features and a wider training beam (S5) | - | - | 32 (10.7%) |

The generated curriculum taught its own templates well but transferred badly: the
held-out families and real GSM8K problems both got worse. The model learned the
generator's wording, not the arithmetic of stories. We stopped that line.

**New ranking features did not help either.** S5 added, for every number, its role in
the plan (added, subtracted, multiplied, divided) joined with the words around it; a
soft "counted things" unit (7 stickers x $13 each is money, 7 x $130 is not); the plan's
template (its shape with numbers replaced by kinds) joined with the question type; and a
wider beam during training. On the 300 tune problems it scored 32 against 33 for
math-freeze-2. Agreement between differently trained models (math-freeze-2, S3, S5)
also did not separate right from wrong answers: when all four agree, 21 of 68 are right.

**Conclusion.** The linear ranker over local word features is stuck near 10% top-plan
accuracy on real GSM8K, whatever the search width, training data or features we tried.
No model beat math-freeze-2 on the tune set, so there is no math-freeze-3 and the test
set was not scored again. The next step would need a different scorer: one that reads
which entity each number belongs to and tracks it through the story (the PenLogic
value grammar is the closest thing we have), rather than more of the same features.

### Round 4: a world-state scorer, variants of real problems, and a formal check

**Variants of real training problems (`gsm2/variants.py`).** Each dev-train problem in
[0:5000] whose worked solution can be read as a program over the numbers of its text
(every step reproduced exactly, no number used ambiguously, no constant that was itself
computed from the story) gets new numbers, and often new names. The program is rerun on
the new numbers, so every answer is checked; a variant is kept only when every step
stays positive and a whole number of cents. 2,988 problems gave 11,645 variants in real
GSM8K wording. Tune and dev-check problems were never used, so whole source problems are
held out.

**World-state scorer (`gsm2/state.py`).** Every number gets an owner (a named person,
"her brother", resolved pronouns), a thing and an event: set, gain, loss, give to,
get from, comparison with another owner, rate. Plans are scored on whether they use
numbers as their events say: a loss by the asked-about owner is subtracted, a gift to
them added, a rate multiplies the amount of what it is "per", and so on. The verb classes
of the PenLogic story interpreter (penlogic/public/verbs.json, read only) seed the
lexicon.

**Formal check (`gsm2/formal.py`, z3).** The same annotations become constraints over
stock variables (one per owner per event): "has 12", "buys 5 more", "gives 4 to Ben",
"3 more than", "twice as many as", "8 more than twice as many as", "together they have
40", with non-negative whole counts. An answer is verified when the constraints with it
are satisfiable and the constraints with any other answer are not. When a number cannot
be turned into a constraint there is no model and nothing is verified.

**Training.** Starting from math-freeze-2, three curriculum rounds (variants with up to
2, 3, then 4+ solution steps, mixed with the original dev-train problems), then one round
over dev-train plus 6,000 variants with the formal-agreement feature added. Two shards
per round, averaged.

**Results on dev-train items never trained on (tune, 983) and dev-check (1,490):**

| | math-freeze-2 | math-freeze-3 |
|---|---|---|
| tune, top plan right | 95 (9.7%) | 116 (11.8%) |
| tune, answered / right (cross-validated cut) | 20 / 12 | 33 / 20 |
| dev-check, answered / right | 43 / 32 (74.4%) | 68 / 51 (75.0%) |
| dev-check accuracy | 2.1% | 3.4% |
| dev-check, top plan always | 9.3% | 12.3% |

The formal check forced an answer on 20 dev-check problems and 16 were right (80%); on
tune it forced 12 and 9 were right. Its mistakes come from the annotator (a number given
to the wrong owner, a "total" read from the wrong sentence), so on its own it is not
trusted: it answers only when the search's top plan or a rule module gives the same
value. That gate answered 9 dev-check problems and got 8 right.

What we measured but did not use:
- A wider beam still did not help: 35 of 300 tune problems right against 36 with the
  normal beam, so the GPU program check (397 M programs/s) is still not worth wiring in.
- The search already merges partial plans that reach the same value with the same unit
  and cover the same numbers, keeping the best-scoring one. Keying states on the owner as
  well was not tried.
- A TD-learned value for partial plans was not built. The search already learns which
  partial values lie on a worked solution (the in-search updates), and because wider
  search does not raise accuracy, better search ordering would not either.

**GSM8K test, scored once after the `math-freeze-3` tag (57e29e3):**

| Set | Solver | Answered | Correct | Precision | Accuracy | Top plan always |
|---|---|---|---|---|---|---|
| all 1,319 | math-freeze-1 | 138 | 35 | 25.4% | 2.7% | - |
| all 1,319 | math-freeze-2 | 40 | 20 | 50.0% | 1.5% | 9.3% |
| all 1,319 | **math-freeze-3** | 53 | 30 | **56.6%** | 2.3% | 10.6% |
| old held-out half, 673 | math-freeze-1 | 74 | 14 | 18.9% | 2.1% | - |
| old held-out half, 673 | math-freeze-2 | 16 | 9 | 56.2% | 1.3% | 9.8% |
| old held-out half, 673 | **math-freeze-3** | 23 | 15 | **65.2%** | 2.2% | 10.3% |

On test the search answered 40 and got 21 right; the rule modules 10 and 7; the formal
check with agreement 3 and 2. Precision on test (57%) is well below dev-check (75%):
the answer cut and the rule modules were tuned on dev-train, and that tuning does not
fully carry over. MATH-500 dev is unchanged (95 of 258, identical predictions).


### Round 5: learning the formaliser with z3 as the reward (dev only, no new freeze)

`gsm2/annot.py` replaces the hand-written annotator with options that a search picks and
a perceptron scores. Each number gets an option over the amounts the story has named so
far: a new amount, a change to one of the last three amounts, a comparison, multiplier
or percentage of one of them (or of an amount not yet known, so backward problems fit),
"N more than k times", or "these amounts add up to N". The question gets a target (the
last amount, the first, the sum, a difference).

- **Reward.** For each dev-train problem with at least two number-swapped variants,
  option sets were tried best first; a set was accepted only if z3 forced the known
  answer on the original *and* on its variants, which rules out lucky matches. Sets
  that forced a wrong answer were kept as negatives (`gsm2/mine_annot.py`). Of 1,197
  applicable problems (the run was stopped at about 45% of dev-train), 308 had an
  accepted set and 1,146 had wrong-forcing sets.
- **Learning.** A perceptron over the words around each number, its verb class and
  the option shape was trained on the accepted sets, with the negatives pushed down
  (`gsm2/train_annot.py`).
- **Result on 300 tune problems.** The learned formaliser forced an answer on 54 and
  was right on 3. Requiring the first three forcing option sets to agree left 1
  answer (wrong); agreeing with the search left 1 (right). The hand-written formaliser
  of math-freeze-3 is far more precise (16 of 20 on dev-check).

Why it failed: the option space is loose enough that almost any story has *some* option
set that forces *some* value, and 308 accepted examples with local word features cannot
pick the right one. The variants confirm a set when they find one, but they cannot make
a weak scorer precise. No model beat math-freeze-3, so there is no math-freeze-4 and the
test was not scored again.

### Round 6: the strict formaliser answers alone (`math-freeze-4`)

Keeping the strict structure of `formal.py`, `gsm2/formal2.py` adds patterns one at a
time and keeps a pattern only if precision on number-swapped variants of the *tune*
problems (2,237 variants of 579 tune problems, answers known) stays at 80% or more:
- one measured unit throughout (pounds, miles, hours, ...): kept;
- guards against time shifts ("next year", "ago", "will be"), the ambiguous "N times
  more", unknown starting amounts ("some money"), ratios, and questions about profit,
  percentages, averages or shares: kept;
- reading only the asked clause (without a trailing if-clause) as the question, and only
  the if-clause as a stated total: kept;
- stories with no named owner: rejected (4 more answers, none right);
- "N things at M each" pairs: no effect.

On the held-out tune variants formal2 forced 45 answers and 36 were right (80%); on the
dev-train variants 114 of 149 (77%). Mining which reading of the question target works
(`mine_target.py`) found only 29 sources where some reading forces the right answer on
every variant, so target choice is not what limits coverage: most stories cannot be
expressed in the strict language at all.

math-freeze-4 is math-freeze-3 plus one rule: when everything else refuses, a value
forced by formal2 is the answer. Dev-check (recomputed from the saved freeze-3 outputs):
85 answered, 63 correct (74.1%, 4.2% accuracy) against 68 / 51 (75.0%, 3.4%).

**GSM8K test, scored once after the `math-freeze-4` tag (5dbcf28):**

| Set | Solver | Answered | Correct | Precision | Accuracy |
|---|---|---|---|---|---|
| all 1,319 | math-freeze-1 | 138 | 35 | 25.4% | 2.7% |
| all 1,319 | math-freeze-3 | 53 | 30 | 56.6% | 2.3% |
| all 1,319 | **math-freeze-4** | 70 | 39 | 55.7% | **3.0%** |
| old held-out half | math-freeze-1 | 74 | 14 | 18.9% | 2.1% |
| old held-out half | **math-freeze-4** | 32 | 23 | **71.9%** | **3.4%** |

formal2 answered 17 test questions alone and got 9 right (53%), well under the 80% it
showed on the tune variants: variants share their source's wording, so they overstate
how well a pattern carries to new wording. math-freeze-4 is the first version that beats
the old solver on accuracy as well as precision on all of the test set.

### Round 7: new fact kinds, checked on reworded problems (dev only, no new freeze)

A separate agent rewrote 420 tune and dev-check problems in new wording: same numbers
and answers, different sentence structure, vocabulary and names
(`gsm2/reworded/reworded.jsonl`; `gsm2/eval_reworded.py` prints counts only, so the
rewrites were never read while building anything). The set holds all 42 tune and
dev-check problems the strict formaliser covered, plus 378 random ones.

**How the frozen systems do on new wording (420 reworded problems):**

| | Answered | Correct | Precision |
|---|---|---|---|
| math-freeze-3 | 18 | 10 | 56% |
| math-freeze-4 | 24 | 13 | 54% |
| formal2 alone (freeze-4 patterns) | 8 | 3 | 38% |

On the original wording of the same problems formal2 forced 42 answers; reworded, only
8, and 3 of those were right. The strict formaliser depends on the exact wording far more
than the number-swapped variants showed (they keep the wording, so they measured 80%).

**New fact kinds tried in `formal2.py`, each measured on tune variants, dev-train variants
and the reworded set:**

| Fact kind | Tune variants | Dev-train variants | Reworded |
|---|---|---|---|
| freeze-4 patterns | 36 / 45 | 44 / 47 | 3 / 8 |
| + rate x amount ("$12 an hour" x "5 hours"; buying costs money) | 36 / 44 | 44 / 47 | 3 / 6 |
| + verb lists grown from model word-neighbours (`gsm2/lexicon.py`) | 36 / 49 | 44 / 47 | 3 / 8 |
| + percentage or fraction of an owner's own stock | built, blocked by the strict word guards | | |

None raised correct answers on the reworded set, so none is switched on and there is no
math-freeze-5. The reworded set (3% accuracy for freeze-4, the same as on GSM8K test)
looks like a faithful preview of the test set, which makes it the right check for future
rounds.

### Round 8: the shared normaliser (`normalise/`, dev only, no new freeze)

`normalise/normalise.py` maps varied wording to canonical wording without a network:
IBM Model 1 in both directions, intersected and grown alignments, phrase rules up to three
words, a canonical trigram model and a monotone beam decoder; numbers and names are
copied. API: `normalise(text, domain) -> (text, confidence)` (see `normalise/README.md`).
The `gsm` domain learned 3,222 rules from 2,400 rewordings of 1,200 dev-train problems,
written and number-checked by two separate agents. Rules that touch names or delete
content words are dropped. `normalise/reward.py` reweights rules by whether the strict
formaliser then forces the known answer (verification as reward).

- On the reworded *training* problems (in-sample) it helps the formaliser: forced answers
  right rose from 48 of 66 on the raw text to 58 of 79 after normalising. One round of
  reward reweighting then lowered it to 54 of 76.
- On the 420 reworded held-out problems it does not help:

| freeze-4 reads | Answered | Correct |
|---|---|---|
| raw text | 24 | 13 |
| normalised text | 23 | 11 |
| raw, and normalised only when raw refuses | 29 | 14 |
| only when raw and normalised agree | 17 | 10 |
| top plan always, raw | 365 | 54 |
| top plan always, normalised | 358 | 43 |

The normalised text reads less naturally (dropped articles, odd prepositions), and the
search, trained on real wording, does worse on it. Rules learned from 2,400 pairs cover
the vocabulary of those pairs, not new wording. The component is kept for the parser and
workspace to try, but math-freeze-4 is unchanged and there is no math-freeze-5.

### Round 9: a formaliser on structure frames (dev only, no new freeze)

`gsm2/frameform.py` starts from nonneural-structure's `roleform.py` (structure-freeze-1),
which reads nnstruct predicate-argument frames instead of wording, and adds, behind
switches: unit conversion (hours/minutes, feet/inches, pounds/ounces, ...), rates read
from the dependency tree ("$18 an hour", "20 pages a day", with the duration from "for 5
hours", another frame of the same doer, or the question), shares of a stock ("loses 20%
of them", "spends half of his money"), and guards (every narrative number read, no
numbers in the question, an amount next to a unit is not money).

| | Dev-train (5,000) | Tune (983) | Dev-check (1,490) | Reworded (420) |
|---|---|---|---|---|
| roleform as shipped | 12 / 14 | - | - | 0 / 1 |
| + units, guards, rates, shares | 11 / 15 | 0 / 1 | 4 / 6 | 0 / 1 |

Almost every problem is refused before any extension applies: unhandled predicates,
numbers left unused, numbers in the question, amounts that are not money. The frames
carry no rate, share or duration relations, so those are read from the tree here, and
that reading is narrow. None of it adds a right answer, so math-freeze-4 stays and there
is no math-freeze-5. The missing frame relations were sent to the structure agent.

### Reproduce math-freeze-2

```sh
uv pip install --python .venv/bin/python z3-solver   # needed from math-freeze-3 on
gsm2/run.sh gsm2/run.py gsm2/model_freeze3.json test           # math-freeze-3 (tag)
gsm2/run.sh gsm2/run.py gsm2/model_freeze2.json check          # dev-check
gsm2/run.sh gsm2/run.py gsm2/model_freeze2.json test           # once per frozen tag
GSM2_OPTS=nice,cues,kconsts,kunits gsm2/train_rounds.sh C2 INIT.json 1   # retrain (2 shards)
gsm2/run.sh gsm2/test_module.py shop train 1                   # one rule module on dev-train
```


## How it works

### MATH-500 (`mathsolve.py`, `latexmath.py`)

The solver pulls the LaTeX out of the problem and tries 56 handlers in order.
Each handler looks for one kind of problem. If the wording or the math does not
fit, it returns nothing and the next one is tried. If none answers, the solver
abstains. Handlers cover:

- evaluating a constant expression (exact, then checked against a 60-digit numeric value)
- solving equations and small systems, with words like "largest", "sum of all" or "positive"
- a numeric root search when exact solving fails (only a single root with a short exact form is accepted)
- function definitions, including piecewise ones, and evaluating compositions
- remainders, modular inverses, congruences, units digits, bases, gcd/lcm, divisor counts, decimal expansions
- polynomial division, expansion, factoring, Vieta sums and symmetric functions of roots
- domains, horizontal asymptotes, inequalities, one-variable minimum/maximum
- vectors and matrices (dot/cross product, determinant, powers), coordinates, triangle area and angles
- simple counting and probability with explicit dice or number ranges

Time limits count CPU seconds, not wall time, so results do not change with
machine load.

### GSM8K (`gsm_solver.py`)

1. Pull out the numbers, including number words, "half", "twice", "dozen" and
   percentages. Add a few unit constants such as 7 days a week when the text
   mentions both units.
2. Search arithmetic expression trees that use every number exactly once, with a
   beam over subsets. Problems with more than four numbers are skipped.
3. Score each tree with a linear model over the words around each pair of
   numbers and the words of the question (after Roy and Roth, 2015). An averaged
   perceptron learned the weights from the GSM8K *train* split, using only the
   final answers. It never saw test questions.
4. Answer only if the best tree beats the best tree with a different value by a
   score margin. The margin was chosen on dev as the lowest one with at least
   30% precision. No threshold reached 50%.

Only problems with at most four numbers are searched: 423 of 646 dev and 421
of 673 held-out problems. On the training problems of that size, a tree with the
right value was in the beam for only 35% (1,777 of 5,046), and in the last
training pass the scorer ranked it first for under half of those (842). Most of
GSM8K needs more steps, extra facts, or numbers used twice.

## What it cannot do

- Diagrams. Geometry questions with `[asy]` pictures are almost always skipped.
- Word problems that need a model of the story: who has what, what changes and
  when. This is most of GSM8K and much of MATH prealgebra and counting.
- Proof-style reasoning: inequalities such as AM-GM, functional equations,
  clever counting, invariants.
- Anything phrased in a way no handler expects. A rule that answers "What is the
  remainder when X is divided by 7" will miss "Find X mod 7 as a residue" unless
  both phrasings were anticipated.

## Size

| Part | Bytes | gzip -9 |
|---|---|---|
| `mathsolve.py` + `latexmath.py` (MATH solver) | 90,287 | 23,693 |
| `gsm_solver.py` (GSM8K solver code) | 22,344 | 7,116 |
| `gsm_weights.json` (17,525 learned weights) | 648,867 | 209,615 |
| `grade.py` (answer checker, shared with Qwen) | 11,561 | |

The MATH solver needs no data files. It depends on SymPy (and mpmath, which
SymPy pulls in) and antlr4-python3-runtime 4.11 for SymPy's LaTeX parser. The
GSM8K weights could be made much smaller (most weights are tiny), but we did not
change them after the freeze.

## Protocol

- Data: MATH-500 from `HuggingFaceH4/MATH-500` at revision `6e4ed1a`, GSM8K
  from `openai/gsm8k` at revision `740312a`. SHA256 sums are in `data.sha256`.
  GSM8K train is used only to learn the GSM8K weights.
- Split: an item is held-out when the first byte of SHA256 of
  `"math500:" + unique_id` or `"gsm8k:" + question` is odd. That gives
  258/242 (MATH) and 646/673 (GSM8K) dev/held-out items.
- The answer checkers (`grade.py`) were written before any solver. GSM8K uses
  exact numeric match. MATH normalises LaTeX, then compares with SymPy (tuples
  in order, lists as multisets, intervals by endpoints).
- Grader fixes. Three bugs in the checker were fixed during development: `\pm`
  answers, digit grouping such as `10,\!080`, and (found after held-out
  scoring) a gold answer written `x \in [-2,7]`. The last fix changed the
  solver's held-out MATH count from 39 to 40. All fixes apply to Qwen too. No
  solver code changed after the freeze commit.
- Freeze: commit `011a4e7` ("Freeze solvers before held-out scoring").
- Qwen3.5-0.8B: Hugging Face checkpoint, bf16, transformers 5.27 on an RTX 3090.
  The prompt is the problem, a blank line, then "Please reason step by step,
  and put your final answer within \boxed{}." Chat template with thinking
  disabled. Greedy, up to 1024 new tokens, left-padded batches. The first 613
  GSM8K outputs used batches of 256 and the next 160 batches of 32; the queued
  runs use batches of 8. We grade the last `\boxed{}`
  (GSM8K falls back to the last number). Batched greedy output is not always
  token-identical to one-at-a-time output: in a 4-question check, 2 answers
  took a different but equivalent wording within 64 tokens.

### Qwen status

Qwen outputs exist for 773 GSM8K questions (460 held-out, 313 dev), from the
shortest prompts up. They are in `qwen_outputs/gsm8k.jsonl`. The rest of
GSM8K and all of MATH-500 did not run. The GPU is shared with the local
Glimmer server, which leaves about 1.2 GB free when loaded, and Qwen3.5-0.8B in
bf16 needs about 2 GB even at batch 8. Under the current machine rules Qwen
runs only through `nonneural-lm/jobs/gpu_run.sh`, which waits for enough free
memory. `qwen_loop.sh` is queued that way (systemd unit `pm-qwen-loop2`) and
`report.txt` is rebuilt when it finishes. `report.py` prints every table from
the saved files.

## Reproduce

```sh
./fetch_data.sh                                    # download and check hashes
uv venv .venv && uv pip install --python .venv/bin/python sympy "antlr4-python3-runtime==4.11.*" pyarrow
.venv/bin/python -m unittest test_grade            # checker tests
.venv/bin/python train_gsm.py 6 15                 # GSM8K weights from the train split (about 15 minutes)
.venv/bin/python run_gsm.py dev                    # picks the margin threshold
.venv/bin/python run_math.py dev && .venv/bin/python run_math.py heldout
.venv/bin/python run_gsm.py heldout
python qwen_baseline.py gsm8k --split heldout      # needs torch + transformers + a GPU
python qwen_baseline.py math500 --split heldout
.venv/bin/python report.py                         # all tables
```

`run_qwen_session.sh` wraps the Qwen runs for this machine: it stops the local
Glimmer server only when the GPU is idle, runs for at most nine minutes, and
restarts Glimmer.

## Round 10: formaliser on structure frames (math-freeze-5)

`gsm2/frameform2.py` reads structure-freeze-2 frames and relations (a read-only export of that tag
in `vendor/nnstruct-freeze2`, ignored by git). Every number becomes a typed quantity with a unit and
an owner; facts become linear equations over versioned stocks (have, gain, lose, give, purchases with
prices, rates times durations with unit conversion, containers such as "each box holds 12",
shares of a stock, comparisons between owners' stocks or between event totals, group totals such as
"A and B have 66 together"). The question frame names the unknown: a stock now or at the start, a
total over owners, an event total, a difference ("how many more ... than"), a shortfall ("how much
more money does A need to buy the X") or a unit price. It answers only if every number is used,
every relation is used, the value is forced by exact elimination, and two number-swapped versions
give the same reading. Many guards refuse risky text (implicit quantities such as "a week", "back",
"worth"; comparisons between things rather than owners; pronouns resolved to common nouns).

Built by clustering refusals and errors on dev-train: 20 answered, 20 right out of 5,983 (fitted).
freeze-5 answers with frameform2 first, then freeze-4 on the raw text, freeze-4 on the canonical
rewrite, then the structure roleform (`gsm2/run5.py`, `gsm2/decide5.py`).

| Set | freeze-4 | freeze-5 |
|---|---|---|
| dev-check (1,490) | 63 / 85 | 68 / 93 |
| reworded 420 (now dev) | 13 / 24 | 17 / 29 |

Scored once at math-freeze-5 (b8c9904):

| Set | freeze-4 | freeze-5 | freeze-5 score (right − 2 × wrong) |
|---|---|---|---|
| GSM8K test (1,319) | 39 / 70 | 40 / 74 | −28 (freeze-4: −23) |
| fresh reworded held-out (400 test problems) | 7 / 14 | 8 / 17 | −10 (freeze-4: −7) |

frameform2 alone was 20/20 on dev-train and 6/7 on dev-check but 3/7 on test and 1/1 on the
held-out set: its precision did not transfer. The freeze-5 chain adds one right answer and three
wrong ones on test, so it is worse than freeze-4 under the −2 weighting.

## Round 11: a learned step solver (math-freeze-6)

`gsm2/stepper.py` is a log-linear model over steps: the state is the set of available quantities
(problem numbers, cued constants, earlier results), a step picks (a, b, op) or STOP, and beam search
finds programs. It is trained on GSM8K's calculator annotations: each `<<48/2=24>>` is split into
binary steps whose operands are matched to problem numbers, earlier results or cued constants.
70.7% of dev-train problems (and their 2,400 rewordings) match (5,230 of 7,400; 19,796 steps;
2,342 problem numbers never used, which teaches distractors). Features: words around each number,
sentence cue words, words between two numbers, the asked noun and question words, step position,
result shape, and structure-freeze-4 `passage_state` links (event type, owner and thing tied to the
question). `gsm2/rerank.py` reranks whole programs from the beam (cross-fitted on dev-train halves)
with the local score, unused numbers and their words, op sequence, answer type, and perturbation
plausibility: each program is re-run on 20 perturbed versions of the numbers, recording how often
it stays non-negative, integral and of sensible size, plus add/subtract steps that mix nouns.
`gsm2/decide6.py` answers only where calibrated P(right) > 2/3 (logistic on tune, dev-train
5000-5983) and no reader (freeze-4, frameform2) disagrees; a reader's answer is given only when it
equals the ranker's top answer.

| Measure | Value |
|---|---|
| step model top-1, dev-check[0:500], trained on 1,000 / 2,000 / 5,000+rw | 8.3% / 8.0% / 8.4% |
| reranked top-1: tune / dev-check / reworded 420 | 107 / 983, 165 / 1,490, 50 / 420 |
| gold answer anywhere in the beam: tune / dev-check / reworded | 57% / 53% / 61% |
| decision on dev-check: answered / right / wrong / score (+1/−2) | 18 / 17 / 1 / +15 (freeze-4: 85 / 63 / 22 / +19) |
| decision on reworded 420 | 3 / 3 / 0 / +3 (freeze-4: 24 / 13 / 11 / −10) |

Negative results: beam-in-the-loop early-update training made the step model worse (top-1 on
dev-check[0:500] 45 → 8 with step 0.05, 45 → 41 with 0.005). More annotated data does not raise
top-1 (flat curve). The passage answer is right only 8 of 61 times on dev-check, so its
disagreement is not used as a veto (measured: it removes 3 right answers and no wrong ones).

Scored once at math-freeze-6 (f3154c3). heldout6 is 400 new GSM8K test problems, reworded by a
separate agent, with no overlap with heldout5; this is the main number. The reader runner did not
know the name heldout6 at first (it returned no rows), so its freeze-4/frameform2 outputs were
computed in a second pass with the same frozen code; nothing else was rerun.

| Set | Answered | Right | Wrong | Refused | Score (+1/−2) | freeze-4 on the same set |
|---|---|---|---|---|---|---|
| heldout6 (400) | 4 | 4 | 0 | 396 | +4 | 19 / 15 / 4, score +7 |
| GSM8K test (1,319) | 19 | 14 | 5 | 1,300 | +4 | 70 / 39 / 31, score −23 |

Reranked top-1 without refusals: heldout6 48 / 400 (12.0%), test 154 / 1,319 (11.7%); the gold
answer is in the beam for 55% and 53%.

## Round 12: LambdaMART ranker over richer program features (math-freeze-7)

`gsm2/rank12.py` adds a solution-text scorer (each program written as GSM8K-style solution lines and
scored by a word trigram model built from dev-train worked solutions, plus log P(op | noun of a,
noun of b) and question-cue × last-op tables from gold steps; all cross-fitted on dev-train halves),
conjunction features in the linear reranker, and a LightGBM lambdarank model over 30 dense features
(local score, linear reranker score, answer-level vote mass, perturbation shares, LM scores, answer
shape). The distilled Qwen GSM8K tables were not used: they were built on every GSM8K train
solution, including dev-check and tune, so they would leak gold solutions there.

| Set | top-1 freeze-6 | top-1 freeze-7 | gold in beam |
|---|---|---|---|
| tune (983) | 107 | 124 | 57% |
| dev-check (1,490) | 165 | 170 | 53% |
| reworded 420 | 50 | 56 | 61% |
| test (1,319) | 154 | 161 | 53% |

Decision (calibrated P > 2/3, readers only when they agree): dev-check 17 / 19 (+13), reworded
6 / 6 (+6). Scored once at math-freeze-7 (ada1df1):

| Set | Answered | Right | Wrong | Refused | Score (+1/−2) | freeze-4 on the same set |
|---|---|---|---|---|---|---|
| heldout7 (400, main number) | 8 | 6 | 2 | 392 | +2 | 21 / 12 / 9, score −6 |
| GSM8K test (1,319) | 21 | 17 | 4 | 1,298 | +9 | 70 / 39 / 31, score −23 |
