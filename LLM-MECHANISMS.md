# What makes LLMs work, and what the no-neural system can copy

Written Dec 31, 2026 for the shared workspace (branch `workspace`). Every paper below was checked against
its arXiv or publisher record on Dec 31 (first author, year, title, ID, and the finding from its abstract or
text). Section 3 records what was built from this list and what each piece measured. Read
`WORKSPACE-MAP.md` for the system itself.

## 1. The question

Trevor wants the system to be "cross-pollinated": a request that needs several skills should not suddenly
fail because one part of it is worded in a way only one module understands. LLMs rarely fail like that. The
question is which of their mechanisms cause that, and which can be rebuilt with code, tables and search.

The blind held-out set at workspace-freeze-3 shows our failure shape plainly: 31/60 right, 6 wrong, 23
refused. Almost every refusal is one unknown phrase ("pictured here", "add up the circles and the squares",
"its top row", "the number in it") that sinks a request whose other parts all worked. An LLM never has a
phrase it cannot read; at worst it reads it loosely. So the mechanisms that matter most are the ones that
make every partial result available to every later step, and that let a loosely worded phrase find the value
it refers to.

## 2. The mechanisms, ranked for cross-skill ability

Ranking is by how much each one should help requests that mix skills, in this system, now. "Have it" is the
state at workspace-freeze-3.

### 1. One shared representation and a shared read/write bus (the residual stream)

- **Evidence.** Elhage et al. 2021 ("A Mathematical Framework for Transformer Circuits") describe the
  residual stream as a channel every layer reads from and writes to, each in its own subspace; components
  communicate only through it. Elhage et al. 2022 (arXiv:2209.10652) show toy models pack more features
  than dimensions (superposition). Bricken et al. 2023 and Templeton et al. 2024 (transformer-circuits.pub)
  pull millions of interpretable features out of that stream with sparse autoencoders, including features
  that are multilingual and multimodal: the same feature fires for a concept whether it arrived as text or as
  an image. Park et al. 2023 (arXiv:2311.03658) find concepts as linear directions in it.
- **Why it matters for mixing skills.** Nothing in a transformer is wired module-to-module. The vision
  encoder's output, a fact recalled by an MLP, and a number computed by arithmetic heads all land in the same
  stream, so any later layer can use any of them. That is exactly what our system lacked: values only moved
  along the path the grammar's regexes had wired.
- **Non-neural analogue.** A typed blackboard. Every module posts what it knows as entries: a value, its
  kind, and a short description in words ("number of circles in the picture", "top row of the output grid").
  Entries are posted eagerly when an input arrives (the way early layers compute features whether or not
  they are asked for), and every clause's result is posted with the words that produced it. This is the
  classic blackboard architecture (Erman et al. 1980, Hearsay-II, ACM Computing Surveys 12(2)) and Baars'
  Global Workspace theory (1988).
- **Have it?** Partly. Freeze-3 has a shared history of values (`flow.hist`), but values are found only by
  recency ("it", "that number") and only the grammar's own rules can reach them.
- **Gap.** Descriptions on values, eager posting by perception modules, and retrieval by content.
- **Expected payoff.** High. It targets the largest failure class (unknown noun phrases that refer to
  something a module already computed or could compute).

### 2. Attention as content-addressable retrieval

- **Evidence.** Ramsauer et al. 2020 (arXiv:2008.02217): the attention update equals the retrieval rule of
  a modern Hopfield network, which stores exponentially many patterns and retrieves one in a single step. Wu
  et al. 2024 (arXiv:2404.15574): under 5% of heads are "retrieval heads"; pruning them breaks
  needle-in-a-haystack retrieval, pruning random heads does not. Geva et al. 2023 (arXiv:2304.14767): factual
  recall is a three-step route in which attention heads pull the attribute out of the enriched subject.
- **Non-neural analogue.** Query the blackboard with the words of the phrase: score each entry by
  IDF-weighted overlap between the phrase's content words and the entry's description (plus synonyms and
  stems), require the phrase's content words to be explained, and return the best entry of the wanted kind.
  One memory for everything the system knows: perception facts, clause results, user facts, solved tasks.
- **Have it?** No. References are resolved by recency or by hand-written phrase patterns.
- **Payoff.** High, together with mechanism 1. The two are one piece: a bus nobody can search is just a log.

### 3. Step-by-step refinement and extra serial compute (layers, chain of thought, scratchpads)

- **Evidence.** Layers refine one running guess: the tuned lens (Belrose et al. 2023, arXiv:2303.08112)
  reads a next-token prediction out of every layer; deleting or swapping adjacent layers keeps 72-95% of
  accuracy (Lad et al. 2024, arXiv:2406.19384); about half the deeper layers can be removed with little loss
  after light healing (Gromov et al. 2024, arXiv:2403.17887). Chain of thought adds serial steps: scratchpads
  make long addition and program execution work (Nye et al. 2021, arXiv:2112.00114); CoT lifts PaLM 540B to
  the best GSM8K score of its time (Wei et al. 2022, arXiv:2201.11903). The theory explains why: constant-depth
  transformers are limited to small circuit classes, and T steps of CoT let them simulate circuits of size T
  (Li et al. 2024, arXiv:2402.12875; Merrill and Sabharwal 2024, arXiv:2310.07923; Feng et al. 2023,
  arXiv:2305.15408, which includes dynamic-programming problems).
- **Non-neural analogue.** An iterate-until-settled loop over the blackboard. Clauses that cannot be read
  yet are deferred, not fatal; each pass adds entries (from clauses that did work, from perception, from
  chart combinations), and deferred clauses are retried until nothing changes or a step budget runs out.
- **Have it?** No. A request was one left-to-right pass; the first clause that failed refused the request.
- **Payoff.** Medium. It helps when a later clause supplies what an earlier one needs, and when a clause
  fails only because of its position.

### 4. Dynamic programming and reuse of partial results

- **Evidence.** Transformers with CoT can carry out DP (Feng et al. 2023). In classic parsing, chart
  parsers (CKY: Younger 1967, Information and Control 10(2); Earley 1970, CACM 13(2)) get polynomial-time
  parsing of ambiguous input by computing each span once. The ICL library in `nonneural-icl` already uses DP
  over value tuples to compose operations (only the cheapest path to each state is kept).
- **Non-neural analogue.** A shared chart: for a phrase no rule reads, resolve every short span once
  (memoised per request) to a value, then find covers of the phrase made of value spans and operator words
  ("add up X and Y", "X more than Y", "multiply X by Y"), each combination typed and checked. Several covers
  that agree raise confidence; covers that disagree mean refuse.
- **Have it?** No chart. Each regex reads a whole phrase or nothing.
- **Payoff.** Medium to high. This is the general form of "add up the circles and the squares", "the sum of
  the numbers in its top row", "the digit in the clip times the number of letters in the label".

### 5. In-context learning as fitting

- **Evidence.** Induction heads appear at the same point in training as a jump in in-context learning
  (Olsson et al. 2022, arXiv:2209.11895). Transformers learn unseen linear functions in context about as well
  as least squares (Garg et al. 2022, arXiv:2208.01066). One linear attention layer can equal one gradient
  step on a regression loss, and trained models match that construction (von Oswald et al. 2023,
  arXiv:2212.07677); trained in-context learners track gradient descent, ridge or least squares depending on
  depth and noise (Akyürek et al. 2023, arXiv:2211.15661). The demonstrations get compressed into a task
  vector (Hendel et al. 2023, arXiv:2310.15916) carried by a few heads as a function vector (Todd et al. 2024,
  arXiv:2310.15213). On ARC, fine-tuning on each task's own examples at test time gives up to 6x accuracy
  (Akyürek et al. 2025, arXiv:2411.07279), and program search and direct prediction solve different tasks,
  56.75% together against 38% and 43% apart (Li et al. 2025, arXiv:2411.02272).
- **Non-neural analogue.** `nonneural-icl`'s `icl.api.solve(examples, query)`: recognise a known operation,
  compose known operations by DP, or fit a step (lookup, affine, rules, cell-wise grid decision lists),
  chosen by leave-one-out. Its leave-one-out score is a built-in check of "does this explain the examples".
- **Have it?** Partly. Examples in a request went only to penlogic-code's program search; grid demos only to
  the ARC DSL.
- **Gap.** ICL as a first-class path beside code search and the ARC solver, and as a second opinion.
- **Payoff.** Medium. On held-out 3, 4 of the 60 cases refused because code search found no program.

### 6. Prediction as one universal training signal (compression)

- **Evidence.** Next-token prediction is compression: Chinchilla 70B used as a lossless compressor shrinks
  ImageNet patches to 43.4% and LibriSpeech to 16.4% of raw size, better than PNG and FLAC (Delétang et al.
  2024, arXiv:2309.10668). One objective trains every skill at once, so skills share features instead of
  each being trained separately.
- **Non-neural analogue.** One shared reward for every decision in the system: did the final answer come out
  verified-right. Every routing choice, every chart combination and every retrieval is credited from it
  (mechanism 10 below), instead of each module being tuned on its own benchmark.
- **Have it?** Partly: the router's perceptron learns from final outcomes, but only for the top-level choice
  of op per phrase.
- **Payoff.** Medium, rising with the amount of training material.

### 7. Scale and diversity of training data, and multi-task breadth

- **Evidence.** Loss falls as a power law in parameters, data and compute over seven orders of magnitude
  (Kaplan et al. 2020, arXiv:2001.08361); parameters and tokens should grow together (Hoffmann et al. 2022,
  arXiv:2203.15556). Data quality substitutes for size: phi-1 reaches 50.6% HumanEval from 7B tokens of
  textbook-quality and synthetic data (Gunasekar et al. 2023, arXiv:2306.11644). Breadth transfers:
  instruction tuning on 60+ tasks beats zero-shot GPT-3 on 20 of 25 unseen tasks (FLAN, Wei et al. 2022,
  arXiv:2109.01652); T0 (Sanh et al. 2022, arXiv:2110.08207) and Flan-PaLM (Chung et al. 2022,
  arXiv:2210.11416, 1.8K tasks) show the same. ICL itself appears only with bursty, Zipfian, many-class data
  (Chan et al. 2022, arXiv:2205.05055).
- **Non-neural analogue.** Many more phrasings per skill, learned as data rather than written as regexes:
  paraphrase families, generated multi-skill requests with computed answers, and the Glimmer/Qwen routing
  maps as a source of phrase-to-operation pairs.
- **Have it?** No. About 350 hand-written development questions, which is why my own held-out sets
  (55/60) overstate generality against the blind set (31/60).
- **Payoff.** High in the long run, but this is the slowest lever; a generator teaches its own wording (the
  maths agent saw generated problems hurt real ones).

### 8. Mixture-of-experts routing

- **Evidence.** A sparse learned gate over many experts gives over 1000x capacity at little extra compute
  (Shazeer et al. 2017, arXiv:1701.06538); one expert per token gives up to 7x pre-training speed-up (Switch,
  Fedus et al. 2021, arXiv:2101.03961); Mixtral uses 13B of 47B parameters per token and matches Llama 2 70B
  (Jiang et al. 2024, arXiv:2401.04088); fine-grained experts plus always-on shared experts specialise better
  (DeepSeekMoE, Dai et al. 2024, arXiv:2401.06066).
- **Non-neural analogue.** The typed router (grammar first, ops by cue words, learned table). The
  DeepSeekMoE detail maps to the blackboard: shared "experts" (the retrieval memory, the chart) run on every
  phrase, specialised ones only when routed.
- **Have it?** Yes. The learned table adds only +0 to +2 per held-out set.
- **Payoff.** Low now: the router can only reorder operations that already accept a phrase.

### 9. Self-consistency, voting and verifiers

- **Evidence.** A majority vote over sampled reasoning paths adds 17.9 points on GSM8K (Wang et al. 2023,
  arXiv:2203.11171). A trained verifier picking among many samples beats fine-tuning (Cobbe et al. 2021,
  arXiv:2110.14168); step-level checks beat outcome checks, 78% on a MATH subset (Lightman et al. 2023,
  arXiv:2305.20050). Coverage rises log-linearly with the number of samples, but without an automatic
  verifier, voting plateaus (Brown et al. 2024, arXiv:2407.21787).
- **Non-neural analogue.** Run several readings of a phrase (normalised and as written, several chart
  covers, program search and ICL), keep the value most readings agree on, and refuse when strong readings
  disagree. Verifiers we already have for free: an ARC program must reproduce every demo; a function must
  reproduce every example; ICL's leave-one-out; an equation can be substituted back.
- **Have it?** Partly: each solver checks itself on its examples; readings are not compared.
- **Payoff.** Medium on wrong answers (turns some into refusals or right answers); small on refusals.

### 10. Learning from verified outcomes (RL against verifiers, TD, expert iteration)

- **Evidence.** Pure RL with rule-based rewards took DeepSeek-R1-Zero's AIME 2024 pass@1 from 15.6% to
  71.0% (DeepSeek-AI 2025, arXiv:2501.12948). STaR trains on its own rationales that reached right answers
  and matches a 30x larger model on CommonsenseQA (Zelikman et al. 2022, arXiv:2203.14465). Expert iteration:
  search finds plans, a learned policy generalises them, and the policy then guides search (Anthony et al.
  2017, arXiv:1705.08439; AlphaZero, Silver et al. 2017, arXiv:1712.01815). Step labels can be generated by
  rollouts instead of people (Math-Shepherd, Wang et al. 2024, arXiv:2312.08935). TD(λ) with λ<1 beats the
  supervised Widrow-Hoff rule on multi-step prediction (Sutton 1988, Machine Learning 3(1)).
- **Non-neural analogue.** A value for partial states, learned by TD: each routing decision is a state
  (phrase features, candidate op); an op that raises Fail gives an immediate small negative reward (free, no
  labels needed); the verified final answer gives the terminal reward. The values order the search, so the
  right reading is tried first and fewer operations are wasted.
- **Have it?** A perceptron over final outcomes only. No use of the per-call failure signal; no credit for
  intermediate steps.
- **Payoff.** Low to medium on accuracy with ~350 labelled questions; larger as training material grows.
  It also saves time, which buys room for more readings (mechanism 9).

### 11. Key-value memories in the MLPs (stored facts)

- **Evidence.** Feed-forward layers act as key-value memories: keys match input patterns, values push up
  next tokens (Geva et al. 2021, arXiv:2012.14913). Facts sit in mid-layer MLPs at the subject's last token
  and can be rewritten with a rank-one edit (ROME, Meng et al. 2022, arXiv:2202.05262), thousands at a time
  (MEMIT, arXiv:2210.07229). Retrieval from an external store substitutes for parameters: kNN-LM (Khandelwal
  et al. 2020, arXiv:1911.00172), RETRO with 25x fewer parameters (Borgeaud et al. 2022, arXiv:2112.04426).
- **Non-neural analogue.** Tables: word neighbours and relation tables read from Qwen and Glimmer weights
  (`penlogic/weights`, Glimmer relation heads in `nonneural-lm/mechanisms-deep`), the lexicons, and the
  blackboard's long-term part (solved tasks). These are exactly the "what to retrieve"; mechanism 2 is "how".
- **Have it?** Yes, for words and relations. **Gap:** the tables are reachable only through specific rules.
- **Payoff.** Low for the current test sets (few need world facts).

### 12. Tool use

- **Evidence.** Toolformer labels its own API calls and keeps those that help (Schick et al. 2023,
  arXiv:2302.04761); PAL writes Python and lets the interpreter compute (Gao et al. 2023, arXiv:2211.10435);
  ReAct interleaves reasoning and actions (Yao et al. 2023, arXiv:2210.03629).
- **Non-neural analogue.** Our whole system is already tools (SymPy, sandboxed Python, the ARC DSL); an
  LLM uses tools to get what our modules do natively.
- **Have it?** Yes. **Payoff:** none new.

### Also checked, lower for this system

- **Library learning** (DreamCoder, Ellis et al. 2021, arXiv:2006.08381): the code and ARC agents own it.
- **Search with self-evaluation** (Tree of Thoughts, Yao et al. 2023, arXiv:2305.10601: Game of 24 from 4%
  to 74%): the chart plus TD values is our version.
- **Test-time compute allocated by difficulty** (Snell et al. 2024, arXiv:2408.03314, over 4x as efficient
  as best-of-N): the settle loop's budget could be spent where readings disagree.
- **Neuro-symbolic proof search** (AlphaGeometry, Trinh et al. 2024, Nature 625; AlphaProof, Hubert et al.
  2025, Nature): a proposer plus a checker; the maths agent's SMT verifier follows this pattern.
- **Tokenization** (Singh and Strouse 2024, arXiv:2402.14903): LLM arithmetic depends on digit grouping; our
  parsers read whole numbers, so this is a place we are already ahead.
- **Gating** (GLU variants, Shazeer 2020, arXiv:2002.05202) and **grokking** (Power et al. 2022,
  arXiv:2201.02177; Nanda et al. 2023, arXiv:2301.05217): training dynamics with no clear code analogue.
- **Recursive tiny models on ARC** (HRM arXiv:2506.21734 and TRM arXiv:2510.04871): ARC Prize's analysis of
  HRM found the outer refinement loop and per-task training did most of the work, which is mechanisms 3
  and 5 again.

### The one or two that matter most for cross-skill ability

Mechanisms 1 and 2 together: **a shared blackboard that every module writes to, searched by content.** A
transformer has no wiring between skills at all; everything meets in one stream and is found by what it is,
not where it came from. Our refusals are almost all cases where a value existed or could be computed but no
rule connected the phrase to it. Mechanism 4 (the chart) is the way to use the blackboard for phrases that
combine several values, and mechanism 3 (the settle loop) stops one unread clause from sinking the rest.

## 3. What was built and what it measured

All numbers are on development data: the dev split (55), probes (62), held-out sets 1-3 (57, 60, 60), all
used before and now development data. Held-out set 3 was written blind by another agent, so it is the most
honest of them. The blind held-out set 4 (95 cases) is scored once at the freeze; its result is in
`WORKSPACE-MAP.md` section 7.

Whole system, strict scoring (pass / wrong / refused over the 294 cross-module development questions):

| | dev | probes | held-out 1 | held-out 2 | held-out 3 | total |
|---|---|---|---|---|---|---|
| workspace-freeze-3 code (run `base0`) | 52/3/0 | 59/3/0 | 50/7/0 | 58/0/2 | 30/6/24 | 249/19/26 |
| new core, TD off (run `full5`) | 52/3/0 | 59/3/0 | 50/7/0 | 59/0/1 | 54/5/1 | 274/18/2 |
| freeze-4 code, TD off (run `full6`) | 52/3/0 | 59/3/0 | 50/7/0 | 59/0/1 | 55/4/1 | 275/17/2 |

Each piece with and without it (`ws/ablate.py`, on run `full5`): the system is deterministic, so only the cases where a
piece fired can change; those are rerun with the piece switched off. Pass / wrong / refused on those cases:

| Piece | Fired in | With | Without | Gain |
|---|---|---|---|---|
| Blackboard retrieval (mechanisms 1, 2) | 58 | 54 / 4 / 0 | 45 / 5 / 8 | +9 |
| Span chart (4) | 14 | 12 / 2 / 0 | 2 / 1 / 11 | +10 |
| Settle loop (3) | 6 | 4 / 0 / 2 | 0 / 0 / 6 | +4 |
| Grounding text in board values (1) | 31 | 28 / 3 / 0 | 26 / 4 / 1 | +2 |
| Soft matching through weight neighbours | 16 | 13 / 3 / 0 | 13 / 3 / 0 | 0 |
| ICL path (5) | 59 | 57 / 1 / 0 | 52 / 2 / 4 | +5 |
| Vote: ICL overrules search (9) | 1 (overruled) | 1 / 0 / 0 | 0 / 1 / 0 | +1 |
| TD values (10) | all | see below | | 0 |

The gains overlap (a case can need the board and the chart), so they do not add up to the +25 total.

**Blind held-out set 4** (95 harder cases, scored once): freeze-4 8 / 6 / 81, freeze-3 2 / 5 / 88 on the same
questions, main chat 0 / 66 / 29. All six new passes use the new core (board, chart, grounding or ICL). The
core removes the one-unread-phrase failure, but most of set 4 needs wording, formats and world knowledge
the system does not have, so the absolute score is low.

**ICL first or program search first.** With the ICL library at `icl-freeze-1`, asking it before penlogic-code's
search gave the same result on all 59 cases with examples (57/1/0 either way). Search stays first.

**TD.** Trained by `ws/td.py` on dev, probes and held-out 1-2 (234 questions, 8 epochs, 15% exploration),
tested on held-out 3 (three runs, failure reward -0.2, -0.05 and 0). With the failure reward at -0.2: 53/60 with the values and 53/60 without; routing
attempts 1,098 against 1,117 (2% fewer). At -0.05: 54 and 54; 1,019 against 1,040 attempts. In-sample the
greedy policy scored 218 against 220 without values. At 0 (final reward only): 55 and 55 on held-out 3, 1,025 against 1,045
attempts (that run used later code, hence 55). So TD learned to waste slightly fewer calls and did
not change which answers come out. The router already tries the grammar first and ops by cue words, and the
verified outcome of ~230 questions is too little signal to reorder that usefully. TD is off in the freeze
(no `ws/td_table.json`); the code and tables are kept (`ws/td_table-*.json`).

**What did not work or was reverted.**
* Reading "What is the total ...?" as a word-problem question: the solver's guess answered the one case
  it opened wrongly (35 for 23), so it was reverted; a refusal is better than a confident wrong answer.
* Treating first-person statements ("I bought 3 notebooks ...") as word-problem sentences: same outcome on
  a probe (32 for 16), reverted.
* Soft matching changed no answer on development data. It stays on because it only acts on words no entry
  knows and never crosses a contrast set, but there is no evidence it helps.
* Two bugs found by the ablations and the traces were fixed before the freeze: a chart template with a
  required suffix matched without it (one wrong answer), and the unit-noun drop in retrieval dropped
  several words at once (same case).
* Greedy operations remain the main source of wrong answers the core introduces or exposes: an op that
  matches a substring ("number of shapes", "non-zero cells") and ignores the rest of the phrase. Two were
  fixed (vision counts, grid counts); the general fix, an op reporting which words it consumed, is not built.

## 4. Round five (workspace-freeze-5)

* Consumed-word accounting (an operation's reading must explain every content word; the rule the board's
  retrieval already used): on development data +1 right, -2 wrong where it fired; on blind set 5, 2 fewer
  wrong answers than freeze-4 and no new right ones.
* Learning the chart's operator templates from verified development answers found no template twice.
  Verified induction needs far more examples per operator than a few hundred hand-written questions give.
* Ranking competing readings with the byte LM: only 7 phrases in 409 development questions had two
  readings with different values, and none of them would have changed a result. Not wired.
* The merged value-search parser (learn-freeze-7) as the workspace's grammar lost 66 of 275 development
  answers; as an extra clause-level candidate it never supplied a value the freeze-4 grammar lacked.
* World knowledge from the local Wikipedia text through its suffix arrays works mechanically (milliseconds
  per lookup) but the shards lack most relevant articles, so facts are sparse.
* Blind set 5: freeze-5 4/8/108, freeze-4 4/10/106. Coverage of new wording, not structure, is the limit.
