# In-context learning: the whole mechanism, and what we can build without a neural network

A living map. Read it before changing a part, and update it when a measurement changes the picture.
Dates: started Dec 31, 2026. Hypothesis under test (Trevor): many LLM structures, in-context learning
above all, can be had by other means, because ICL itself looks like fitting done by internal representations.

## 1. The whole picture in one diagram

```
           demonstrations (x1 -> y1, x2 -> y2, ...) and a query x
                                   |
   (1) copy machinery      previous-token head  ->  induction head  ->  copy head writes the token
       "what followed        (who came before me)    (find earlier        (into the output space)
        this before?"                                 "me", read next)
                                   |
   (2) task recognition    the demonstrations are summarised into a task vector at the query's
       "which known         "->" position (middle layers); it switches on a stored operation:
        operation?"          late relation heads (antonym, plural, past tense, capital) apply it
                                   |
   (3) task learning       attention over (x_i, y_i) pairs does regression in context: linear
       "fit a new           attention = one gradient step; stacked layers = more steps / ridge;
        mapping"             softmax attention = kernel smoothing / nearest neighbour
                                   |
   (4) confidence          an LLM has none built in: it always answers. Our version checks the
       "should I answer?"   fit on held-out demonstrations (leave-one-out) and refuses when it fails
```

Routes (1)-(3) are separate mechanisms with different scaling (section 2), so the code library keeps them
separate too, and adds (4), which the models lack.

## 2. What the literature says (papers read Dec 31; numbers quoted from them)

| Paper | Claim | Numbers worth keeping |
|---|---|---|
| Olsson et al. 2022, induction heads | A previous-token head writes "the token before me" into each position; an induction head in a later layer matches the current token against those and copies what followed (prefix matching + copying). They form in a sudden phase change that coincides with a jump in ICL. | ICL score = loss at token 500 minus loss at token 50. Six lines of evidence; causal only for small attention-only models, correlational for large ones. Some heads match fuzzily (over several preceding tokens, translation, abstract patterns). |
| von Oswald et al. 2023, ICL by gradient descent | One linear self-attention layer can implement one GD step on squared loss over the in-context (x, y) tokens: the query reads out (W0 + dW) x with dW = -(eta/N) sum (W0 x_i - y_i) x_i^T. Trained linear-attention models match this construction; K layers ~ K steps, with a learned curvature correction ("GD++"). An MLP in front gives GD on deep features = kernel regression. In 2-layer softmax models the first layer learns to copy y_i next to x_i (an induction-like step), the second does the GD step. | Regression with N=10 inputs; "excellent agreement" between trained and constructed weights. |
| Akyurek et al. 2022 | Transformers can implement GD and closed-form ridge (Sherman-Morrison) in context; trained ones move between GD, ridge and OLS as depth grows and noise changes; with noise they match Bayes-optimal ridge (lambda = sigma^2/tau^2). | d=8: 1 layer ~ one GD step, 2-4 layers ~ ridge, 8+ layers ~ OLS. X^T y decodable from layer ~7, the weight vector w from ~12 (of 16). |
| Garg et al. 2022 | Transformers trained on function classes learn them in context about as well as the right classical learner. | Linear d=20: matches least squares (error 0.02 at k=20, 0.0006 at k=40). Sparse (s=3): close to Lasso (0.09 vs 0.08 at k=10). Decision trees depth 4: beats greedy trees and XGBoost at k=100 (0.12 vs 0.80 / 0.62). 2-layer ReLU nets: matches a net trained by Adam (0.17). |
| Hendel et al. 2023, task vectors | ICL compresses the demonstrations into one vector at the "->" position of an intermediate layer; patching it into a zero-shot prompt recovers most of the ICL accuracy. | Keeps ~80-90% of ICL accuracy (baseline without demonstrations 10-20%). LLaMA-7B: antonyms 0.74 patched vs 0.76 ICL; past tense 0.94 vs 0.92; country-capital 0.82 vs 0.86. |
| Todd et al. 2023, function vectors | A few attention heads (found by causal mediation) carry the task; the sum of their mean outputs is a function vector (FV) that triggers the task in zero-shot and natural-text contexts. Heads sit in early-middle layers; the FV is added at about layer L/3. FVs partly decode to the task's output vocabulary but carry more than that; some compose by vector arithmetic. | GPT-J zero-shot 5.5% -> 57.5% with the FV; Llama 2 70B 8.2% -> 83.8%. Antonym FV 48.2% vs 4.8% from its top-100 decoded tokens alone. |
| Pan et al. 2023, TR vs TL | Task recognition (using the demos to pick a task the model already knows; works with random labels) vs task learning (learning a new mapping; measured with abstract labels). TR is flat in model size and number of demos; TL appears only in large models and keeps improving with more demos. | Random-label (TR) accuracy flat from 8 to 32 demos; abstract-label (TL) near random for small models, near gold for OPT-66B and davinci at 16 demos. |

What this means for us: a 0.8B model does mostly (1) and (2). Real task learning (3) is what large models
add, and it is exactly the part that is plain statistics (regression, nearest neighbour) and cheap in code.

## 3. What our own weight readings say

### Qwen3.5-0.8B (from `nonneural-lm/mechanisms/FINDINGS.md`, measured by running the model)
- **Copying is induction heads in the full-attention layers**: L15H7 (score 0.99), L11H1 (0.97), then L19H6/7, L23H3. Ablating the top 16 makes the second copy of a random sequence as hard as the first (12.2 nats).
- **No attention head is a previous-token head** (attention to i-1 at most 0.11). The one-token shift comes from the DeltaNet layers' 4-tap convolutions: keys lean on the previous token (46-73% of |weight| in layers 0-14), queries on the current one. Ablating DeltaNet layer 14 (just before L15) raises the random second-copy loss from 0.05 to 1.01.
- **Layer 0 overwrites the token** (cosine 0.11 with its embedding after layer 0), so a static reading of any later Qwen component through raw embeddings is meaningless; the only safe static reads are layer 0 and the output side.
- The model beats exact copying: 93% accuracy where copying is right after only a two-token match, so it judges whether a copy fits (a confidence route we replicate with leave-one-out).
- **Few-shot relations run through the same induction heads. Supported (logged CPU probe, `weights/probe_q08_taskvec.py`, 6 prompts per task, 5 demonstrations "x -> y").** At the final "->", L11H1 puts 0.88-0.96 of its attention on the demonstrations' output tokens and 0.01-0.02 on their inputs; L15H7 and L15H4 0.86-0.93, L11H2 0.81-0.83. These are the induction heads the ablations found, so in the 0.8B a few-shot relation prompt is served by heads that look up "what came after the arrow before".
- **A transferable task vector exists only for the factual task. Supported (small n).** Patching the final "->" state of a demonstration prompt (dummy query) into a zero-shot "x ->" prompt: country -> capital 6/6 correct at layers 12 and 15 (0/6 elsewhere; zero-shot 0/6, with demonstrations 6/6). Antonyms 1/6 (layer 12 only; with demonstrations 5/6), past tense 1/6 at layers 12 and 15 (with demonstrations 5/6). Hendel et al. report 74-94% for these tasks in 7B models; in the 0.8B the middle-layer vector carries the capital task but not the morphological or antonym tasks, which rely on the demonstrations being present (induction). A made-up mapping (animals -> A, fruits -> B, colours -> C) is done in context (5/6 with demonstrations, 0/6 without); its patched vector only starts to work late (layers 15-23: 2-3 of 6, against a chance level of about 2 of 6), so the 0.8B has at most a weak, late representation of a newly learned mapping. The heads reading the demonstration outputs are again L15H7 (0.95), L11H1 (0.90), L15H4, L19H6 and L11H2.

### Glimmer 1.5 30B (weights only; `weights/glimmer_icl_circuits.py`, `weights/glimmer_vcomp.py`, this project)
- **Layer 0 holds 12 previous-token heads. Solid (exact read).** Layer 0's input is the token itself (RMSNorm removes any embedding scale), so its QK circuit with rotary positions can be read exactly. With keys at offsets 0-32 drawn at random, heads L0H6, H14 and H7 put 0.98, 0.97 and 0.96 of their attention on the previous token; H19 and H31 0.90, H3 0.81, H23 0.75, H9 0.67, H8 0.63, H0 0.49, H10 0.43, H20 0.34. The rotary layout is adjacent pairs (it gives this structure; split halves give almost none). Layers 1-11 show none (best 0.08), but that read assumes the token still dominates the residual, so it is weaker.
- **Induction heads by K-composition sit in layers 2-15. Supported (approximate read).** For each later head, the query for token t was compared with keys carrying a previous-token head's write of token t': 384 frequent tokens, t = t' should win. Most heads are at chance (median rank ~150-175 of 384, z ~0.2). Clear outliers: L2H17 (the matching key ranks first for 88% of tokens, z 3.45), L7H10 (67-69%, z 3.0), L7H12 (65%, z 2.9), L7H5 (57%, z 2.8), L15H13 (47%, z 2.8), L5H4, L7H2, plus heads in L9 and L11. Counting heads with z > 1.5: layer 2: 6, 5: 14, 7: 29, 9: 35, 11: 17, 15: 14, all later layers: 1. So matching happens early-middle, in both local and global layers, and it works with any of the layer-0 previous-token heads (they write compatible codes).
- **The copy step is not a direct two-head chain. Solid as a negative.** The induction heads' own outputs do not vote for the attended token in the output space (copy z 0.0-0.1, against 5.0 for the late copy heads L43H14 and L50H11), and sending their writes through the late copy heads' OV circuits gives no diagonal (z -0.35 to 0.18). A control (random early heads into L43H14) reaches z 2.5 for one head, so the test can detect a chain. The retrieved token is re-coded in the middle layers before the late layers write it out; reading that hand-off needs activations.
- **Round 2: more relation heads (solid as weight readings, held-out pairs).** Country -> capital is carried
  best by L40H18 (held-out hit@1 0.52 among 1,674 tokens), not by L40H27, which prefers the adjective. Male <->
  female is carried by L44H16, the antonym/successor head (female hit@1 0.45, top-5 0.82): Glimmer treats gender
  pairs as opposites. So one late head does "the other member of a pair" for several relations.
- **Relation heads (antonym L44H16, plural L51H27, past tense L47H9, capital/adjective L40H27)** sit in layers 35-51 (FINDINGS-DEEP). Their output gates (a sigmoid per head computed from the current token) open most for the format tokens of a mapping prompt: ":" (z 1.4-1.8), "->" (0.8-2.2) and "=" (0.9-1.6), more than for the words naming the task ("opposite" 0.56 on the antonym head, "past" 0.96 on the past-tense head). Speculative (late layers read through raw embeddings): the gate says "apply a mapping here", and which mapping must come from the task representation built in the middle layers.

### Putting the two models together
| Stage | Qwen3.5-0.8B | Glimmer 1.5 | Code version (this library) |
|---|---|---|---|
| previous token | DeltaNet conv taps (layers 0-14) | 12 heads in layer 0 | the token list itself (position i-1) |
| match current vs earlier | induction heads L11H1, L15H7 | K-composition heads L2-L15 (L2H17, L7H10/12/5, L15H13) | `icl.induction.FuzzyInduction`: similarity over tokens, case, stems, weight vectors |
| copy out | same heads + last MLP | late copy heads L43H14, L50H11 (z 5.0) | predict the token that followed the best match |
| task recognition | induction heads L11H1/L15H7 read the demo outputs; a transferable task vector at layers 12-15 only for capitals | relation heads L35-51, gated at ":" / "->" / "=" | `icl.words.WordOps` + `Solver`: known operations (lists, Glimmer head tables, stored relation directions) checked on every example |
| task learning | weak (Pan et al.: small models barely do TL) | unknown from weights | `icl.words` learners, `icl.numeric` (ridge, GD steps, kernels, trees, GF(2) parity, decision lists), `icl.sequences` (recurrence fits, program search) |
| confidence | implicit (93% precision on 2-token matches) | none visible | leave-one-out on the demonstrations; refuse below a threshold tuned on other task families |

## 4. Library design (`icl/`; stable entry points in `icl/api.py`, documented in API.md)
- `api.py`: `solve(examples, query)` for any skill (words, numbers, lists, grids), `predict_next`, `fit_grid`,
  `fit_function`, `induction_copier`. Version 1.0.
- `compose.py` (the general path): dynamic programming over value tuples. A state is what a partial program
  outputs on every example; only the cheapest path to each state is kept (observational equivalence, Bellman
  update on description length). From each state it tries to reach the targets with known ops, to finish with a
  fitted step, or to fit a step whose output a known op maps onto the targets (the op's inverse is checked on
  every target). This is how recognition, fitting and composition of two tasks share one search.
  `learn_prior()` turns solved tasks into a cheaper-where-it-worked prior over ops (library learning).
- `core.py`: `Solver` ranks learners by leave-one-out; confidence = (hits+1)/(trials+2); refusal threshold.
- `induction.py` (part a): fuzzy induction copier over tokens.
- `words.py` (parts b, c): known relations fused from four sources (hand list, rules induced from it, Glimmer
  relation head, stored relation direction gated to the relation's domain), string ops, word-level learners;
  feature maps from weights (`data/wordvec.npz`).
- `numeric.py` (part c): regression and boolean concept learners (mean, kNN, softmax-attention smoother, 1/3/10
  GD steps, OLS, ridge, OMP, polynomials, ReLU basis, trees, conjunctions, disjunctions, GF(2) parity, decision
  lists, threshold units); `select()` by leave-one-out.
- `sequences.py`: induction over representations (identity, differences, ratios, cyclic steps), known
  sequences, recurrence and polynomial fits, program search; prequential check.
- `grids.py`: cell-wise decision lists over ~40 cell features with copy-a-feature outputs; leave-one-pair-out.
- `bytelm/`: dump and replay of the byte LM's mixer; `fuzzside` word-level induction input.

How the pieces map to the LLM mechanism:

| LLM mechanism | Code version |
|---|---|
| previous-token head + induction head (Glimmer L0 heads -> L2-L15 heads; Qwen DeltaNet conv -> L11H1/L15H7) | `FuzzyInduction`, `sequences.induction_predict`, the `lookup` fitter, `fuzzside` in the byte LM |
| task vector / function vector selecting a stored operation | recognition: a known op must explain every example (`WordOps`, `compose.base_ops`) |
| linear attention = one GD step; deeper = ridge / OLS; softmax attention = kernel smoothing | `numeric.gd_fit`, `ridge_fit`, `kernel_fit`, picked per task by leave-one-out |
| MLP features before attention = GD on deep features | fitters over weight-derived vectors (offsets, ridge, label centroids) and hand features |
| layers composing (the output of one circuit is the input of the next) | DP over compositions in `compose.py` |
| the byte LM's online mixer (already there) | "ICL as online gradient steps" on mixing weights; tuned rate |
| (missing in LLMs) calibrated refusal | leave-one-out confidence and tuned thresholds |

## 5. Measurements
`RESULTS.md` has every number. In one line each (held-out families, thresholds tuned on other families):
words 71% right / 13% wrong on known relations and 81% / 4.5% on made-up mappings (today's system: 0%);
function learning 3-4x lower error than the best fixed learner at k=20; sequences 86% / 1.6%; fuzzy induction
88-100% on inflected repeats with 1.7% false copies; ARC-style cell rules 93% on my families but 58% / 24% on
blind ones; byte LM -1.33% bits per byte on dev text from a tuned mixer rate plus a word-level induction input.

## 5b. Round 2 in one paragraph
Operations mined from data (Python stdlib: 174 distinct behaviours; 69 grid primitives checked on public ARC
training tasks) plug into the same DP. A learned prior over candidates did not beat leave-one-out + cost,
because most small-k tasks have a single candidate: coverage, not ranking, is the limit. Output-domain gates
fixed part of the capital and gender errors. Fresh blind families written by a separate agent: see RESULTS.md R2.4.

## 5c. Round 3
The round-2 failures were mostly missing operations, plus one wrong primitive (symmetry completion filled
background instead of a mask). More operations came from the same kind of source that worked before: library
introspection (collections, itertools, numpy) and grammars (int expressions, recurrences for a 2,235-sequence
library). A bigger library makes coincidental fits likelier, so confidence now pays for the bits needed to
name a program (description length), the code analogue of a prior that prefers simple hypotheses.

## 6. Open questions
- How does Glimmer carry the retrieved token from the early induction heads to the late copy heads? (needs activations)
- Coverage, not search, is now the limit: blind grid families land at 45-58% however good the search; new
  operations have to come from somewhere (mined from solved tasks, from weights, or from other modules).
- The learned prior over operations did nothing on held-out op pairs; a prior over *kinds* of steps (or TD
  credit across multi-step requests in the workspace) is the next thing to try.
- Does a fuzzy word-level induction component help the byte LM on running text?
