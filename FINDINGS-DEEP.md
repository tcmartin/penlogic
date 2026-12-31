# What the deeper layers of Qwen4-35B-A3B and Muse Glimmer 1.5 compute, read from their weights

Date: 2026-12-31. Weights only, on the CPU, except one logged CPU probe of Qwen3.5-0.8B
(`jobs/probe_log.tsv`). No model was run on the GPU and no model was benchmarked.

Read the system maps first; this file states the conclusions and the evidence for them.

- [`MAP-qwen4-35b-a3b.md`](MAP-qwen4-35b-a3b.md)
- [`MAP-muse-glimmer-1.5-30b.md`](MAP-muse-glimmer-1.5-30b.md) (with its dflash drafter)
- [`MAP-qwen3.5-0.8b.md`](MAP-qwen3.5-0.8b.md) (reference)
- Per-layer tables: `maps/stats_*.md`

Labels: **Solid** means the evidence would be hard to explain any other way. **Supported** means one
consistent line of evidence. **Speculative** means a hypothesis worth testing.

## 1. Why reading pieces through the raw embedding fails, and where it can still work

The code agent read Qwen4's experts and heads through raw token embeddings and got noise. The maps
explain why, and they show which pieces can be read safely.

- **In Qwen-family models the token vector is gone after layer 0. Solid (0.8B, measured).** A logged
  CPU probe of Qwen3.5-0.8B on 600 WikiText-103 validation tokens (`probe_q08_states.py`) found that the
  residual entering layer 1 has cosine 0.11 with the current token's own embedding, and 0.03 or less
  from layer 3 on. A neuron's activation computed from the raw embedding correlates with its real
  activation at median 0.03 even in layer 0, and at about 0 from layer 1 on. The top-20 firing neurons
  overlap by 0-2%. Reading MLP keys through raw embeddings is meaningless in this model.
- **Qwen4 is the same or worse. Supported.** Its raw embedding rows are smaller still (RMS 0.0088,
  against 0.019 in the 0.8B), and after layer 0 no mixer or router reads the embedding's main
  directions much above chance (`maps/stats_qwen4.md`). On top of that it has four residual branches.
- **Glimmer probably keeps the token for many layers. Supported, not proven.** Its raw embedding rows
  are 3-7 times larger (RMS 0.063). If, as in Gemma-family models, it scales the embedding by √d on
  input, the token's cosine with the residual is still about 0.89 after layer 5 and 0.74 after layer 15.
  The value matrices of layers 1-4 read the embedding's main directions at 2-5× chance; that would be
  pointless if the token were gone. The GGUF does not record the input scaling, so this stays a
  supported hypothesis.
- **What can be read exactly without running anything:** (a) components whose input is token ids by
  construction: Qwen4's hashed n-gram memory and Glimmer's drafter selector; (b) the output side of the
  last layers, which write into the output head's main directions (Glimmer layers 41-51, Qwen4's
  shared experts in layers 25-39); (c) heads whose value matrices read token directions, which the maps
  locate in the first ~5 layers and in the last global layers (Glimmer 43, 47, 51; Qwen4 39).

## 2. Qwen4's hashed n-gram memory

Qwen4 has a 20-billion-value table, `per_layer_token_embd` (160,003,584 rows × 128), read once at layer 1.

- **The hash is decoded. Solid for bigrams, supported for trigrams.** `engram_probe.py` guessed
  `row = head_offset[j] + ((t_i·m0) XOR (t_{i-1}·m1) [XOR (t_{i-2}·m2)]) mod head_size[j]` on raw token ids,
  using the multipliers and prime head sizes stored in the GGUF. Rows hit by the 3,000 most frequent real
  trigrams have median norm 3.17-3.34 in **all 8** bigram heads, against 2.76-2.78 for the same tokens
  in random order and for random rows. All 8 trigram heads show a smaller lift of the same sign
  (2.84-2.85 against 2.77-2.78). With a wrong hash, there would be no lift.
- **The memory does not vote for the next token directly. Solid (direct path).** Sent through
  `ple_value` and read through the output head, the memory of 4,000 frequent contexts ranks the
  corpus's most common next token at median 2,288 of 12,000 (2,810 with the vectors shuffled). It is
  input for later layers.
- **It groups contexts that predict alike, but only frequent ones. Solid.** Among the 4,000 frequent
  contexts, a context's nearest neighbour by memory vector has a next-token distribution with cosine
  0.51 to its own, against 0.10 for a random pair (", where" ~ ", which" ~ ", when"; " as a" ~ " as an").
  For contexts from the test text, which are mostly rarer, the neighbours are noise ("his| challenger" →
  "August|", "Builders"). Rare n-grams share hashed rows with many others and are barely trained.
- **As a smoothing table it helps a little, less than plain embeddings.** See section 5.

## 3. Glimmer

(PLACEHOLDER)

## 4. What the bigger models have that the 0.8B lacks

From the three maps, side by side:

| Design feature | Qwen3.5-0.8B | Qwen4-35B-A3B | Glimmer 1.5 30B |
|---|---|---|---|
| Token-level memory beyond the embedding | none | hashed bigram and trigram memory, 20B values, at layer 1 | none (but a rank-256 token-class table in its drafter) |
| Residual stream | one stream, 1024 | four gated branches of 2048, mixed through a rank-256 bottleneck | one stream, 6656, sandwich norms |
| Does the token survive in the residual? | no: cosine 0.11 after layer 0 (measured) | probably not (tiny embedding) | probably yes for 10-20 layers (supported, not proven) |
| Context mixing | 18 DeltaNet + 6 full attention | 30 DeltaNet + 10 sparse attention with an indexer | 39 sliding-window (2048) + 13 global attention layers |
| MLP | dense | 256 experts, top-8, plus a shared expert | dense, 3× wider than d |
| Weight scale | free | experts nearly equal in size | every matrix held at RMS 1/(2√d) |
| Who writes the answer | late attention (L15, L19) and the last MLP | shared expert in the last third (up to 2.7× chance) and the last attention layer | attention in layers 41-51 (up to 1.8×) and the last MLP |
| Late layers reading source tokens | weak (L23 value matrix 1.2×) | layer 39 (1.8×) | layers 43, 47, 51 (3.2-3.9×) |
| Input and output token spaces | tied (same matrix) | unrelated (chance overlap) | unrelated (chance overlap) |

What the larger designs add, in order of how directly a non-neural system could use it:
1. **An explicit n-gram memory (Qwen4).** It is a learned vector for each hashed bigram and trigram.
   It is exactly the kind of object a non-neural system can look up, and it is decoded here. But its
   knowledge is in a form meant for later layers; on its own it is a similarity space for frequent
   contexts (section 2).
2. **Late attention that reads tokens and writes answers (Glimmer, more weakly Qwen4).** These heads
   map a source token to output tokens, so they can be turned into tables (section 3).
3. **A division of labour by depth that the small model lacks.** Glimmer's post-norm gains rise 3-5×
   from the first to the last layer; Qwen4 hands the output role to the shared expert and to one
   residual branch. The 0.8B shows only a weak version (late attention 1.2-1.3×).

## 5. Tables and the measured effect

(PLACEHOLDER)

## 6. Limits

(PLACEHOLDER)

## 7. What to try next

(PLACEHOLDER)
